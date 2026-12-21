"""Evaluate a sequence classification model (base, full fine-tuned, or LoRA/PEFT)
on the SST-5 validation (or test) split and present a detailed results report.

Examples:
    # Evaluate the base SmolLM2-360M checkpoint (random classification head baseline)
    python scripts/evaluate.py

    # Evaluate a full fine-tuned checkpoint
    python scripts/evaluate.py --model-path outputs/full_ft

    # Evaluate a saved LoRA / PEFT adapter checkpoint
    python scripts/evaluate.py --model-path models/SmolLM2-360M --adapter-path outputs/lora_attn

    # Evaluate on the test split and save metrics to JSON
    python scripts/evaluate.py --model-path outputs/lora_both --split test --output-json results/lora_both_test.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftConfig, PeftModel, PeftType
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "SmolLM2-360M"
DEFAULT_DATA_PATH = ROOT / "data" / "sst5"

LABEL_NAMES = [
    "very negative",
    "negative",
    "neutral",
    "positive",
    "very positive",
]
SHORT_LABELS = ["v.neg", "neg", "neu", "pos", "v.pos"]


def resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[requested]


def load_model_and_tokenizer(
    model_path: str,
    adapter_path: str | None,
    num_labels: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """Load either a standard checkpoint or a PEFT adapter checkpoint."""
    model_dir = Path(model_path)

    # Auto-detect if `--model-path` itself points to a PEFT adapter directory
    if adapter_path is None and (model_dir / "adapter_config.json").exists():
        adapter_path = str(model_dir)
        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        base_model_path = peft_cfg.base_model_name_or_path
        # Fall back to local workspace copy if adapter references the Hub repo ID
        if not Path(base_model_path).exists() and DEFAULT_MODEL_PATH.exists():
            base_model_path = str(DEFAULT_MODEL_PATH)
    else:
        base_model_path = model_path

    # Prefer tokenizer saved with adapter if present, otherwise base model
    tok_source = (
        adapter_path
        if adapter_path and (Path(adapter_path) / "tokenizer_config.json").exists()
        else base_model_path
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if adapter_path is not None:
        if PeftConfig.from_pretrained(adapter_path).peft_type == PeftType.PROMPT_TUNING:
            tokenizer.padding_side = "left"

    id2label = {i: name for i, name in enumerate(LABEL_NAMES)}
    label2id = {name: i for i, name in enumerate(LABEL_NAMES)}

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        dtype=dtype,
        use_kernels=False,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.to(device)
    model.eval()
    return model, tokenizer, base_model_path, adapter_path


def format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    col_w = 8
    header = f"{'true \\ pred':>12} " + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    sep = "-" * len(header)
    rows = [header, sep]
    for lbl, row in zip(labels, cm):
        rows.append(f"{lbl:>12} " + "".join(f"{val:>{col_w}d}" for val in row))
    return "\n".join(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a classification model on the SST-5 validation/test split and print metrics."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to base/fine-tuned model directory or PEFT adapter directory.",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional path to a PEFT/LoRA adapter directory to load on top of --model-path.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path to local dataset directory (or Hugging Face dataset ID).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate on (default: validation).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Evaluation batch size (default: 32).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum tokenized sequence length (default: 128).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device: cuda, mps, or cpu (default: auto-detect).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Model precision (default: auto -> bf16 on CUDA, fp32 on MPS/CPU).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of example predictions to display (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (keeps untrained head initialization reproducible).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(f"Loading model from: {args.model_path}")
    if args.adapter_path:
        print(f"Loading adapter from: {args.adapter_path}")
    model, tokenizer, base_model_path, resolved_adapter = load_model_and_tokenizer(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        num_labels=len(LABEL_NAMES),
        dtype=dtype,
        device=device,
    )

    print(f"Loading dataset '{args.split}' split from: {args.data_path}")
    raw_ds = load_dataset(args.data_path)[args.split]
    raw_texts = list(raw_ds["text"])

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    tokenized_ds = raw_ds.map(
        tokenize_batch,
        batched=True,
        remove_columns=[c for c in raw_ds.column_names if c != "label"],
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    loader = DataLoader(
        tokenized_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    all_preds: list[int] = []
    all_labels: list[int] = []
    all_confs: list[float] = []
    total_loss = 0.0
    total_examples = 0

    t0 = time.perf_counter()
    for batch in tqdm(loader, desc=f"Evaluating ({args.split})", unit="batch"):
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)
        logits = outputs.logits.float()

        loss = F.cross_entropy(logits, labels, reduction="sum")
        probs = F.softmax(logits, dim=-1)
        confs, preds = probs.max(dim=-1)

        total_loss += loss.item()
        total_examples += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_confs.extend(confs.cpu().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    mean_loss = total_loss / total_examples
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(LABEL_NAMES))))
    report_str = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    total_params = sum(p.numel() for p in model.parameters())
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )
    throughput = total_examples / elapsed_s if elapsed_s > 0 else 0.0

    # --- Present Results ---
    print("\n" + "=" * 68)
    print(f"EVALUATION REPORT — SST-5 ({args.split} split, {total_examples} examples)")
    print("=" * 68)
    print(f"Base model    : {base_model_path}")
    if resolved_adapter:
        print(f"PEFT adapter  : {resolved_adapter}")
    print(f"Device / Dtype: {device} / {dtype}")
    print(f"Parameters    : {total_params:,}")
    print("-" * 68)
    print(f"Accuracy      : {acc * 100:6.2f}%")
    print(f"Macro F1      : {macro_f1 * 100:6.2f}%")
    print(f"Weighted F1   : {weighted_f1 * 100:6.2f}%")
    print(f"Mean CE Loss  : {mean_loss:6.4f}")
    print("-" * 68)
    print(f"Inference time: {elapsed_s:.2f} s ({throughput:.1f} samples/s, batch={args.batch_size})")
    if peak_mem_mb is not None:
        print(f"Peak GPU mem  : {peak_mem_mb:.1f} MB")
    print("=" * 68)

    print("\nPer-class metrics:")
    print(report_str)

    print("Confusion matrix (rows = true, cols = predicted):")
    print(format_confusion_matrix(cm, SHORT_LABELS))

    if args.num_samples > 0:
        print(f"\nSample predictions (first {min(args.num_samples, total_examples)} examples):")
        for i in range(min(args.num_samples, total_examples)):
            true_name = LABEL_NAMES[all_labels[i]]
            pred_name = LABEL_NAMES[all_preds[i]]
            mark = "OK" if all_labels[i] == all_preds[i] else "X "
            snippet = raw_texts[i] if len(raw_texts[i]) <= 100 else raw_texts[i][:97] + "..."
            print(
                f"  [{mark}] true={true_name:<13} | pred={pred_name:<13} "
                f"({all_confs[i] * 100:5.1f}%) | \"{snippet}\""
            )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_model_path": str(base_model_path),
            "adapter_path": str(resolved_adapter) if resolved_adapter else None,
            "data_path": str(args.data_path),
            "split": args.split,
            "num_examples": total_examples,
            "device": str(device),
            "dtype": str(dtype),
            "total_params": total_params,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "mean_loss": mean_loss,
            "inference_time_s": elapsed_s,
            "throughput_samples_per_s": throughput,
            "peak_gpu_memory_mb": peak_mem_mb,
            "confusion_matrix": cm.tolist(),
            "per_class": report_dict,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
