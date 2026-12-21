"""Fine-tune SmolLM2-360M on SST-5 sequence classification using Hugging Face Trainer.

Supports the frozen-backbone linear probe (`--mode head_only`) and LoRA target-module
ablations (`--mode lora_attn`, `--mode lora_mlp`, `--mode lora_both`), while keeping
QLoRA and `full` fine-tuning pre-wired in `configure_trainable_model(...)`.

Examples:
    # Train the head-only (linear probe) baseline on SST-5
    python scripts/train.py --mode head_only --epochs 5 --output-dir outputs/head_only

    # Train a 10-epoch LoRA ablation while keeping all per-epoch adapter checkpoints
    python scripts/train.py --mode lora_both --epochs 10 --keep-epoch-checkpoints

    # Evaluate the resulting checkpoint
    python scripts/evaluate.py --model-path outputs/lora_both
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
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

VALID_MODES = ("head_only", "lora_attn", "lora_mlp", "lora_both", "full", "prompt_tuning")

MODE_DEFAULT_LR: dict[str, float] = {
    "head_only": 1e-3,
    "lora_attn": 2e-4,
    "lora_mlp": 2e-4,
    "lora_both": 2e-4,
    "full": 2e-5,
    "prompt_tuning": 1e-2,
}

# Pre-wired LoRA target linear-layer presets for SmolLM2 / Llama architecture
LORA_TARGET_PRESETS: dict[str, list[str]] = {
    "lora_attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "lora_mlp": ["gate_proj", "up_proj", "down_proj"],
    "lora_both": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_flags(requested_dtype: str, device: torch.device) -> tuple[bool, bool, str]:
    """Return (bf16, fp16, resolved_dtype_name) for Trainer AMP settings."""
    if requested_dtype == "auto":
        if device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return True, False, "bf16"
            return False, True, "fp16"
        return False, False, "fp32"

    if requested_dtype == "bf16":
        if device.type != "cuda":
            raise ValueError("--dtype bf16 AMP is only configured for CUDA devices; use --dtype fp32 or auto.")
        return True, False, "bf16"
    if requested_dtype == "fp16":
        if device.type != "cuda":
            raise ValueError("--dtype fp16 AMP is only configured for CUDA devices; use --dtype fp32 or auto.")
        return False, True, "fp16"
    return False, False, "fp32"


def configure_trainable_model(
    model: torch.nn.Module, args: argparse.Namespace
) -> torch.nn.Module:
    """Configure which parameters are trainable based on `--mode`."""
    if args.use_qlora:
        raise NotImplementedError(
            "--use-qlora is not implemented yet. "
            "Currently only --mode head_only without QLoRA is enabled."
        )

    if args.mode == "head_only":
        for param in model.parameters():
            param.requires_grad = False
        # Keep the trainable classification head in fp32 during training so
        # AMP optimizer updates avoid bf16/fp16 rounding underflow.
        model.score.to(torch.float32)
        for param in model.score.parameters():
            param.requires_grad = True
        return model

    if args.mode in LORA_TARGET_PRESETS:
        target_modules = (
            args.lora_target_modules
            if args.lora_target_modules is not None
            else LORA_TARGET_PRESETS[args.mode]
        )
        # Keep classification head in fp32 before PEFT copies it into modules_to_save
        model.score.to(torch.float32)
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        return get_peft_model(model, lora_config)

    if args.mode == "full":
        raise NotImplementedError(
            "--mode 'full' is not implemented yet. "
            "Currently --mode head_only, lora_attn, lora_mlp, and lora_both are enabled."
        )

    if args.mode == "prompt_tuning":
        model.score.to(torch.float32)
        pt_config = PromptTuningConfig(
            task_type=TaskType.SEQ_CLS,
            num_virtual_tokens=args.num_virtual_tokens,
            prompt_tuning_init=PromptTuningInit.TEXT,
            prompt_tuning_init_text=args.prompt_init_text,
            tokenizer_name_or_path=args.model_path,
        )
        model = get_peft_model(model, pt_config)

        model.prompt_encoder.to(torch.float32)
        return model

    raise ValueError(f"Unsupported mode: {args.mode}")


EPOCH_METRIC_FIELDS = [
    "epoch",
    "step",
    "train_loss",
    "eval_loss",
    "eval_macro_f1",
    "eval_accuracy",
    "eval_weighted_f1",
    "learning_rate",
    "elapsed_s",
    "is_best_so_far",
    "checkpoint_dir",
]


class ConvergenceLoggerCallback(TrainerCallback):
    """Live-flush per-epoch training & validation metrics to CSV and JSONL."""

    def __init__(
        self,
        output_dir: Path,
        metric_for_best: str,
        keep_epoch_checkpoints: bool,
    ) -> None:
        self.output_dir = output_dir
        self.metric_for_best = metric_for_best
        self.metric_key = f"eval_{metric_for_best}"
        self.greater_is_better = metric_for_best != "loss"
        self.keep_epoch_checkpoints = keep_epoch_checkpoints

        self.csv_path = output_dir / "epoch_metrics.csv"
        self.jsonl_path = output_dir / "epoch_metrics.jsonl"

        self.active = False
        self.train_start_time = 0.0
        self.last_train_log: dict[str, Any] = {}
        self.best_metric_value: float | None = None
        self.rows: list[dict[str, Any]] = []

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.active = True
        self.train_start_time = time.perf_counter()
        self.last_train_log = {}
        self.best_metric_value = None
        self.rows = []
        # Remove stale per-epoch logs from prior runs in the same output_dir
        for path in (self.csv_path, self.jsonl_path):
            if path.exists():
                path.unlink()

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.active or not logs:
            return
        if "loss" in logs:
            self.last_train_log = {
                "loss": logs.get("loss"),
                "grad_norm": logs.get("grad_norm"),
                "learning_rate": logs.get("learning_rate"),
                "step": state.global_step,
            }

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.active or not state.is_world_process_zero or not metrics:
            return

        current_val = metrics.get(self.metric_key)
        is_best = False
        if current_val is not None:
            current_val_f = float(current_val)
            if self.best_metric_value is None:
                is_best = True
            elif self.greater_is_better:
                is_best = current_val_f > self.best_metric_value
            else:
                is_best = current_val_f < self.best_metric_value
            if is_best:
                self.best_metric_value = current_val_f

        epoch_val = round(float(state.epoch), 4) if state.epoch is not None else None
        elapsed_s = round(time.perf_counter() - self.train_start_time, 2)
        checkpoint_dir = (
            f"checkpoint-{state.global_step}" if self.keep_epoch_checkpoints else ""
        )

        row: dict[str, Any] = {
            "epoch": epoch_val,
            "step": int(state.global_step),
            "train_loss": self.last_train_log.get("loss"),
            "eval_loss": metrics.get("eval_loss"),
            "eval_macro_f1": metrics.get("eval_macro_f1"),
            "eval_accuracy": metrics.get("eval_accuracy"),
            "eval_weighted_f1": metrics.get("eval_weighted_f1"),
            "learning_rate": self.last_train_log.get("learning_rate"),
            "elapsed_s": elapsed_s,
            "is_best_so_far": is_best,
            "checkpoint_dir": checkpoint_dir,
        }
        self.rows.append(row)

        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=EPOCH_METRIC_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
            f_csv.flush()

        with self.jsonl_path.open("a", encoding="utf-8") as f_jsonl:
            f_jsonl.write(json.dumps(row) + "\n")
            f_jsonl.flush()

        tr_loss_str = (
            f"{row['train_loss']:.4f}" if row["train_loss"] is not None else "  n/a "
        )
        ev_loss_str = (
            f"{row['eval_loss']:.4f}" if row["eval_loss"] is not None else "  n/a "
        )
        f1_str = (
            f"{row['eval_macro_f1'] * 100:5.2f}%"
            if row["eval_macro_f1"] is not None
            else " n/a "
        )
        acc_str = (
            f"{row['eval_accuracy'] * 100:5.2f}%"
            if row["eval_accuracy"] is not None
            else " n/a "
        )
        lr_str = (
            f"{row['learning_rate']:.2e}"
            if row["learning_rate"] is not None
            else "   n/a  "
        )
        ep_str = f"{epoch_val:4.1f}" if epoch_val is not None else " n/a"
        best_tag = " [* BEST]" if is_best else ""
        print(
            f"[Epoch {ep_str} | step {row['step']:4d}] "
            f"train_loss={tr_loss_str} | eval_loss={ev_loss_str} | "
            f"macro_f1={f1_str} | acc={acc_str} | lr={lr_str} | "
            f"t={elapsed_s:6.1f}s{best_tag}",
            flush=True,
        )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.active = False

    def build_convergence_summary(self) -> dict[str, Any]:
        if not self.rows:
            return {}

        valid_metric_rows = [r for r in self.rows if r.get(self.metric_key) is not None]
        if valid_metric_rows:
            best_row = (
                max(valid_metric_rows, key=lambda r: float(r[self.metric_key]))
                if self.greater_is_better
                else min(valid_metric_rows, key=lambda r: float(r[self.metric_key]))
            )
        else:
            best_row = self.rows[-1]

        valid_loss_rows = [r for r in self.rows if r.get("eval_loss") is not None]
        min_loss_row = (
            min(valid_loss_rows, key=lambda r: float(r["eval_loss"]))
            if valid_loss_rows
            else self.rows[-1]
        )
        final_row = self.rows[-1]

        return {
            "best_epoch": best_row.get("epoch"),
            "best_step": best_row.get("step"),
            "best_metric_name": self.metric_key,
            "best_metric_value": best_row.get(self.metric_key),
            "min_eval_loss_epoch": min_loss_row.get("epoch"),
            "min_eval_loss": min_loss_row.get("eval_loss"),
            "final_epoch": final_row.get("epoch"),
            "final_epoch_eval_macro_f1": final_row.get("eval_macro_f1"),
            "final_epoch_eval_loss": final_row.get("eval_loss"),
        }


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, preds)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def directory_size_mb(path: Path, exclude_names: set[str] | None = None) -> float:
    """Return total size in MiB of top-level files in `path` (excludes checkpoint-* subdirs)."""
    excluded = exclude_names or set()
    total_bytes = sum(
        f.stat().st_size
        for f in path.iterdir()
        if f.is_file() and f.name not in excluded
    )
    return total_bytes / (1024**2)


def find_weights_file_mb(path: Path) -> float | None:
    """Return size in MiB of the saved weights file (adapter or full model)."""
    for filename in ("adapter_model.safetensors", "model.safetensors"):
        candidate = path / filename
        if candidate.is_file():
            return candidate.stat().st_size / (1024**2)
    return None


def cleanup_intermediate_checkpoints(output_dir: Path) -> None:
    for child in output_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            shutil.rmtree(child)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune SmolLM2-360M on SST-5 with Hugging Face Trainer."
    )

    # Mode
    parser.add_argument(
        "--mode",
        type=str,
        default="head_only",
        choices=list(VALID_MODES),
        help="Training mode (default: head_only). Supports head_only, lora_attn, lora_mlp, lora_both prompt_tuning.",
    )

    # Paths
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to local base model directory (default: models/SmolLM2-360M).",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path to local SST-5 dataset directory (default: data/sst5).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save best checkpoint and train_summary.json (default: outputs/<mode>).",
    )

    # Training hyperparameters
    parser.add_argument(
        "--epochs",
        type=float,
        default=5,
        help="Number of training epochs (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Per-device training batch size (default: 32).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=64,
        help="Per-device evaluation batch size (default: 64).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=(
            "Learning rate (default: auto by mode -> "
            "1e-3 head_only, 2e-4 lora_*, 2e-5 full)."
        ),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW weight decay (default: 0.01).",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Warmup fraction passed to TrainingArguments(warmup_steps=...) (default: 0.1).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum tokenized sequence length (default: 128).",
    )
    parser.add_argument(
        "--metric-for-best",
        type=str,
        default="macro_f1",
        choices=["macro_f1", "accuracy", "loss"],
        help="Validation metric used to select the best checkpoint (default: macro_f1).",
    )
    parser.add_argument(
        "--keep-epoch-checkpoints",
        action="store_true",
        default=False,
        help="Keep every intermediate per-epoch checkpoint-<step> directory alongside the best model.",
    )

    # LoRA / QLoRA API (pre-wired for future phases)
    parser.add_argument(
        "--lora-r",
        type=int,
        default=8,
        help="LoRA rank r (default: 8).",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="LoRA scaling factor alpha (default: 16).",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="Dropout probability on LoRA layers (default: 0.05).",
    )
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        nargs="+",
        default=None,
        help="Optional custom linear-layer list overriding mode presets.",
    )
    parser.add_argument(
        "--use-qlora",
        action="store_true",
        default=False,
        help="Reserved flag for 4-bit NF4 quantized backbone (CUDA + bitsandbytes).",
    )

    # Prompt tuning
    parser.add_argument(
        "--num-virtual-tokens",
        type=int,
        default=20,
        help="Number of learnable prompt vectors for prompt_tuning (default: 20).",
    )

    parser.add_argument(
        "--prompt-init-text",
        type=str,
        default="Classify the sentiment of this movie review:",
        help="Text used to initialise the prompt vectors.",
    )

    # Hardware & reproducibility
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device: auto, cuda, mps, or cpu (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Training AMP precision (default: auto -> bf16 on Ampere+ CUDA, fp32 on MPS/CPU).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible initialization and shuffling (default: 42).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    lr = args.lr if args.lr is not None else MODE_DEFAULT_LR[args.mode]
    output_dir = Path(args.output_dir) if args.output_dir else (ROOT / "outputs" / args.mode)
    device = resolve_device(args.device)
    use_bf16, use_fp16, resolved_dtype = resolve_amp_flags(args.dtype, device)

    lora_targets = (
        args.lora_target_modules
        if args.lora_target_modules is not None
        else LORA_TARGET_PRESETS.get(args.mode)
    )

    print(f"Mode          : {args.mode}")
    print(f"Model path    : {args.model_path}")
    print(f"Dataset path  : {args.data_path}")
    print(f"Output dir    : {output_dir}")
    print(f"Device / AMP  : {device} / {resolved_dtype}")
    print(f"Learning rate : {lr:g} | Epochs: {args.epochs:g} | Batch: {args.batch_size}x{args.grad_accum_steps}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left" if args.mode == "prompt_tuning" else "right"

    id2label = {i: name for i, name in enumerate(LABEL_NAMES)}
    label2id = {name: i for i, name in enumerate(LABEL_NAMES)}

    # Keep master weights in fp32 for full fine-tuning; for frozen-backbone modes
    # (head_only / LoRA), load the frozen backbone in the target 16-bit precision
    # on CUDA to avoid 2x VRAM overhead (trainable params stay fp32 during training).
    if args.mode == "full":
        load_dtype = torch.float32
    elif use_bf16:
        load_dtype = torch.bfloat16
    elif use_fp16:
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32

    # Disable Hub kernels so local offline training uses standard PyTorch kernels directly.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        num_labels=len(LABEL_NAMES),
        id2label=id2label,
        label2id=label2id,
        dtype=load_dtype,
        use_kernels=False,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    model = configure_trainable_model(model, args)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable_params / total_params if total_params > 0 else 0.0
    trainable_weights_fp32_mb = trainable_params * 4 / (1024**2)

    print(
        f"Parameters    : {trainable_params:,} trainable / {total_params:,} total "
        f"({trainable_pct:.4f}%, {trainable_weights_fp32_mb:.4f} MB fp32)"
    )

    # Load and tokenize SST-5 train & validation splits
    raw_ds = load_dataset(args.data_path)

    def tokenize_batch(batch: dict[str, Any]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    train_cols = [c for c in raw_ds["train"].column_names if c != "label"]
    val_cols = [c for c in raw_ds["validation"].column_names if c != "label"]

    train_ds = raw_ds["train"].map(tokenize_batch, batched=True, remove_columns=train_cols)
    val_ds = raw_ds["validation"].map(tokenize_batch, batched=True, remove_columns=val_cols)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale checkpoint-* folders from prior runs in the same output_dir
    cleanup_intermediate_checkpoints(output_dir)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_ratio,
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=None if args.keep_epoch_checkpoints else 1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model=args.metric_for_best,
        greater_is_better=(args.metric_for_best != "loss"),
        logging_strategy="epoch",
        label_names=["labels"],
        bf16=use_bf16,
        fp16=use_fp16,
        use_cpu=(device.type == "cpu"),
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )

    convergence_cb = ConvergenceLoggerCallback(
        output_dir=output_dir,
        metric_for_best=args.metric_for_best,
        keep_epoch_checkpoints=args.keep_epoch_checkpoints,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[convergence_cb],
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    trainer.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_train_time_s = time.perf_counter() - t0

    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )

    # Evaluate the restored best model to confirm exact validation metrics
    final_val_metrics = trainer.evaluate()

    # Cast final model to target 16-bit dtype before saving so the checkpoint matches
    # the base model precision (~690 MiB in bf16/fp16 instead of ~1.38 GiB in fp32).
    if use_bf16:
        trainer.model.to(torch.bfloat16)
    elif use_fp16:
        trainer.model.to(torch.float16)

    # Save best model + tokenizer directly into output_dir
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    if not args.keep_epoch_checkpoints:
        cleanup_intermediate_checkpoints(output_dir)

    saved_checkpoint_mb = directory_size_mb(
        output_dir,
        exclude_names={"train_summary.json", "epoch_metrics.csv", "epoch_metrics.jsonl"},
    )
    weights_file_mb = find_weights_file_mb(output_dir)
    adapter_only_save = isinstance(trainer.model, PeftModel)
    convergence_summary = convergence_cb.build_convergence_summary()

    summary = {
        "config": {
            "mode": args.mode,
            "model_path": str(args.model_path),
            "data_path": str(args.data_path),
            "output_dir": str(output_dir),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "lr": lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
            "metric_for_best": args.metric_for_best,
            "keep_epoch_checkpoints": args.keep_epoch_checkpoints,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "lora_target_modules": lora_targets,
            "use_qlora": args.use_qlora,
            "num_virtual_tokens": args.num_virtual_tokens,
            "prompt_init_text": args.prompt_init_text,
            "device": str(device),
            "dtype": resolved_dtype,
            "seed": args.seed,
        },
        "parameters": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": trainable_pct,
            "trainable_weights_fp32_mb": trainable_weights_fp32_mb,
        },
        "efficiency": {
            "total_train_time_s": total_train_time_s,
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
            "saved_checkpoint_mb": saved_checkpoint_mb,
            "weights_file_mb": weights_file_mb,
            "adapter_only_save": adapter_only_save,
            "kept_epoch_checkpoints": args.keep_epoch_checkpoints,
        },
        "convergence": convergence_summary,
        "best_metric_name": f"eval_{args.metric_for_best}",
        "best_metric_value": trainer.state.best_metric,
        "final_validation_metrics": {
            "eval_macro_f1": final_val_metrics.get("eval_macro_f1"),
            "eval_accuracy": final_val_metrics.get("eval_accuracy"),
            "eval_weighted_f1": final_val_metrics.get("eval_weighted_f1"),
            "eval_loss": final_val_metrics.get("eval_loss"),
        },
        "log_history": trainer.state.log_history,
    }

    summary_path = output_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print(f"TRAINING SUMMARY — {args.mode} ({args.epochs:g} epochs)")
    print("=" * 68)
    print(f"Trainable params : {trainable_params:,} / {total_params:,} ({trainable_pct:.4f}%)")
    print(f"Train time       : {total_train_time_s:.2f} s")
    if peak_gpu_memory_mb is not None:
        print(f"Peak GPU mem     : {peak_gpu_memory_mb:.1f} MB")
    weights_note = f" (weights: {weights_file_mb:.2f} MB)" if weights_file_mb is not None else ""
    print(f"Saved checkpoint : {saved_checkpoint_mb:.2f} MB{weights_note} -> {output_dir}")
    print("-" * 68)
    best_ep = convergence_summary.get("best_epoch")
    best_ep_note = f" (epoch {best_ep:g})" if best_ep is not None else ""
    print(
        f"Best metric      : eval_{args.metric_for_best} = "
        f"{trainer.state.best_metric:.4f}{best_ep_note}"
    )
    if convergence_summary.get("min_eval_loss") is not None:
        print(
            f"Min val loss     : {convergence_summary['min_eval_loss']:.4f} "
            f"(epoch {convergence_summary['min_eval_loss_epoch']:g})"
        )
    print(f"Val Macro F1     : {final_val_metrics['eval_macro_f1'] * 100:6.2f}%")
    print(f"Val Accuracy     : {final_val_metrics['eval_accuracy'] * 100:6.2f}%")
    print(f"Val Weighted F1  : {final_val_metrics['eval_weighted_f1'] * 100:6.2f}%")
    print(f"Val Loss         : {final_val_metrics['eval_loss']:6.4f}")
    print(f"Epoch metrics    : {convergence_cb.csv_path}")
    print(f"Summary JSON     : {summary_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
