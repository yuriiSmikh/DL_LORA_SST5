"""End-to-end pipeline script: download assets (if missing), train the head-only
baseline, and run all LoRA target-module variants with evaluation and plots.

Examples:
    # Run the entire pipeline from scratch (downloads model/data only if missing)
    python scripts/train_all.py

    # Preview the exact commands without executing training
    python scripts/train_all.py --dry-run

    # Custom epoch counts and also evaluate on the held-out SST-5 test split
    python scripts/train_all.py --head-epochs 5 --lora-epochs 4 --eval-test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_SCRIPT = ROOT / "scripts" / "download_assets.py"
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
EVAL_SCRIPT = ROOT / "scripts" / "evaluate.py"
LORA_RUNNER_SCRIPT = ROOT / "scripts" / "run_lora_ablations.py"

DEFAULT_MODEL_DIR = ROOT / "models" / "SmolLM2-360M"
DEFAULT_DATA_DIR = ROOT / "data" / "sst5"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_RESULTS_DIR = ROOT / "results"

LORA_MODES = ("lora_attn", "lora_mlp", "lora_both")

REQUIRED_MODEL_FILES = ("config.json", "model.safetensors")
REQUIRED_DATA_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl")


def assets_missing(model_dir: Path, data_dir: Path) -> list[str]:
    """Return a list of missing required asset descriptions, or an empty list if ready."""
    missing: list[str] = []
    for fname in REQUIRED_MODEL_FILES:
        if not (model_dir / fname).is_file():
            missing.append(f"model/{fname}")
    for fname in REQUIRED_DATA_FILES:
        if not (data_dir / fname).is_file():
            missing.append(f"data/{fname}")
    return missing


def run_step(cmd: list[str], dry_run: bool = False) -> None:
    print("\n" + ">" * 68, flush=True)
    prefix = "DRY-RUN:" if dry_run else "RUN:"
    print(f"{prefix} {' '.join(cmd)}", flush=True)
    print(">" * 68, flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(ROOT), check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download SmolLM2-360M & SST-5 (if missing), train the head_only baseline, "
            "and train/evaluate all LoRA variants."
        )
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        default=False,
        help="Re-run download_assets.py even if local model and dataset files exist.",
    )
    parser.add_argument(
        "--skip-head",
        action="store_true",
        default=False,
        help="Skip training the head_only baseline (still included in report if outputs/head_only exists).",
    )
    parser.add_argument(
        "--head-epochs",
        type=float,
        default=5,
        help="Training epochs for head_only baseline (default: 5).",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=1e-3,
        help="Learning rate for head_only baseline (default: 1e-3).",
    )
    parser.add_argument(
        "--lora-modes",
        type=str,
        nargs="+",
        default=list(LORA_MODES),
        choices=list(LORA_MODES),
        help="LoRA target-module variants to train (default: lora_attn lora_mlp lora_both).",
    )
    parser.add_argument(
        "--lora-epochs",
        type=float,
        default=10,
        help="Training epochs for each LoRA variant (default: 10).",
    )
    parser.add_argument(
        "--lora-lr",
        type=float,
        default=2e-4,
        help="Learning rate for LoRA variants (default: 2e-4).",
    )
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank r (default: 8).")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default: 16).")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default: 0.05).")
    parser.add_argument("--batch-size", type=int, default=32, help="Per-device train batch size (default: 32).")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Per-device eval batch size (default: 64).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--keep-epoch-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep every per-epoch intermediate adapter checkpoint for LoRA runs (default: True).",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        default=False,
        help="Also evaluate every best checkpoint on the held-out SST-5 test split.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR),
        help="Root directory for trained checkpoints (default: outputs/).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory for evaluation JSONs, summary CSV/JSON, and plots (default: results/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the planned commands without executing them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    results_dir = Path(args.results_dir)

    # 1. Download model & dataset if missing
    missing = assets_missing(DEFAULT_MODEL_DIR, DEFAULT_DATA_DIR)
    if args.force_download or missing:
        reason = "--force-download set" if args.force_download else f"missing: {', '.join(missing)}"
        print(f"[1/3] Assets need download ({reason}).", flush=True)
        run_step([sys.executable, str(DOWNLOAD_SCRIPT)], dry_run=args.dry_run)
    else:
        print(
            f"[1/3] Local model ({DEFAULT_MODEL_DIR}) and dataset ({DEFAULT_DATA_DIR}) "
            "already present — skipping download.",
            flush=True,
        )

    # 2. Train & evaluate head_only baseline
    head_dir = outputs_dir / "head_only"
    head_val_json = results_dir / "head_only_val.json"
    if args.skip_head:
        print("[2/3] Skipping head_only training (--skip-head).", flush=True)
    else:
        print(
            f"[2/3] Training head_only baseline ({args.head_epochs:g} epochs, lr={args.head_lr:g})...",
            flush=True,
        )
        run_step(
            [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--mode",
                "head_only",
                "--epochs",
                f"{args.head_epochs:g}",
                "--batch-size",
                str(args.batch_size),
                "--eval-batch-size",
                str(args.eval_batch_size),
                "--lr",
                f"{args.head_lr:g}",
                "--seed",
                str(args.seed),
                "--output-dir",
                str(head_dir),
            ],
            dry_run=args.dry_run,
        )
        run_step(
            [
                sys.executable,
                str(EVAL_SCRIPT),
                "--model-path",
                str(head_dir),
                "--split",
                "validation",
                "--output-json",
                str(head_val_json),
            ],
            dry_run=args.dry_run,
        )
        if args.eval_test:
            run_step(
                [
                    sys.executable,
                    str(EVAL_SCRIPT),
                    "--model-path",
                    str(head_dir),
                    "--split",
                    "test",
                    "--output-json",
                    str(results_dir / "head_only_test.json"),
                ],
                dry_run=args.dry_run,
            )

    # 3. Train & evaluate all LoRA target-module variants + generate unified summary & plots
    print(
        f"[3/3] Running LoRA variants ({', '.join(args.lora_modes)}) "
        f"({args.lora_epochs:g} epochs, lr={args.lora_lr:g})...",
        flush=True,
    )
    lora_cmd = [
        sys.executable,
        str(LORA_RUNNER_SCRIPT),
        "--modes",
        *args.lora_modes,
        "--epochs",
        f"{args.lora_epochs:g}",
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--lr",
        f"{args.lora_lr:g}",
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-dropout",
        f"{args.lora_dropout:g}",
        "--seed",
        str(args.seed),
        "--outputs-dir",
        str(outputs_dir),
        "--results-dir",
        str(results_dir),
        "--include-head-only",
    ]
    lora_cmd.append(
        "--keep-epoch-checkpoints"
        if args.keep_epoch_checkpoints
        else "--no-keep-epoch-checkpoints"
    )
    if args.eval_test:
        lora_cmd.append("--eval-test")

    run_step(lora_cmd, dry_run=args.dry_run)
    print("\nPipeline complete!", flush=True)


if __name__ == "__main__":
    main()
