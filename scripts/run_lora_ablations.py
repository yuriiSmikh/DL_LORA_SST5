"""Run the Project 11 LoRA target-module ablations (lora_attn, lora_mlp, lora_both),
evaluate each best checkpoint, and generate a unified Efficiency & Convergence Report.

Examples:
    # Run all 3 LoRA ablations (10 epochs each, keeping per-epoch checkpoints)
    python scripts/run_lora_ablations.py

    # Re-evaluate and regenerate tables/plots from existing outputs/<mode> runs
    python scripts/run_lora_ablations.py --skip-train

    # Also evaluate best checkpoints on the held-out SST-5 test split
    python scripts/run_lora_ablations.py --skip-train --eval-test
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
EVAL_SCRIPT = ROOT / "scripts" / "evaluate.py"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_RESULTS_DIR = ROOT / "results"

LORA_MODES = ("lora_attn", "lora_mlp", "lora_both")

CURVE_FIELDS = [
    "mode",
    "epoch",
    "step",
    "train_loss",
    "eval_loss",
    "eval_macro_f1",
    "eval_accuracy",
    "eval_weighted_f1",
    "learning_rate",
]

SUMMARY_FIELDS = [
    "mode",
    "epochs",
    "trainable_params",
    "total_params",
    "trainable_pct",
    "val_macro_f1",
    "val_accuracy",
    "val_weighted_f1",
    "val_loss",
    "best_epoch",
    "best_step",
    "min_eval_loss_epoch",
    "min_eval_loss",
    "final_epoch_eval_macro_f1",
    "final_epoch_eval_loss",
    "total_train_time_s",
    "peak_gpu_memory_mb",
    "saved_checkpoint_mb",
    "weights_file_mb",
    "inference_throughput_samples_per_s",
    "test_macro_f1",
    "test_accuracy",
]


def run_cmd(cmd: list[str]) -> None:
    print("\n" + ">" * 68, flush=True)
    print("RUN:", " ".join(cmd), flush=True)
    print(">" * 68, flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def parse_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(float(val))


def load_epoch_curves(mode: str, mode_dir: Path, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Load per-epoch metrics from epoch_metrics.csv, falling back to train_summary.json."""
    csv_path = mode_dir / "epoch_metrics.csv"
    rows: list[dict[str, Any]] = []

    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(
                    {
                        "mode": mode,
                        "epoch": parse_float(r.get("epoch")),
                        "step": parse_int(r.get("step")),
                        "train_loss": parse_float(r.get("train_loss")),
                        "eval_loss": parse_float(r.get("eval_loss")),
                        "eval_macro_f1": parse_float(r.get("eval_macro_f1")),
                        "eval_accuracy": parse_float(r.get("eval_accuracy")),
                        "eval_weighted_f1": parse_float(r.get("eval_weighted_f1")),
                        "learning_rate": parse_float(r.get("learning_rate")),
                    }
                )
        return rows

    # Fallback: reconstruct per-epoch table from Trainer log_history (e.g., head_only)
    log_history = summary.get("log_history", [])
    by_step: dict[int, dict[str, Any]] = {}
    train_ended = False
    for entry in log_history:
        if "train_runtime" in entry:
            train_ended = True
            continue
        if train_ended:
            # Skip post-training best-model evaluation entry
            continue
        step = parse_int(entry.get("step"))
        if step is None:
            continue
        rec = by_step.setdefault(
            step,
            {
                "mode": mode,
                "epoch": parse_float(entry.get("epoch")),
                "step": step,
                "train_loss": None,
                "eval_loss": None,
                "eval_macro_f1": None,
                "eval_accuracy": None,
                "eval_weighted_f1": None,
                "learning_rate": None,
            },
        )
        if "epoch" in entry:
            rec["epoch"] = parse_float(entry["epoch"])
        if "loss" in entry:
            rec["train_loss"] = parse_float(entry["loss"])
            rec["learning_rate"] = parse_float(entry.get("learning_rate"))
        if "eval_loss" in entry:
            rec["eval_loss"] = parse_float(entry["eval_loss"])
            rec["eval_macro_f1"] = parse_float(entry.get("eval_macro_f1"))
            rec["eval_accuracy"] = parse_float(entry.get("eval_accuracy"))
            rec["eval_weighted_f1"] = parse_float(entry.get("eval_weighted_f1"))

    return [by_step[s] for s in sorted(by_step) if by_step[s]["eval_loss"] is not None]


def infer_convergence(summary: dict[str, Any], curves: list[dict[str, Any]]) -> dict[str, Any]:
    conv = summary.get("convergence")
    if conv:
        return conv
    if not curves:
        return {}
    best_row = max(
        (r for r in curves if r.get("eval_macro_f1") is not None),
        key=lambda r: float(r["eval_macro_f1"]),
        default=curves[-1],
    )
    min_loss_row = min(
        (r for r in curves if r.get("eval_loss") is not None),
        key=lambda r: float(r["eval_loss"]),
        default=curves[-1],
    )
    final_row = curves[-1]
    return {
        "best_epoch": best_row.get("epoch"),
        "best_step": best_row.get("step"),
        "best_metric_name": summary.get("best_metric_name", "eval_macro_f1"),
        "best_metric_value": best_row.get("eval_macro_f1"),
        "min_eval_loss_epoch": min_loss_row.get("epoch"),
        "min_eval_loss": min_loss_row.get("eval_loss"),
        "final_epoch": final_row.get("epoch"),
        "final_epoch_eval_macro_f1": final_row.get("eval_macro_f1"),
        "final_epoch_eval_loss": final_row.get("eval_loss"),
    }


def infer_weights_file_mb(mode_dir: Path, summary: dict[str, Any]) -> float | None:
    val = summary.get("efficiency", {}).get("weights_file_mb")
    if val is not None:
        return float(val)
    for filename in ("adapter_model.safetensors", "model.safetensors"):
        candidate = mode_dir / filename
        if candidate.is_file():
            return candidate.stat().st_size / (1024**2)
    return None


def plot_convergence_curves(
    curves_by_mode: dict[str, list[dict[str, Any]]],
    summary_by_mode: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    colors = {
        "lora_attn": "#1f77b4",
        "lora_mlp": "#ff7f0e",
        "lora_both": "#2ca02c",
        "head_only": "#7f7f7f",
    }
    labels = {
        "lora_attn": "LoRA Attention (q/k/v/o)",
        "lora_mlp": "LoRA MLP (gate/up/down)",
        "lora_both": "LoRA Both (all 7)",
        "head_only": "Head-Only Baseline (5 ep best)",
    }

    fig, (ax_f1, ax_loss) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    max_epoch = 1.0
    lora_modes_present = [m for m in LORA_MODES if m in curves_by_mode and curves_by_mode[m]]

    for mode in lora_modes_present:
        rows = curves_by_mode[mode]
        epochs = [r["epoch"] for r in rows if r["epoch"] is not None]
        if not epochs:
            continue
        max_epoch = max(max_epoch, max(epochs))
        f1s = [r["eval_macro_f1"] * 100.0 for r in rows]
        tr_losses = [r["train_loss"] for r in rows]
        ev_losses = [r["eval_loss"] for r in rows]
        color = colors.get(mode, None)
        label = labels.get(mode, mode)

        # Left panel: Validation Macro-F1
        best_idx = max(range(len(f1s)), key=lambda i: f1s[i])
        ax_f1.plot(
            epochs,
            f1s,
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            color=color,
            label=f"{label} (peak ep {epochs[best_idx]:g}: {f1s[best_idx]:.2f}%)",
        )
        ax_f1.scatter(
            [epochs[best_idx]],
            [f1s[best_idx]],
            marker="*",
            s=180,
            color=color,
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )

        # Right panel: Train Loss (dashed) vs Validation Loss (solid)
        min_idx = min(range(len(ev_losses)), key=lambda i: ev_losses[i])
        ax_loss.plot(
            epochs,
            tr_losses,
            linestyle="--",
            linewidth=1.5,
            alpha=0.75,
            color=color,
            label=f"{mode} train",
        )
        ax_loss.plot(
            epochs,
            ev_losses,
            linestyle="-",
            marker="o",
            linewidth=2.0,
            markersize=4.0,
            color=color,
            label=f"{mode} val (min ep {epochs[min_idx]:g}: {ev_losses[min_idx]:.3f})",
        )
        ax_loss.scatter(
            [epochs[min_idx]],
            [ev_losses[min_idx]],
            marker="D",
            s=65,
            color=color,
            edgecolor="black",
            linewidth=0.8,
            zorder=5,
        )

    # Dashed reference line for head_only best Validation Macro-F1
    if "head_only" in summary_by_mode:
        head_f1 = summary_by_mode["head_only"].get("val_macro_f1")
        if head_f1 is not None:
            ax_f1.axhline(
                head_f1 * 100.0,
                linestyle="--",
                linewidth=1.6,
                color=colors["head_only"],
                label=f"{labels['head_only']}: {head_f1 * 100:.2f}%",
            )

    xticks = list(range(1, int(round(max_epoch)) + 1))

    ax_f1.set_title("Validation Macro-F1 vs. Epoch (Peak = ★)", fontsize=11.5, fontweight="bold")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Validation Macro-F1 (%)")
    ax_f1.set_xticks(xticks)
    ymin, ymax = ax_f1.get_ylim()
    ax_f1.set_ylim(ymin, ymax + 1.2)
    ax_f1.grid(True, linestyle=":", alpha=0.5)
    ax_f1.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax_loss.set_title("Train (dashed) vs. Val Loss (solid, Min = ◆)", fontsize=11.5, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.set_xticks(xticks)
    ax_loss.grid(True, linestyle=":", alpha=0.5)
    ax_loss.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "SmolLM2-360M LoRA Target-Module Ablations on SST-5 (r=8, alpha=16, lr=2e-4)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def print_summary_table(rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 116)
    print("LORA TARGET-MODULE ABLATION & CONVERGENCE SUMMARY (SST-5 Validation)")
    print("=" * 116)
    header = (
        f"{'Mode':<11} | {'Trainable':>11} {'(%)':>7} | {'Val F1':>7} {'Val Acc':>7} | "
        f"{'Best Ep':>7} {'MinLossEp':>9} | {'Time(s)':>7} {'PeakMB':>7} {'WtsMB':>6} {'Samp/s':>7}"
    )
    print(header)
    print("-" * 116)
    for r in rows:
        f1 = f"{r['val_macro_f1'] * 100:6.2f}%" if r["val_macro_f1"] is not None else "   n/a "
        acc = f"{r['val_accuracy'] * 100:6.2f}%" if r["val_accuracy"] is not None else "   n/a "
        b_ep = f"{r['best_epoch']:7.1f}" if r["best_epoch"] is not None else "    n/a"
        ml_ep = f"{r['min_eval_loss_epoch']:9.1f}" if r["min_eval_loss_epoch"] is not None else "      n/a"
        t_s = f"{r['total_train_time_s']:7.1f}" if r["total_train_time_s"] is not None else "    n/a"
        mem = f"{r['peak_gpu_memory_mb']:7.1f}" if r["peak_gpu_memory_mb"] is not None else "    n/a"
        wts = f"{r['weights_file_mb']:6.2f}" if r["weights_file_mb"] is not None else "   n/a"
        thr = (
            f"{r['inference_throughput_samples_per_s']:7.1f}"
            if r["inference_throughput_samples_per_s"] is not None
            else "    n/a"
        )
        print(
            f"{r['mode']:<11} | {r['trainable_params']:>11,d} {r['trainable_pct']:6.3f}% | "
            f"{f1:>7} {acc:>7} | {b_ep} {ml_ep} | {t_s} {mem} {wts} {thr}"
        )
    print("=" * 116)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate LoRA target-module ablations, evaluation, and convergence plots."
    )
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        default=list(LORA_MODES),
        choices=list(LORA_MODES),
        help="LoRA ablation modes to train/evaluate (default: lora_attn lora_mlp lora_both).",
    )
    parser.add_argument("--epochs", type=float, default=10, help="Epochs per LoRA run (default: 10).")
    parser.add_argument("--batch-size", type=int, default=32, help="Train batch size (default: 32).")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="Eval batch size (default: 64).")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for LoRA runs (default: 2e-4).")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank r (default: 8).")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default: 16).")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default: 0.05).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--keep-epoch-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep every intermediate per-epoch adapter checkpoint (default: True).",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        default=False,
        help="Skip training and only run evaluation + report generation on existing outputs/<mode>.",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        default=False,
        help="Also evaluate each best checkpoint on the SST-5 test split.",
    )
    parser.add_argument(
        "--include-head-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include existing outputs/head_only baseline in the report and plots (default: True).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=str(DEFAULT_OUTPUTS_DIR),
        help="Root directory for model outputs (default: outputs/).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help="Directory for evaluation JSONs, summary CSV/JSON, and plots (default: results/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train & evaluate each LoRA ablation mode
    for mode in args.modes:
        mode_dir = outputs_dir / mode
        if not args.skip_train:
            train_cmd = [
                sys.executable,
                str(TRAIN_SCRIPT),
                "--mode",
                mode,
                "--epochs",
                f"{args.epochs:g}",
                "--batch-size",
                str(args.batch_size),
                "--eval-batch-size",
                str(args.eval_batch_size),
                "--lr",
                f"{args.lr:g}",
                "--lora-r",
                str(args.lora_r),
                "--lora-alpha",
                str(args.lora_alpha),
                "--lora-dropout",
                f"{args.lora_dropout:g}",
                "--seed",
                str(args.seed),
                "--output-dir",
                str(mode_dir),
            ]
            if args.keep_epoch_checkpoints:
                train_cmd.append("--keep-epoch-checkpoints")
            run_cmd(train_cmd)

        val_json = results_dir / f"{mode}_val.json"
        run_cmd(
            [
                sys.executable,
                str(EVAL_SCRIPT),
                "--model-path",
                str(mode_dir),
                "--split",
                "validation",
                "--output-json",
                str(val_json),
            ]
        )

        if args.eval_test:
            test_json = results_dir / f"{mode}_test.json"
            run_cmd(
                [
                    sys.executable,
                    str(EVAL_SCRIPT),
                    "--model-path",
                    str(mode_dir),
                    "--split",
                    "test",
                    "--output-json",
                    str(test_json),
                ]
            )

    # 2. Optionally evaluate existing head_only baseline for unified comparison
    report_modes: list[str] = []
    head_dir = outputs_dir / "head_only"
    if args.include_head_only and (head_dir / "train_summary.json").is_file():
        report_modes.append("head_only")
        head_val_json = results_dir / "head_only_val.json"
        if not head_val_json.is_file():
            run_cmd(
                [
                    sys.executable,
                    str(EVAL_SCRIPT),
                    "--model-path",
                    str(head_dir),
                    "--split",
                    "validation",
                    "--output-json",
                    str(head_val_json),
                ]
            )
        if args.eval_test:
            head_test_json = results_dir / "head_only_test.json"
            if not head_test_json.is_file():
                run_cmd(
                    [
                        sys.executable,
                        str(EVAL_SCRIPT),
                        "--model-path",
                        str(head_dir),
                        "--split",
                        "test",
                        "--output-json",
                        str(head_test_json),
                    ]
                )

    report_modes.extend(args.modes)

    # 3. Aggregate summaries & per-epoch curves
    summary_rows: list[dict[str, Any]] = []
    summary_by_mode: dict[str, dict[str, Any]] = {}
    all_curve_rows: list[dict[str, Any]] = []
    curves_by_mode: dict[str, list[dict[str, Any]]] = {}

    for mode in report_modes:
        mode_dir = outputs_dir / mode
        train_summary_path = mode_dir / "train_summary.json"
        val_eval_path = results_dir / f"{mode}_val.json"
        test_eval_path = results_dir / f"{mode}_test.json"

        train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
        val_eval = json.loads(val_eval_path.read_text(encoding="utf-8"))
        test_eval = (
            json.loads(test_eval_path.read_text(encoding="utf-8"))
            if test_eval_path.is_file()
            else None
        )

        curves = load_epoch_curves(mode, mode_dir, train_summary)
        curves_by_mode[mode] = curves
        all_curve_rows.extend(curves)

        conv = infer_convergence(train_summary, curves)
        params = train_summary.get("parameters", {})
        eff = train_summary.get("efficiency", {})
        cfg = train_summary.get("config", {})

        row: dict[str, Any] = {
            "mode": mode,
            "epochs": cfg.get("epochs"),
            "trainable_params": params.get("trainable_params"),
            "total_params": params.get("total_params"),
            "trainable_pct": params.get("trainable_pct"),
            "val_macro_f1": val_eval.get("macro_f1"),
            "val_accuracy": val_eval.get("accuracy"),
            "val_weighted_f1": val_eval.get("weighted_f1"),
            "val_loss": val_eval.get("mean_loss"),
            "best_epoch": conv.get("best_epoch"),
            "best_step": conv.get("best_step"),
            "min_eval_loss_epoch": conv.get("min_eval_loss_epoch"),
            "min_eval_loss": conv.get("min_eval_loss"),
            "final_epoch_eval_macro_f1": conv.get("final_epoch_eval_macro_f1"),
            "final_epoch_eval_loss": conv.get("final_epoch_eval_loss"),
            "total_train_time_s": eff.get("total_train_time_s"),
            "peak_gpu_memory_mb": eff.get("peak_gpu_memory_mb"),
            "saved_checkpoint_mb": eff.get("saved_checkpoint_mb"),
            "weights_file_mb": infer_weights_file_mb(mode_dir, train_summary),
            "inference_throughput_samples_per_s": val_eval.get("throughput_samples_per_s"),
            "test_macro_f1": test_eval.get("macro_f1") if test_eval else None,
            "test_accuracy": test_eval.get("accuracy") if test_eval else None,
        }
        summary_rows.append(row)
        summary_by_mode[mode] = row

    # 4. Write JSON, CSVs, and convergence plot
    summary_json_path = results_dir / "lora_ablation_summary.json"
    summary_csv_path = results_dir / "lora_ablation_summary.csv"
    curves_csv_path = results_dir / "lora_convergence_curves.csv"
    plot_path = results_dir / "lora_convergence_curves.png"

    summary_json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    with curves_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(all_curve_rows)

    plot_convergence_curves(curves_by_mode, summary_by_mode, plot_path)

    print_summary_table(summary_rows)
    print(f"Saved summary JSON : {summary_json_path}")
    print(f"Saved summary CSV  : {summary_csv_path}")
    print(f"Saved curves CSV   : {curves_csv_path}")
    print(f"Saved curves plot  : {plot_path}")


if __name__ == "__main__":
    main()
