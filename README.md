# Project 11: Parameter-Efficient Fine-Tuning with LoRA

192.151 Introduction to Deep Learning (2026W) — Text classification with **SmolLM2-360M** (`HuggingFaceTB/SmolLM2-360M`) and LoRA.

## Environment Setup

Requires Python 3.12+.

### Windows (NVIDIA CUDA)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA 12.8 support
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Install Hugging Face fine-tuning tools and dependencies
pip install -r requirements.txt
```

### macOS (Apple Silicon MPS / CPU)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install PyTorch (includes Apple Silicon MPS support by default)
pip install torch

# 3. Install Hugging Face fine-tuning tools and dependencies
pip install -r requirements.txt
```

> **Note for macOS:** `bitsandbytes` is mainly used for 4-bit/8-bit QLoRA on NVIDIA CUDA GPUs. If `pip install -r requirements.txt` runs into issues with `bitsandbytes` on your Mac, install the remaining packages without it (standard LoRA and full fine-tuning run natively on MPS/CPU).

## Download Model & Dataset

Download `HuggingFaceTB/SmolLM2-360M` into `models/SmolLM2-360M/` and `SetFit/sst5` into `data/sst5/` (both directories are gitignored):

```bash
python scripts/download_assets.py
```

## Training & Evaluation

```bash
# Run the full end-to-end pipeline (downloads model/dataset if missing,
# trains head_only, then trains & evaluates lora_attn, lora_mlp, and lora_both)
python scripts/train_all.py

# Train the head-only (linear probe) baseline on SST-5
python scripts/train.py --mode head_only --epochs 5 --output-dir outputs/head_only

# Train an individual LoRA ablation (lora_attn, lora_mlp, or lora_both) for 10 epochs
# while keeping all per-epoch adapter checkpoints and live epoch_metrics.{csv,jsonl}
python scripts/train.py --mode lora_both --epochs 10 --keep-epoch-checkpoints

# Run the full 3-ablation convergence study (lora_attn, lora_mlp, lora_both),
# evaluate best checkpoints, and generate summary tables + convergence plots under results/
python scripts/run_lora_ablations.py

# Evaluate the best saved checkpoint (or adapter) on the validation split
python scripts/evaluate.py --model-path outputs/lora_both

# Evaluate a specific intermediate epoch checkpoint directly
python scripts/evaluate.py --model-path outputs/lora_both/checkpoint-534

# Evaluate and export metrics to JSON (for report tables/plots)
python scripts/evaluate.py --model-path outputs/head_only --output-json results/head_only_val.json
```
