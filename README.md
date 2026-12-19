# Project 11: Parameter-Efficient Fine-Tuning with LoRA

192.151 Introduction to Deep Learning (2026W) — Text classification with **SmolLM2-360M** (`HuggingFaceTB/SmolLM2-360M`) and LoRA.

## Environment Setup

```powershell
# 1. Create and activate virtual environment (Python 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch with CUDA 12.8 support
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 3. Install Hugging Face fine-tuning tools and dependencies
pip install -r requirements.txt
```
