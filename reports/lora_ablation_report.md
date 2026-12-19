# Project 11 Report: LoRA Target-Module Ablations & Convergence Study

**Model:** `HuggingFaceTB/SmolLM2-360M` (`models/SmolLM2-360M`)  
**Dataset:** `SetFit/sst5` (5-class sentiment classification — `8,544` train / `1,101` validation / `2,210` held-out test)  
**Date:** 2026-12-19  
**Branch:** `initial_setup`

---

## 1. Executive Summary

We evaluated all three LoRA target-module placements on **SmolLM2-360M** over **10 full epochs** (`2,670` steps, no early stopping) and compared them against the frozen-backbone linear probe baseline (`head_only`):

- **`lora_attn`** — Attention projections only (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
- **`lora_mlp`** — MLP projections only (`gate_proj`, `up_proj`, `down_proj`)
- **`lora_both`** — All 7 linear projections per transformer block (`q/k/v/o` + `gate/up/down`)

**Headline results (SST-5 Validation Split):**
- **`lora_both`** achieves the highest overall validation performance at **`53.79%` Macro-F1** and **`54.31%` Accuracy** (`+9.41` Macro-F1 pts and `+6.99` Acc pts over `head_only`), training only **`1.19%`** of parameters and storing an **`8.35 MB`** adapter (`82.7×` smaller than a full `bf16` checkpoint).
- **`lora_attn`** delivers the highest parameter and storage efficiency: **`52.99%` Macro-F1** (`+8.61` pts over `head_only`) using only **`0.45%`** trainable parameters and a **`3.17 MB`** adapter (`217.7×` smaller).
- **`lora_mlp`** reaches **`53.14%` Macro-F1 / `54.13%` Accuracy** with the fastest LoRA training time (`655.4 s`) and highest LoRA inference throughput (`327.1 samples/s`).
- **Convergence window:** All three LoRA modes reach **minimum validation loss at epoch 3** (`1.027–1.045`) and **peak Validation Macro-F1 at epoch 4**, after which overfitting intensifies in direct proportion to trainable adapter capacity.

---

## 2. Experimental Setup

| Setting | Value |
| :--- | :--- |
| Base Architecture | `LlamaForSequenceClassification` (`SmolLM2-360M`, 32 layers, 5 output classes) |
| Precision | Frozen backbone in `bf16` + trainable LoRA (`A`/`B`) & `score` head in `fp32` under CUDA `bf16` AMP; best adapter saved in `bf16` |
| LoRA Config | `r = 8`, `alpha = 16`, `dropout = 0.05`, `bias = "none"`, `modules_to_save = ["score"]` |
| Optimizer & Schedule | `adamw_torch`, `lr = 2e-4` (LoRA) / `1e-3` (`head_only`), `weight_decay = 0.01`, linear decay with `10%` warmup |
| Batch & Sequence | Train batch `32` (`267` steps/epoch), eval batch `64` (Trainer) / `32` (`evaluate.py`), `max_length = 128` |
| Epochs & Selection | `10` epochs (`2,670` steps, no early stopping) for LoRA ablations; `5` epochs for `head_only`; best checkpoint selected by Validation Macro-F1 |
| Seed & Evaluation | `seed = 42`; validation split evaluated cleanly (`test` split kept untouched) |

---

## 3. Unified Performance & Efficiency Summary

All validation metrics and inference throughput values below come from `scripts/evaluate.py` (`bf16` on CUDA, `batch_size = 32`).

| Mode | Epochs | Trainable Params | Total Params | Trainable % | Val Macro-F1 | Val Accuracy | Val Weighted-F1 | Val CE Loss | Best Epoch | Min Loss Epoch | Train Time | Peak Train VRAM | Best Weights | 10 Ckpts Total | Eval Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `head_only` | 5 | `4,800` | `361,825,920` | `0.001%` | `44.38%` | `47.32%` | `45.97%` | `1.2029` | `4` | `5` | `94.4 s` | `803.9 MB` | `690.16 MB` *(full)* | — | `470.4 samp/s` |
| `lora_attn` | 10 | `1,643,200` | `363,469,120` | `0.452%` | `52.99%` | `53.50%` | `53.12%` | `1.0625` | `4` | `3` | `743.4 s` | `4173.8 MB` | `3.17 MB` | `96.76 MB` | `298.1 samp/s` |
| `lora_mlp` | 10 | `2,708,160` | `364,534,080` | `0.743%` | `53.14%` | `54.13%` | `53.67%` | `1.0820` | `4` | `3` | `655.4 s` | `4337.5 MB` | `5.19 MB` | `137.30 MB` | `327.1 samp/s` |
| `lora_both` | 10 | `4,346,560` | `366,172,480` | `1.187%` | **`53.79%`** | **`54.31%`** | **`53.82%`** | `1.1406` | `4` | `3` | `1033.2 s` | `5328.8 MB` | `8.35 MB` | `200.12 MB` | `252.0 samp/s` |

---

## 4. Convergence & Overfitting Analysis

![LoRA Target-Module Convergence Curves](figures/lora_convergence_curves.png)

### Per-Epoch Validation Progression (Trainer Logs)

| Epoch | Step | `lora_attn` Train Loss | `lora_attn` Val Loss | `lora_attn` Val F1 | `lora_mlp` Train Loss | `lora_mlp` Val Loss | `lora_mlp` Val F1 | `lora_both` Train Loss | `lora_both` Val Loss | `lora_both` Val F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 267 | `1.4885` | `1.1327` | `38.75%` | `1.4421` | `1.1432` | `40.91%` | `1.4175` | `1.1031` | `40.97%` |
| 2 | 534 | `1.0042` | `1.0600` | `49.60%` | `1.0000` | `1.0514` | `51.41%` | `0.9843` | `1.0358` | `51.71%` |
| 3 | 801 | `0.9141` | **`1.0450`** | `51.12%` | `0.8974` | **`1.0274`** | `52.62%` | `0.8673` | **`1.0286`** | `52.42%` |
| 4 | 1068 | `0.8340` | `1.0617` | **`52.98%`** | `0.7753` | `1.0834` | **`52.88%`** | `0.7140` | `1.1394` | **`53.19%`** |
| 5 | 1335 | `0.7527` | `1.1589` | `49.50%` | `0.6138` | `1.2464` | `51.44%` | `0.5150` | `1.3695` | `49.99%` |
| 6 | 1602 | `0.6545` | `1.1883` | `50.15%` | `0.4287` | `1.4638` | `49.27%` | `0.3040` | `1.7802` | `50.83%` |
| 7 | 1869 | `0.5493` | `1.3078` | `50.71%` | `0.2525` | `1.9927` | `48.66%` | `0.1341` | `2.4658` | `49.90%` |
| 8 | 2136 | `0.4436` | `1.4324` | `50.22%` | `0.1153` | `2.5187` | `47.56%` | `0.0488` | `2.9579` | `50.22%` |
| 9 | 2403 | `0.3529` | `1.5181` | `49.48%` | `0.0452` | `2.9098` | `48.54%` | `0.0151` | `3.1850` | `51.10%` |
| 10 | 2670 | `0.2963` | `1.5766` | `49.22%` | `0.0185` | `3.0447` | `49.09%` | `0.0048` | `3.2938` | `50.86%` |

*Note: Trainer logs evaluate the `fp32` active adapter before casting to `bf16` for final checkpoint export; post-export `evaluate.py` (`bf16`) yields `52.99%` / `53.14%` / `53.79%` Macro-F1 for the epoch-4 checkpoints.*

### Observations on Overfitting Dynamics
1. **Shared sweet spot (Epochs 3–4):** Every mode minimizes validation cross-entropy at **epoch 3** and peaks in Macro-F1 at **epoch 4** as decision boundaries sharpen just before calibration degrades.
2. **Capacity-driven memorization:**
   - `lora_attn` (1.64M params) exhibits mild regularization from its smaller capacity: training loss falls gradually to `0.296` and validation loss reaches `1.577` by epoch 10.
   - `lora_mlp` (2.71M params) and `lora_both` (4.35M params) memorize the `8,544` SST-5 training reviews almost completely (`train_loss = 0.018` and `0.005`), causing overconfident misclassifications that push validation CE loss past `3.0`.
   - Interestingly, `lora_both` still retains the highest late-epoch Macro-F1 (`50.86%` at epoch 10 vs `49.22%` / `49.09%`), indicating its argmax decision boundary degrades less severely than its calibration.

---

## 5. Per-Class Breakdown & Error Analysis

### Per-Class Validation F1-Score (Best Checkpoints)

| Class (Support) | `head_only` | `lora_attn` | `lora_mlp` | `lora_both` | Gain (`lora_both` vs `head_only`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `very negative` (139) | `36.21%` | `55.40%` | `55.32%` | **`59.41%`** | `+23.20 pts` |
| `negative` (289) | `53.82%` | `57.95%` | **`59.15%`** | `58.64%` | `+4.82 pts` |
| `neutral` (229) | `32.88%` | `38.85%` | **`41.45%`** | `39.90%` | `+7.02 pts` |
| `positive` (279) | `53.99%` | `57.38%` | **`58.79%`** | `57.89%` | `+3.90 pts` |
| `very positive` (165) | `45.02%` | **`55.37%`** | `51.02%` | `53.10%` | `+8.08 pts` |
| **Macro F1** (1,101) | `44.38%` | `52.99%` | `53.14%` | **`53.79%`** | **`+9.41 pts`** |

LoRA adaptation produces the largest gains on the **extreme sentiment classes** (`very negative`: `+23.2` pts; `very positive`: `+8.1–10.4` pts) and the difficult **`neutral` class** (`+7.0–8.6` pts), where a frozen linear probe struggles to separate fine-grained sentiment intensity.

### Confusion Matrix — Best Model (`lora_both`, Epoch 4)

Rows = true label, columns = predicted label:

| True \ Pred | `v.neg` | `neg` | `neu` | `pos` | `v.pos` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`v.neg`** | **90** | 41 | 6 | 2 | 0 |
| **`neg`** | 63 | **173** | 46 | 7 | 0 |
| **`neu`** | 8 | 72 | **82** | 64 | 3 |
| **`pos`** | 3 | 12 | 43 | **176** | 45 |
| **`v.pos`** | 0 | 3 | 5 | 80 | **77** |

Errors remain heavily concentrated on **adjacent sentiment classes** (e.g., `neutral` confused with `negative`/`positive`, and `very positive` predicted as `positive`), with almost zero extreme polarity inversions (`v.neg` ↔ `v.pos` is `0` in both directions).

---

## 6. Takeaways & Recommendations for Next Steps

1. **Optimal training horizon:** Use **4 epochs** (or early stopping monitoring `eval_macro_f1`) for upcoming rank ablations (`r ∈ {2, 4, 8, 16, 32}`), QLoRA, and full fine-tuning runs to avoid spending 60% of training time in the overfitting regime.
2. **Module placement choice:**
   - Default to **`lora_both`** when maximizing task quality (`53.79%` Macro-F1, `8.35 MB` adapter).
   - Use **`lora_attn`** when minimizing trainable parameter count / adapter footprint (`3.17 MB`, `0.45%` params) with only a `-0.80` pt Macro-F1 tradeoff.
   - Note that **`lora_mlp`** alone slightly outperforms `lora_attn` on both Macro-F1 (`+0.15` pts) and Accuracy (`+0.63` pts) while running faster on CUDA (`655 s` vs `743 s`), confirming that MLP projections carry substantial task-adaptation capacity in SmolLM2.
3. **Held-out test evaluation:** Keep the `test` split locked until final model/hyperparameter selection (after rank sweep, QLoRA, and full fine-tuning), then run `python scripts/run_lora_ablations.py --skip-train --eval-test` once for final reporting.

---

## 7. Reproducibility

```powershell
# Re-run the full 10-epoch LoRA target-module ablation study
.\.venv\Scripts\python.exe scripts\run_lora_ablations.py

# Re-evaluate existing checkpoints and regenerate CSV/JSON/plots without retraining
.\.venv\Scripts\python.exe scripts\run_lora_ablations.py --skip-train

# Evaluate any intermediate epoch checkpoint directly (e.g., epoch 3 = step 801)
.\.venv\Scripts\python.exe scripts\evaluate.py --model-path outputs\lora_both\checkpoint-801
```
