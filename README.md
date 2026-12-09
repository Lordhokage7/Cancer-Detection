# Histopathologic Patch Cancer Detection

End-to-end deep learning pipeline for binary metastatic cancer detection on 96×96 RGB histopathology tissue patches from the Kaggle *Histopathologic Cancer Detection* dataset (derived from PatchCamelyon / PCam), complete with Grad-CAM explainability and a Streamlit research prototype.

> **Disclaimer:** Research prototype. Not for clinical diagnosis.

---

## Project Structure

```text
cancer-detection/
  data/            # raw/ and processed/ (gitignored, never committed)
  notebooks/       # 01_eda.ipynb, 02_training.ipynb
  src/             # data.py, models.py, train.py, evaluate.py, tune.py, predict.py, build_report.py
  app/             # app.py (Streamlit) and samples/ (6 demo test patches)
  tests/           # test_data.py, test_models.py, test_predict.py
  reports/         # figures/, report.md, report.docx, history_*.json, *.json
  slides/          # presentation.pptx
  checkpoints/     # *_best.pt (gitignored), thresholds.json, model_b.json, final_model.json
  requirements.txt
  pyproject.toml
  README.md
```

---

## Setup

Requires Python 3.10+ (tested on Python 3.11.9, Windows 11, NVIDIA GeForce RTX 4090 Laptop GPU).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Windows CUDA Note:** Line 1 of `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cu126` so `torch==2.14.1+cu126` and `torchvision==0.29.1+cu126` install the CUDA-enabled Windows wheels automatically from the pinned requirements file.

---

## Data Download

### Option 1: Kaggle API (Recommended)
1. Create an API token in Kaggle (**Settings → API → Create New Token**) and place `kaggle.json` (or `access_token`) in `%USERPROFILE%\.kaggle\` (`~/.kaggle/`).
2. Accept the competition rules at [kaggle.com/competitions/histopathologic-cancer-detection](https://www.kaggle.com/competitions/histopathologic-cancer-detection).
3. Download and extract into `data/raw/`:
   ```powershell
   kaggle competitions download -c histopathologic-cancer-detection -p data\raw
   tar -xf data\raw\histopathologic-cancer-detection.zip -C data\raw
   ```

### Option 2: Manual Download
1. Download `histopathologic-cancer-detection.zip` from the Kaggle competition page.
2. Extract `train/`, `test/`, `train_labels.csv`, and `sample_submission.csv` into `cancer-detection/data/raw/`.

Then verify image integrity, create deterministic 70/15/15 splits, check pixel-hash duplicates, and pack contiguous `uint8` arrays:
```powershell
python -c "from src.data import verify_dataset, create_stratified_splits, deduplicate_splits, pack_splits_memmap; verify_dataset(); create_stratified_splits(); deduplicate_splits(); pack_splits_memmap()"
```

---

## Training & Tuning

```powershell
# Model A: 4-block Custom CNN (96x96)
python -m src.train --model custom_cnn

# Model B variants: ResNet18 (96x96, LOW_RESOURCE=True default)
python -m src.train --model resnet18
python -m src.train --model resnet18_full
python -m src.train --model resnet18_nomaxpool

# Phase 5: Single evaluation on held-out test.csv + Grad-CAM + CIs
python -m src.evaluate

# Phase 6: 8-trial Optuna search (30% train, VAL only) + full retrain + final selection
python -m src.tune

# Phase 8: Rebuild report.md, report.docx, and presentation.pptx from JSON artifacts
python -m src.build_report
```

### Running on a smaller GPU
By default, `LOW_RESOURCE = True` is enabled in `src/data.py` so training fits comfortably within modest VRAM and keeps Windows responsive:

| Setting | Low-Resource Default (`LOW_RESOURCE=True`) | Full-Resource Option (`--no-low-resource`) | Purpose |
| :--- | :--- | :--- | :--- |
| **Model B** (`--model`) | `resnet18` / `resnet18_nomaxpool` | `resnet50` | Lighter backbone (~11.3M vs ~24.0M params) |
| **Image Size** | `96×96` (native) | `128×128` (`resnet50`) | Avoids upscaling memory/compute overhead |
| **Batch Size** (`--batch-size`) | `64` | `256` | Lower activation VRAM footprint |
| **Gradient Accumulation** (`--grad-accum-steps`) | `4` | `1` | Keeps effective batch size at `256` |
| **DataLoader Workers** (`--num-workers`) | `2` (`prefetch_factor=2`, `persistent_workers=True`) | `4` (`prefetch_factor=4`) | Lower host RAM / IPC pressure |
| **VRAM Cap** | `50%` (`set_per_process_memory_fraction(0.5)`) | `50%` | Prevents GPU OOM on shared displays |
| **Quick Subset** (`--batches_per_epoch`) | `None` (full epoch) | e.g., `--batches_per_epoch 200` | Fast smoke/dev runs on random subset |

Training scripts also automatically set Windows process priority to `BELOW_NORMAL_PRIORITY_CLASS` and use mixed precision (`AMP`) + `channels_last` memory format.

---

## Running Tests

```powershell
pytest -v
```

Covers data integrity, split zero-leakage & pixel deduplication (`tests/test_data.py`), model shapes, freezing, batch-64 VRAM check, Grad-CAM, Optuna smoke test (`tests/test_models.py`), and prediction/validation/threshold switching (`tests/test_predict.py`).

---

## Running the Web App

```powershell
streamlit run app\app.py
```

- Includes 6 confident held-out test patches in `app/samples/` (`cancer_1..3.tif`, `normal_1..3.tif`) and one-click demo buttons so you can test the UI without downloading the full Kaggle dataset.
- Displays the center `32×32` target box alongside the ResNet `layer4` Grad-CAM overlay and lets you toggle between `High recall (default)` (`thr=0.59`) and `Balanced (best F1)` (`thr=0.68`).

---

## Results Summary (Held-Out Test Set, `n = 33,004`, Val-Only Thresholds)

| Model | Operating Point (Val Thr) | ROC-AUC (95% CI) | Recall (95% CI) | F1 (95% CI) | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `custom_cnn` (Model A) | Best F1 (`0.83`) | 0.9820 `[0.9807, 0.9832]` | 0.9165 `[0.9118, 0.9210]` | 0.9231 `[0.9199, 0.9261]` | 0.9382 |
| `custom_cnn` (Model A) | High Recall (`0.66`) | 0.9820 `[0.9807, 0.9832]` | 0.9520 `[0.9485, 0.9555]` | 0.9149 `[0.9115, 0.9179]` | 0.9283 |
| `resnet18_nomaxpool` (Model B) | Best F1 (`0.70`) | 0.9843 `[0.9832, 0.9854]` | 0.9211 `[0.9162, 0.9256]` | 0.9278 `[0.9246, 0.9308]` | 0.9419 |
| `resnet18_nomaxpool` (Model B) | High Recall (`0.46`) | 0.9843 `[0.9832, 0.9854]` | 0.9520 `[0.9480, 0.9554]` | 0.9197 `[0.9163, 0.9229]` | 0.9326 |
| **`resnet18_nomaxpool_tuned` (Final)** | Best F1 (`0.68`) | **0.9919** `[0.9911, 0.9927]` | 0.9434 `[0.9393, 0.9473]` | **0.9505** `[0.9478, 0.9531]` | **0.9602** |
| **`resnet18_nomaxpool_tuned` (Final)** | High Recall (`0.59`) | **0.9919** `[0.9911, 0.9927]` | **0.9510** `[0.9473, 0.9548]` | 0.9494 `[0.9467, 0.9521]` | 0.9589 |

Paired bootstrap (1,000 resamples): `resnet18_nomaxpool_tuned` vs. untuned `resnet18_nomaxpool` $\Delta\text{AUC} = +0.0076$, 95% CI `[+0.0069, +0.0083]` (excludes `0`).

---

## Limitations

- **Random patch splits**: Splits are random by patch. The dataset has no slide/patient IDs, so same-slide patches may appear across train, val, and test splits, potentially making metrics optimistic.
- **Single dataset & no demographics**: Camelyon16 lymph node patches only; no patient demographics or external hospital/scanner validation.
- **Not calibrated for clinical use**: Probabilities come from `pos_weight`-trained logits; this software is strictly a research prototype and **not for clinical diagnosis**.
