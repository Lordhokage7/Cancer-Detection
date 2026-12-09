# Histopathologic Patch Cancer Detection — Technical Report

## 1. Abstract
This project builds and evaluates an end-to-end deep learning system for binary metastatic cancer detection on 220,025 histopathology image patches (96x96 RGB) from the Kaggle Histopathologic Cancer Detection dataset. Under a low-resource training profile (batch size 64 with 4x gradient accumulation, mixed precision AMP, and `channels_last`), we compare a 4-block custom CNN baseline (`custom_cnn`) against three ImageNet-pretrained ResNet18 variants (`resnet18`, `resnet18_full`, and `resnet18_nomaxpool`, which removes the stem max-pooling layer to preserve 48x48 spatial detail). Using validation-only model selection and threshold tuning, Optuna-tuned `resnet18_nomaxpool_tuned` achieved a held-out test ROC-AUC of **0.9919** (95% CI [0.9911, 0.9927]), F1 of **0.9505** at the balanced threshold (`0.68`), and Recall of **0.9510** at the high-recall threshold (`0.59`). Paired bootstrap testing confirms a statistically significant AUC gain over both untuned `resnet18_nomaxpool` (+0.0076, 95% CI [0.0069, 0.0083]) and `custom_cnn` (+0.0099, 95% CI [0.0090, 0.0109]). A Streamlit prototype with Grad-CAM visualizations is provided strictly for research demonstration and is not intended for clinical diagnosis.

## 2. Introduction
Manual microscopic examination of sentinel lymph node biopsies for metastatic breast cancer is time-consuming and prone to inter-observer variability, particularly for small tumor cell clusters. Automated patch-level screening models can assist pathologists by flagging suspicious regions while providing visual attribution via Grad-CAM. Because missed malignancies (false negatives) carry far higher clinical risk than false alarms, this pipeline explicitly prioritizes Recall alongside overall discrimination (ROC-AUC).

## 3. Dataset
We use the Kaggle *Histopathologic Cancer Detection* dataset (derived from PatchCamelyon / PCam). Automated integrity verification confirmed **220,025** labeled training `.tif` patches (`96x96x3` RGB) matching `train_labels.csv` 1:1 (`0` missing, `0` unlabeled, `0` duplicate IDs, `0` corrupt train images) and **57,458** unlabeled competition test files (`0` corrupt). Class distribution is moderately imbalanced: **130,908** negative (59.50%) vs. **89,117** positive (40.50%). The dataset provides **no patient demographics (age, sex, ethnicity), clinical metadata, or slide/patient identifiers**.

We created deterministic stratified 70/15/15 splits (`seed=42`): **Train = 154,017**, **Val = 33,004**, and **Test = 33,004**. BLAKE2b pixel-content hashing across all 220,025 patches confirmed **0** within-split and **0** cross-split pixel duplicates (`0` dropped).

## 4. Methodology
- **Patch-Level Classification Rule**: The model classifies individual `96x96` pixel tissue patches rather than whole-slide images. Ground-truth positive labels indicate tumor tissue within the **center `32x32` pixel region** only.
- **Preprocessing & Augmentation**: ImageNet mean/std normalization (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`). Train-only GPU augmentations (`RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(90)`, `ColorJitter`); deterministic evaluation transforms for val and test.
- **Class Imbalance & Compute Profile**: `BCEWithLogitsLoss` weighted with `pos_weight = n_neg / n_pos = 1.4689` computed strictly from the train split. Models trained under `LOW_RESOURCE=True` (`batch_size=64` with `4x` gradient accumulation, effective batch `256`, AMP mixed precision, `channels_last`, 50% VRAM cap, and Windows `BELOW_NORMAL` priority).
- **Model Variants**: Model A (`custom_cnn`, 4 conv blocks from scratch) vs. Model B ResNet18 variants: `resnet18` (2-stage `layer4` fine-tune), `resnet18_full` (2 epochs head-only + cosine full unfreeze with discriminative LRs `1e-5 / 5e-5 / 1e-3`), and `resnet18_nomaxpool` (replaces stem `maxpool` with `nn.Identity()` to preserve `48x48` spatial resolution).
- **Strict Val/Test Separation**: Best checkpoints were selected solely by validation ROC-AUC, and `best_f1` / `high_recall` (`Recall >= 0.95`) decision thresholds were tuned on validation probabilities only. The held-out test split (`n = 33,004`) was evaluated **once** per model.

## 5. Exploratory Data Analysis
- **Figure 1** (`reports/figures/class_distribution.png`): Class and stratified split counts across 220,025 patches.
- **Figure 2** (`reports/figures/samples_grid.png`): 16 No Cancer vs. 16 Cancer patches (`seed=42`) with center `32x32` boxes.
- **Figure 3** (`reports/figures/intensity_stats.png`): Stratified RGB & brightness histograms (`n = 20,000`), showing lower brightness in Cancer (`148.34 +/- 31.40`) vs. No Cancer (`159.86 +/- 47.95`) and a `-17.10` Green-channel shift, but heavy distribution overlap requiring spatial deep features.

## 6. Results
### Table 1: Phase 4b Validation-Only Comparison (n = 33,004)
| Model | Best Epoch | Val ROC-AUC | Best-F1 Thr | Val Recall @ Best-F1 | Val F1 @ Best-F1 | High-Recall Thr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| custom_cnn | 14 | 0.9828 | 0.83 | 0.9190 | 0.9253 | 0.66 |
| resnet18 | 7 | 0.9635 | 0.41 | 0.8839 | 0.8823 | 0.16 |
| resnet18_full | 7 | 0.9795 | 0.63 | 0.9054 | 0.9175 | 0.30 |
| resnet18_nomaxpool | 6 | 0.9837 | 0.70 | 0.9214 | 0.9293 | 0.46 |

### Table 2: Held-Out Test Set Performance with 95% Bootstrap CIs (1,000 Resamples, n = 33,004)
| Model | Operating Point (Val Thr) | ROC-AUC (95% CI) | Recall (95% CI) | F1 (95% CI) | Precision | Accuracy | TP / TN / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `custom_cnn` (Model A) | Best F1 (`0.83`) | 0.9820 [0.9807, 0.9832] | 0.9165 [0.9118, 0.9210] | 0.9231 [0.9199, 0.9261] | 0.9299 | 0.9382 | 12,251 / 18,713 / 924 / 1,116 |
| `custom_cnn` (Model A) | High Recall (`0.66`) | 0.9820 [0.9807, 0.9832] | 0.9520 [0.9485, 0.9555] | 0.9149 [0.9115, 0.9179] | 0.8805 | 0.9283 | 12,726 / 17,910 / 1,727 / 641 |
| `resnet18_nomaxpool` (Model B) | Best F1 (`0.70`) | 0.9843 [0.9832, 0.9854] | 0.9211 [0.9162, 0.9256] | 0.9278 [0.9246, 0.9308] | 0.9345 | 0.9419 | 12,313 / 18,774 / 863 / 1,054 |
| `resnet18_nomaxpool` (Model B) | High Recall (`0.46`) | 0.9843 [0.9832, 0.9854] | 0.9520 [0.9480, 0.9554] | 0.9197 [0.9163, 0.9229] | 0.8894 | 0.9326 | 12,726 / 18,055 / 1,582 / 641 |
| `resnet18_nomaxpool_tuned` (Final) | Best F1 (`0.68`) | **0.9919** [0.9911, 0.9927] | 0.9434 [0.9393, 0.9473] | **0.9505** [0.9478, 0.9531] | **0.9577** | **0.9602** | 12,610 / 19,080 / 557 / 757 |
| `resnet18_nomaxpool_tuned` (Final) | High Recall (`0.59`) | **0.9919** [0.9911, 0.9927] | **0.9510** [0.9473, 0.9548] | 0.9494 [0.9467, 0.9521] | 0.9477 | 0.9589 | 12,712 / 18,936 / 701 / 655 |

### Table 3: Paired Bootstrap ROC-AUC Differences (1,000 Resamples)
| Comparison | AUC Difference | 95% Bootstrap CI | Excludes 0? |
| :--- | :---: | :---: | :---: |
| Untuned Model B (`resnet18_nomaxpool`) - Model A (`custom_cnn`) | +0.0023 | [0.0013, 0.0034] | Yes |
| Tuned Final (`resnet18_nomaxpool_tuned`) - Untuned (`resnet18_nomaxpool`) | +0.0076 | [0.0069, 0.0083] | Yes |
| Tuned Final (`resnet18_nomaxpool_tuned`) - Model A (`custom_cnn`) | +0.0099 | [0.0090, 0.0109] | Yes |

**Recall Tradeoff**: Switching `resnet18_nomaxpool_tuned` from `best_f1` (`0.68`) to `high_recall` (`0.59`) reduces missed cancers (FN) from **757** to **655** (saving **102** positive patches), while increasing false alarms (FP) from **557** to **701** (+144 false positives). For untuned `resnet18_nomaxpool`, `high_recall` reduces FN from **1,054** to **641** at the cost of increasing FP from **863** to **1,582**.

**Grad-CAM Findings**: Visualizations on `custom_cnn` (last conv block) and `resnet18_nomaxpool` (`layer4`) show strong center-box focus for true positives. Notably, several false positives fire strongly **outside** the center `32x32` box on suspicious border tissue—reflecting the dataset's center-only labeling rule where outer tumor tissue does not make a patch positive.

## 7. Fine-Tuning
Optuna ran **8** trials with `MedianPruner` on a random 30% subset of train (`46,205` patches) evaluated on full validation (`33,004` patches) for up to 4 epochs. **Trial 0** achieved the highest search validation ROC-AUC (`0.9721`) with `lr_head=0.000711`, `backbone_scale=0.1785`, `dropout=0.4`, `optimizer=adamw`, and `weight_decay=2.05e-05`. Trials 2, 3, 4, 5, 6, 7 were pruned early by `MedianPruner`.

**Honest Interpretation**: Because Trial 0 won at the start and most subsequent trials were pruned, the gain from untuned `resnet18_nomaxpool` (val AUC `0.9837`, stopped at epoch 6) to tuned `resnet18_nomaxpool_tuned` (val AUC `0.9914`) likely comes primarily from completing the full **10-epoch** retrain with the tuned head learning rate (`7.11e-04`), higher backbone scale, and `dropout=0.4`. The best checkpoint occurred at **epoch 10 (the 10-epoch cap)**, suggesting longer training could improve performance further. Only one training run was executed per model, so run-to-run seed variance is not measured.

## 8. Limitations & Ethics
- **Random Patch Splits (No Slide/Patient IDs)**: Splits are random by patch. The dataset has no slide or patient IDs, so patches from the same physical slide may appear across train, val, and test splits, meaning reported metrics may be optimistic.
- **Single Dataset / Domain**: All patches come from Camelyon16 sentinel lymph node sections; there is no external validation across scanners, staining protocols, or tissue types.
- **No Patient Demographics**: No age, sex, ethnicity, or clinical metadata exist, preventing subgroup fairness auditing.
- **Calibration & Clinical Risk**: Output probabilities are uncalibrated (`pos_weight`-adjusted logits) and false negatives remain clinically costly.
- **Intended Use**: Research prototype only. **Not for clinical diagnosis.**

## 9. Conclusion
Removing ResNet18's stem max-pooling layer (`resnet18_nomaxpool`) preserved critical `48x48` cellular morphology and improved discrimination over both `resnet18` (`layer4`-only) and `custom_cnn`. Full 10-epoch retraining with Optuna-selected hyperparameters yielded a test ROC-AUC of **0.9919** and **95.10%** Recall at the high-recall threshold, deployed in an interactive Grad-CAM Streamlit prototype.

## 10. References
1. Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation Equivariant CNNs for Digital Pathology. *MICCAI 2018* (PatchCamelyon / PCam).
2. Kaggle. (2018). *Histopathologic Cancer Detection* Competition. https://www.kaggle.com/competitions/histopathologic-cancer-detection
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*.
4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV 2017*.
5. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD 2019*.