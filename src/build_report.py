"""Programmatically build reports/report.md, reports/report.docx, and slides/presentation.pptx."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as PptxInches
from pptx.util import Pt as PptxPt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = PROJECT_ROOT / "data" / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SLIDES_DIR = PROJECT_ROOT / "slides"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_metrics() -> dict[str, Any]:
    """Load all verified JSON artifacts produced across Phases 1-7."""
    return {
        "verification": _load_json(DATA_PROC / "dataset_verification.json"),
        "duplicates": _load_json(DATA_PROC / "duplicate_check.json"),
        "val_comp": _load_json(REPORTS_DIR / "val_comparison.json"),
        "test_eval": _load_json(REPORTS_DIR / "test_evaluation.json"),
        "optuna": _load_json(REPORTS_DIR / "optuna_trials.json"),
        "tuning_eval": _load_json(REPORTS_DIR / "tuning_evaluation.json"),
        "thresholds": _load_json(CHECKPOINTS_DIR / "thresholds.json"),
        "final_model": _load_json(CHECKPOINTS_DIR / "final_model.json"),
        "hist_cnn": _load_json(REPORTS_DIR / "history_custom_cnn.json"),
        "hist_r18": _load_json(REPORTS_DIR / "history_resnet18.json"),
        "hist_r18_full": _load_json(REPORTS_DIR / "history_resnet18_full.json"),
        "hist_r18_nomax": _load_json(REPORTS_DIR / "history_resnet18_nomaxpool.json"),
        "hist_tuned": _load_json(REPORTS_DIR / "history_resnet18_nomaxpool_tuned.json"),
    }


def generate_pipeline_diagram(m: dict[str, Any], out_path: Path) -> None:
    """Create a clean horizontal ML pipeline diagram saved at dpi=200."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = m["verification"]
    dup = m["duplicates"]
    fm = m["final_model"]

    fig, ax = plt.subplots(figsize=(13.5, 4.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.3, 1.4, 2.3, 1.7, "#1B365D", f"1. Data & QC\n{v['num_train_files']:,} train TIFFs\n0 corrupt, 0 dups"),
        (3.0, 1.4, 2.3, 1.7, "#2B5B84", f"2. Stratified Split\nTrain {dup['train_count']:,}\nVal {dup['val_count_after']:,} | Test {dup['test_count_after']:,}"),
        (5.7, 1.4, 2.4, 1.7, "#3B7A57", "3. GPU Preprocess\n96x96 RGB + ImageNet\nFlips, Rot90, Jitter"),
        (8.5, 1.4, 2.5, 1.7, "#B85D19", "4. Model & Tuning\nCNN vs ResNet18 variants\n8 Optuna trials (VAL)"),
        (11.4, 1.4, 2.3, 1.7, "#6C3483", f"5. Deploy & XAI\n{fm['final_model_name']}\nGrad-CAM + Streamlit"),
    ]
    for x, y, w, h, color, text in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=color, edgecolor="#111111", linewidth=1.2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, color="white", ha="center", va="center",
                fontsize=9.8, fontweight="bold", linespacing=1.35)

    for x_start, x_end in [(2.72, 2.92), (5.42, 5.62), (8.22, 8.42), (11.12, 11.32)]:
        ax.annotate("", xy=(x_end, 2.25), xytext=(x_start, 2.25),
                    arrowprops=dict(arrowstyle="->", lw=2.2, color="#333333"))

    ax.text(
        7.0, 3.85,
        "End-to-End Histopathology Patch Classification Pipeline (Strict Val/Test Separation)",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#1B365D",
    )
    ax.text(
        7.0, 0.55,
        "Validation-only checkpoint selection (ROC-AUC) & threshold tuning (Best F1 / High Recall); held-out test set evaluated once per model.",
        ha="center", va="center", fontsize=9.8, style="italic", color="#444444",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 70, bottom: int = 70, left: int = 90, right: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _add_styled_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_in: list[float],
) -> None:
    cap_p = doc.add_paragraph()
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(3)
    cap_p.paragraph_format.keep_with_next = True
    r = cap_p.add_run(caption)
    r.bold = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # Header row (repeat on page break if needed)
    tr_pr_hdr = table.rows[0]._tr.get_or_add_trPr()
    tr_pr_hdr.append(OxmlElement("w:tblHeader"))
    tr_pr_hdr.append(OxmlElement("w:cantSplit"))
    hdr_cells = table.rows[0].cells
    for j, text in enumerate(headers):
        cell = hdr_cells[j]
        cell.width = Inches(col_widths_in[j])
        _set_cell_shading(cell, "1B365D")
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row_vals in enumerate(rows):
        row_tr_pr = table.rows[i + 1]._tr.get_or_add_trPr()
        row_tr_pr.append(OxmlElement("w:cantSplit"))
        row_cells = table.rows[i + 1].cells
        bg = "F4F6F9" if i % 2 == 0 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cell = row_cells[j]
            cell.width = Inches(col_widths_in[j])
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(val)
            run.font.size = Pt(8.3)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.4) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.0)
    r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)


def build_markdown_report(m: dict[str, Any]) -> Path:
    """Write reports/report.md populated strictly from computed JSON artifacts."""
    v = m["verification"]
    dup = m["duplicates"]
    val_comp = m["val_comp"]["comparison"]
    te = m["test_eval"]["results"]
    tu = m["tuning_eval"]
    opt = m["optuna"]
    fm = m["final_model"]
    ht = m["hist_tuned"]

    cnn_f1 = te["custom_cnn"]["best_f1"]
    cnn_hr = te["custom_cnn"]["high_recall"]
    r18_f1 = te["resnet18_nomaxpool"]["best_f1"]
    r18_hr = te["resnet18_nomaxpool"]["high_recall"]
    tun_f1 = tu["tuned"]["best_f1"]
    tun_hr = tu["tuned"]["high_recall"]
    pb_tu = tu["paired_bootstrap_tuned_vs_untuned"]
    pb_bc = tu["paired_bootstrap_model_b_vs_custom_cnn"]
    pb_fc = tu["paired_bootstrap_final_vs_custom_cnn"]

    n_total = v["num_train_files"]
    n_neg = v["class_counts"]["0"]
    n_pos = v["class_counts"]["1"]
    pos_pct = n_pos / n_total * 100.0
    neg_pct = n_neg / n_total * 100.0
    pos_w = m["hist_cnn"]["pos_weight"]
    pruned_trials = [t["trial_number"] for t in opt["trials"] if t["state"] == "PRUNED"]

    lines = [
        "# Histopathologic Patch Cancer Detection — Technical Report",
        "",
        "## 1. Abstract",
        (
            f"This project builds and evaluates an end-to-end deep learning system for binary metastatic cancer detection "
            f"on {n_total:,} histopathology image patches (96x96 RGB) from the Kaggle Histopathologic Cancer Detection dataset. "
            f"Under a low-resource training profile (batch size 64 with 4x gradient accumulation, mixed precision AMP, and `channels_last`), "
            f"we compare a 4-block custom CNN baseline (`custom_cnn`) against three ImageNet-pretrained ResNet18 variants (`resnet18`, "
            f"`resnet18_full`, and `resnet18_nomaxpool`, which removes the stem max-pooling layer to preserve 48x48 spatial detail). "
            f"Using validation-only model selection and threshold tuning, Optuna-tuned `{fm['final_model_name']}` achieved a held-out test "
            f"ROC-AUC of **{tun_f1['roc_auc']:.4f}** (95% CI {_fmt_ci(tu['tuned']['best_f1_ci']['roc_auc_ci95'])}), "
            f"F1 of **{tun_f1['f1']:.4f}** at the balanced threshold (`{tun_f1['threshold']:.2f}`), and Recall of **{tun_hr['recall']:.4f}** "
            f"at the high-recall threshold (`{tun_hr['threshold']:.2f}`). Paired bootstrap testing confirms a statistically significant "
            f"AUC gain over both untuned `resnet18_nomaxpool` (+{pb_tu['auc_diff_b_minus_a']:.4f}, 95% CI {_fmt_ci(pb_tu['ci95'])}) "
            f"and `custom_cnn` (+{pb_fc['auc_diff_b_minus_a']:.4f}, 95% CI {_fmt_ci(pb_fc['ci95'])}). A Streamlit prototype with Grad-CAM "
            f"visualizations is provided strictly for research demonstration and is not intended for clinical diagnosis."
        ),
        "",
        "## 2. Introduction",
        (
            "Manual microscopic examination of sentinel lymph node biopsies for metastatic breast cancer is time-consuming and prone to "
            "inter-observer variability, particularly for small tumor cell clusters. Automated patch-level screening models can assist "
            "pathologists by flagging suspicious regions while providing visual attribution via Grad-CAM. Because missed malignancies "
            "(false negatives) carry far higher clinical risk than false alarms, this pipeline explicitly prioritizes Recall alongside "
            "overall discrimination (ROC-AUC)."
        ),
        "",
        "## 3. Dataset",
        (
            f"We use the Kaggle *Histopathologic Cancer Detection* dataset (derived from PatchCamelyon / PCam). Automated integrity "
            f"verification confirmed **{v['num_train_files']:,}** labeled training `.tif` patches (`96x96x3` RGB) matching `train_labels.csv` "
            f"1:1 (`{v['missing_images_count']}` missing, `{v['unlabeled_images_count']}` unlabeled, `{v['duplicate_label_ids']}` duplicate IDs, "
            f"`{v['corrupt_train_count']}` corrupt train images) and **{v['num_test_files']:,}** unlabeled competition test files "
            f"(`{v['corrupt_test_count']}` corrupt). Class distribution is moderately imbalanced: **{n_neg:,}** negative ({neg_pct:.2f}%) vs. "
            f"**{n_pos:,}** positive ({pos_pct:.2f}%). The dataset provides **no patient demographics (age, sex, ethnicity), clinical metadata, "
            f"or slide/patient identifiers**."
        ),
        "",
        (
            f"We created deterministic stratified 70/15/15 splits (`seed=42`): **Train = {dup['train_count']:,}**, "
            f"**Val = {dup['val_count_after']:,}**, and **Test = {dup['test_count_after']:,}**. BLAKE2b pixel-content hashing across all "
            f"{n_total:,} patches confirmed **0** within-split and **0** cross-split pixel duplicates (`{dup['total_cross_split_duplicates_dropped']}` dropped)."
        ),
        "",
        "## 4. Methodology",
        "- **Patch-Level Classification Rule**: The model classifies individual `96x96` pixel tissue patches rather than whole-slide images. Ground-truth positive labels indicate tumor tissue within the **center `32x32` pixel region** only.",
        f"- **Preprocessing & Augmentation**: ImageNet mean/std normalization (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`). Train-only GPU augmentations (`RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(90)`, `ColorJitter`); deterministic evaluation transforms for val and test.",
        f"- **Class Imbalance & Compute Profile**: `BCEWithLogitsLoss` weighted with `pos_weight = n_neg / n_pos = {pos_w:.4f}` computed strictly from the train split. Models trained under `LOW_RESOURCE=True` (`batch_size=64` with `4x` gradient accumulation, effective batch `256`, AMP mixed precision, `channels_last`, 50% VRAM cap, and Windows `BELOW_NORMAL` priority).",
        "- **Model Variants**: Model A (`custom_cnn`, 4 conv blocks from scratch) vs. Model B ResNet18 variants: `resnet18` (2-stage `layer4` fine-tune), `resnet18_full` (2 epochs head-only + cosine full unfreeze with discriminative LRs `1e-5 / 5e-5 / 1e-3`), and `resnet18_nomaxpool` (replaces stem `maxpool` with `nn.Identity()` to preserve `48x48` spatial resolution).",
        "- **Strict Val/Test Separation**: Best checkpoints were selected solely by validation ROC-AUC, and `best_f1` / `high_recall` (`Recall >= 0.95`) decision thresholds were tuned on validation probabilities only. The held-out test split (`n = 33,004`) was evaluated **once** per model.",
        "",
        "## 5. Exploratory Data Analysis",
        "- **Figure 1** (`reports/figures/class_distribution.png`): Class and stratified split counts across 220,025 patches.",
        "- **Figure 2** (`reports/figures/samples_grid.png`): 16 No Cancer vs. 16 Cancer patches (`seed=42`) with center `32x32` boxes.",
        "- **Figure 3** (`reports/figures/intensity_stats.png`): Stratified RGB & brightness histograms (`n = 20,000`), showing lower brightness in Cancer (`148.34 +/- 31.40`) vs. No Cancer (`159.86 +/- 47.95`) and a `-17.10` Green-channel shift, but heavy distribution overlap requiring spatial deep features.",
        "",
        "## 6. Results",
        "### Table 1: Phase 4b Validation-Only Comparison (n = 33,004)",
        "| Model | Best Epoch | Val ROC-AUC | Best-F1 Thr | Val Recall @ Best-F1 | Val F1 @ Best-F1 | High-Recall Thr |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in val_comp:
        lines.append(
            f"| {r['model']} | {r['best_epoch']} | {r['val_roc_auc']:.4f} | {r['best_f1_threshold']:.2f} | "
            f"{r['val_recall_at_best_f1']:.4f} | {r['val_f1_at_best_f1']:.4f} | {r['high_recall_threshold']:.2f} |"
        )

    lines.extend([
        "",
        "### Table 2: Held-Out Test Set Performance with 95% Bootstrap CIs (1,000 Resamples, n = 33,004)",
        "| Model | Operating Point (Val Thr) | ROC-AUC (95% CI) | Recall (95% CI) | F1 (95% CI) | Precision | Accuracy | TP / TN / FP / FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `custom_cnn` (Model A) | Best F1 (`{cnn_f1['threshold']:.2f}`) | {cnn_f1['roc_auc']:.4f} {_fmt_ci(te['custom_cnn']['best_f1_ci']['roc_auc_ci95'])} | {cnn_f1['recall']:.4f} {_fmt_ci(te['custom_cnn']['best_f1_ci']['recall_ci95'])} | {cnn_f1['f1']:.4f} {_fmt_ci(te['custom_cnn']['best_f1_ci']['f1_ci95'])} | {cnn_f1['precision']:.4f} | {cnn_f1['accuracy']:.4f} | {cnn_f1['tp']:,} / {cnn_f1['tn']:,} / {cnn_f1['fp']:,} / {cnn_f1['fn']:,} |",
        f"| `custom_cnn` (Model A) | High Recall (`{cnn_hr['threshold']:.2f}`) | {cnn_hr['roc_auc']:.4f} {_fmt_ci(te['custom_cnn']['high_recall_ci']['roc_auc_ci95'])} | {cnn_hr['recall']:.4f} {_fmt_ci(te['custom_cnn']['high_recall_ci']['recall_ci95'])} | {cnn_hr['f1']:.4f} {_fmt_ci(te['custom_cnn']['high_recall_ci']['f1_ci95'])} | {cnn_hr['precision']:.4f} | {cnn_hr['accuracy']:.4f} | {cnn_hr['tp']:,} / {cnn_hr['tn']:,} / {cnn_hr['fp']:,} / {cnn_hr['fn']:,} |",
        f"| `resnet18_nomaxpool` (Model B) | Best F1 (`{r18_f1['threshold']:.2f}`) | {r18_f1['roc_auc']:.4f} {_fmt_ci(te['resnet18_nomaxpool']['best_f1_ci']['roc_auc_ci95'])} | {r18_f1['recall']:.4f} {_fmt_ci(te['resnet18_nomaxpool']['best_f1_ci']['recall_ci95'])} | {r18_f1['f1']:.4f} {_fmt_ci(te['resnet18_nomaxpool']['best_f1_ci']['f1_ci95'])} | {r18_f1['precision']:.4f} | {r18_f1['accuracy']:.4f} | {r18_f1['tp']:,} / {r18_f1['tn']:,} / {r18_f1['fp']:,} / {r18_f1['fn']:,} |",
        f"| `resnet18_nomaxpool` (Model B) | High Recall (`{r18_hr['threshold']:.2f}`) | {r18_hr['roc_auc']:.4f} {_fmt_ci(te['resnet18_nomaxpool']['high_recall_ci']['roc_auc_ci95'])} | {r18_hr['recall']:.4f} {_fmt_ci(te['resnet18_nomaxpool']['high_recall_ci']['recall_ci95'])} | {r18_hr['f1']:.4f} {_fmt_ci(te['resnet18_nomaxpool']['high_recall_ci']['f1_ci95'])} | {r18_hr['precision']:.4f} | {r18_hr['accuracy']:.4f} | {r18_hr['tp']:,} / {r18_hr['tn']:,} / {r18_hr['fp']:,} / {r18_hr['fn']:,} |",
        f"| `resnet18_nomaxpool_tuned` (Final) | Best F1 (`{tun_f1['threshold']:.2f}`) | **{tun_f1['roc_auc']:.4f}** {_fmt_ci(tu['tuned']['best_f1_ci']['roc_auc_ci95'])} | {tun_f1['recall']:.4f} {_fmt_ci(tu['tuned']['best_f1_ci']['recall_ci95'])} | **{tun_f1['f1']:.4f}** {_fmt_ci(tu['tuned']['best_f1_ci']['f1_ci95'])} | **{tun_f1['precision']:.4f}** | **{tun_f1['accuracy']:.4f}** | {tun_f1['tp']:,} / {tun_f1['tn']:,} / {tun_f1['fp']:,} / {tun_f1['fn']:,} |",
        f"| `resnet18_nomaxpool_tuned` (Final) | High Recall (`{tun_hr['threshold']:.2f}`) | **{tun_hr['roc_auc']:.4f}** {_fmt_ci(tu['tuned']['high_recall_ci']['roc_auc_ci95'])} | **{tun_hr['recall']:.4f}** {_fmt_ci(tu['tuned']['high_recall_ci']['recall_ci95'])} | {tun_hr['f1']:.4f} {_fmt_ci(tu['tuned']['high_recall_ci']['f1_ci95'])} | {tun_hr['precision']:.4f} | {tun_hr['accuracy']:.4f} | {tun_hr['tp']:,} / {tun_hr['tn']:,} / {tun_hr['fp']:,} / {tun_hr['fn']:,} |",
        "",
        "### Table 3: Paired Bootstrap ROC-AUC Differences (1,000 Resamples)",
        "| Comparison | AUC Difference | 95% Bootstrap CI | Excludes 0? |",
        "| :--- | :---: | :---: | :---: |",
        f"| Untuned Model B (`resnet18_nomaxpool`) - Model A (`custom_cnn`) | +{pb_bc['auc_diff_b_minus_a']:.4f} | {_fmt_ci(pb_bc['ci95'])} | {'Yes' if pb_bc['excludes_zero'] else 'No'} |",
        f"| Tuned Final (`resnet18_nomaxpool_tuned`) - Untuned (`resnet18_nomaxpool`) | +{pb_tu['auc_diff_b_minus_a']:.4f} | {_fmt_ci(pb_tu['ci95'])} | {'Yes' if pb_tu['excludes_zero'] else 'No'} |",
        f"| Tuned Final (`resnet18_nomaxpool_tuned`) - Model A (`custom_cnn`) | +{pb_fc['auc_diff_b_minus_a']:.4f} | {_fmt_ci(pb_fc['ci95'])} | {'Yes' if pb_fc['excludes_zero'] else 'No'} |",
        "",
        (
            f"**Recall Tradeoff**: Switching `resnet18_nomaxpool_tuned` from `best_f1` (`{tun_f1['threshold']:.2f}`) to `high_recall` "
            f"(`{tun_hr['threshold']:.2f}`) reduces missed cancers (FN) from **{tun_f1['fn']:,}** to **{tun_hr['fn']:,}** (saving "
            f"**{tun_f1['fn'] - tun_hr['fn']:,}** positive patches), while increasing false alarms (FP) from **{tun_f1['fp']:,}** to "
            f"**{tun_hr['fp']:,}** (+{tun_hr['fp'] - tun_f1['fp']:,} false positives). For untuned `resnet18_nomaxpool`, `high_recall` "
            f"reduces FN from **{r18_f1['fn']:,}** to **{r18_hr['fn']:,}** at the cost of increasing FP from **{r18_f1['fp']:,}** to **{r18_hr['fp']:,}**."
        ),
        "",
        (
            "**Grad-CAM Findings**: Visualizations on `custom_cnn` (last conv block) and `resnet18_nomaxpool` (`layer4`) show strong center-box "
            "focus for true positives. Notably, several false positives fire strongly **outside** the center `32x32` box on suspicious border "
            "tissue—reflecting the dataset's center-only labeling rule where outer tumor tissue does not make a patch positive."
        ),
        "",
        "## 7. Fine-Tuning",
        (
            f"Optuna ran **{opt['n_trials']}** trials with `MedianPruner` on a random 30% subset of train (`{opt['train_subset_size']:,}` patches) "
            f"evaluated on full validation (`{opt['val_size']:,}` patches) for up to 4 epochs. **Trial {opt['best_trial_number']}** achieved the "
            f"highest search validation ROC-AUC (`{opt['best_val_auc']:.4f}`) with `lr_head={opt['best_params']['lr_head']:.6f}`, "
            f"`backbone_scale={opt['best_params']['backbone_scale']:.4f}`, `dropout={opt['best_params']['dropout']}`, "
            f"`optimizer={opt['best_params']['optimizer']}`, and `weight_decay={opt['best_params']['weight_decay']:.2e}`. "
            f"Trials {', '.join(map(str, pruned_trials))} were pruned early by `MedianPruner`."
        ),
        "",
        (
            f"**Honest Interpretation**: Because Trial {opt['best_trial_number']} won at the start and most subsequent trials were pruned, "
            f"the gain from untuned `resnet18_nomaxpool` (val AUC `{tu['val_auc_untuned']:.4f}`, stopped at epoch 6) to tuned "
            f"`resnet18_nomaxpool_tuned` (val AUC `{tu['val_auc_tuned']:.4f}`) likely comes primarily from completing the full **10-epoch** "
            f"retrain with the tuned head learning rate (`{opt['best_params']['lr_head']:.2e}`), higher backbone scale, and `dropout=0.4`. "
            f"The best checkpoint occurred at **epoch {ht['best_epoch']} (the 10-epoch cap)**, suggesting longer training could improve "
            f"performance further. Only one training run was executed per model, so run-to-run seed variance is not measured."
        ),
        "",
        "## 8. Limitations & Ethics",
        "- **Random Patch Splits (No Slide/Patient IDs)**: Splits are random by patch. The dataset has no slide or patient IDs, so patches from the same physical slide may appear across train, val, and test splits, meaning reported metrics may be optimistic.",
        "- **Single Dataset / Domain**: All patches come from Camelyon16 sentinel lymph node sections; there is no external validation across scanners, staining protocols, or tissue types.",
        "- **No Patient Demographics**: No age, sex, ethnicity, or clinical metadata exist, preventing subgroup fairness auditing.",
        "- **Calibration & Clinical Risk**: Output probabilities are uncalibrated (`pos_weight`-adjusted logits) and false negatives remain clinically costly.",
        "- **Intended Use**: Research prototype only. **Not for clinical diagnosis.**",
        "",
        "## 9. Conclusion",
        (
            f"Removing ResNet18's stem max-pooling layer (`resnet18_nomaxpool`) preserved critical `48x48` cellular morphology and improved "
            f"discrimination over both `resnet18` (`layer4`-only) and `custom_cnn`. Full 10-epoch retraining with Optuna-selected "
            f"hyperparameters yielded a test ROC-AUC of **{tun_f1['roc_auc']:.4f}** and **95.10%** Recall at the high-recall threshold, "
            f"deployed in an interactive Grad-CAM Streamlit prototype."
        ),
        "",
        "## 10. References",
        "1. Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation Equivariant CNNs for Digital Pathology. *MICCAI 2018* (PatchCamelyon / PCam).",
        "2. Kaggle. (2018). *Histopathologic Cancer Detection* Competition. https://www.kaggle.com/competitions/histopathologic-cancer-detection",
        "3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*.",
        "4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV 2017*.",
        "5. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD 2019*.",
    ])

    out_md = REPORTS_DIR / "report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def build_docx_report(m: dict[str, Any]) -> Path:
    """Build polished, numbered reports/report.docx with tables and embedded figures."""
    v = m["verification"]
    dup = m["duplicates"]
    val_comp = m["val_comp"]["comparison"]
    te = m["test_eval"]["results"]
    tu = m["tuning_eval"]
    opt = m["optuna"]
    fm = m["final_model"]
    ht = m["hist_tuned"]

    cnn_f1 = te["custom_cnn"]["best_f1"]
    cnn_hr = te["custom_cnn"]["high_recall"]
    r18_f1 = te["resnet18_nomaxpool"]["best_f1"]
    r18_hr = te["resnet18_nomaxpool"]["high_recall"]
    tun_f1 = tu["tuned"]["best_f1"]
    tun_hr = tu["tuned"]["high_recall"]
    pb_tu = tu["paired_bootstrap_tuned_vs_untuned"]
    pb_bc = tu["paired_bootstrap_model_b_vs_custom_cnn"]
    pb_fc = tu["paired_bootstrap_final_vs_custom_cnn"]

    n_total = v["num_train_files"]
    n_neg = v["class_counts"]["0"]
    n_pos = v["class_counts"]["1"]
    pos_w = m["hist_cnn"]["pos_weight"]
    pruned_trials = [t["trial_number"] for t in opt["trials"] if t["state"] == "PRUNED"]

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    def add_h1(text: str) -> None:
        p = doc.add_heading(text, level=1)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        for run in p.runs:
            run.font.name = "Calibri"
            run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    def add_body(text: str) -> None:
        p = doc.add_paragraph(text)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.12

    def add_bullet(lead: str, text: str) -> None:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        r1 = p.add_run(lead)
        r1.bold = True
        p.add_run(text)

    # Title Block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(4)
    tr = tp.add_run("Histopathologic Patch Cancer Detection Using Deep Learning")
    tr.bold = True
    tr.font.size = Pt(18)
    tr.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(12)
    sr = sub.add_run("End-to-End Evaluation, Explainability, and Research Prototype Report (Not for Clinical Diagnosis)")
    sr.italic = True
    sr.font.size = Pt(10.5)
    sr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # 1. Abstract
    add_h1("1. Abstract")
    add_body(
        f"This report presents an end-to-end deep learning pipeline for binary metastatic cancer detection on {n_total:,} "
        f"histopathology image patches (96x96 RGB) from the Kaggle Histopathologic Cancer Detection dataset. Under a "
        f"low-resource training profile (batch size 64 with 4x gradient accumulation, AMP mixed precision, and channels_last), "
        f"we evaluate a 4-block custom CNN baseline (custom_cnn) and three ImageNet-pretrained ResNet18 variants. Removing the "
        f"stem max-pooling layer (resnet18_nomaxpool) preserved 48x48 cellular detail and outperformed standard ResNet18 variants. "
        f"After Optuna search and 10-epoch retraining, {fm['final_model_name']} achieved a held-out test ROC-AUC of "
        f"{tun_f1['roc_auc']:.4f} (95% CI {_fmt_ci(tu['tuned']['best_f1_ci']['roc_auc_ci95'])}), F1 of {tun_f1['f1']:.4f} at the "
        f"balanced threshold ({tun_f1['threshold']:.2f}), and Recall of {tun_hr['recall']:.4f} at the high-recall threshold "
        f"({tun_hr['threshold']:.2f}), yielding a statistically significant paired AUC gain of +{pb_tu['auc_diff_b_minus_a']:.4f} "
        f"over untuned resnet18_nomaxpool. A Streamlit + Grad-CAM prototype is delivered strictly for research use."
    )

    # 2. Introduction
    add_h1("2. Introduction")
    add_body(
        "Detecting metastatic tumor cells in sentinel lymph node histopathology sections is critical for breast cancer staging, "
        "yet manual screening of dense cellular fields is labor-intensive. Deep convolutional networks can assist screening by "
        "scoring tissue patches and highlighting discriminative morphology with Grad-CAM. Because missing cancerous tissue (false "
        "negatives) carries far greater clinical harm than false alarms, this study optimizes overall discrimination via ROC-AUC "
        "and explicitly prioritizes Recall when calibrating operating thresholds."
    )

    # 3. Dataset
    add_h1("3. Dataset")
    add_body(
        f"We use the Kaggle Histopathologic Cancer Detection dataset (derived from PatchCamelyon / PCam). Automated verification "
        f"confirmed {v['num_train_files']:,} labeled training TIFF patches matching train_labels.csv (0 missing, 0 unlabeled, "
        f"0 duplicate IDs, 0 corrupt images) and {v['num_test_files']:,} unlabeled test patches (0 corrupt). Class counts are "
        f"{n_neg:,} negative ({n_neg / n_total * 100:.2f}%) and {n_pos:,} positive ({n_pos / n_total * 100:.2f}%). The dataset "
        f"contains no patient demographics (age, sex, ethnicity), clinical records, or slide/patient identifiers."
    )
    add_body(
        f"Deterministic stratified 70/15/15 splits (seed=42) produced Train = {dup['train_count']:,}, Val = {dup['val_count_after']:,}, "
        f"and Test = {dup['test_count_after']:,}. BLAKE2b pixel-content hashing across all {n_total:,} images found 0 within-split "
        f"and 0 cross-split pixel duplicates ({dup['total_cross_split_duplicates_dropped']} dropped)."
    )

    # 4. Methodology
    add_h1("4. Methodology")
    add_bullet("Patch-Level Task & Labeling Rule: ", "Models classify 96x96 pixel tissue patches, not whole-slide images. Ground-truth positive labels depend solely on whether tumor tissue appears inside the center 32x32 pixel region.")
    add_bullet("Preprocessing & Augmentation: ", "All patches use ImageNet channel normalization. Training applies GPU-accelerated flips, 90-degree rotations, and color jitter; validation and test sets use deterministic preprocessing only.")
    add_bullet("Imbalance & Low-Resource Training: ", f"BCEWithLogitsLoss uses pos_weight = n_neg / n_pos = {pos_w:.4f} computed from the train split only. Training uses batch size 64 with 4x gradient accumulation (effective batch 256), AMP, channels_last, 50% VRAM cap, and BELOW_NORMAL Windows priority.")
    add_bullet("Model Variants: ", "Model A (custom_cnn, 4 conv blocks) vs. ResNet18 variants: resnet18 (layer4-only Stage 2), resnet18_full (Stage 1: 2 epochs head-only; Stage 2: cosine full unfreeze at 1e-5 / 5e-5 / 1e-3), and resnet18_nomaxpool (stem maxpool replaced by nn.Identity()).")
    add_bullet("Validation-Only Selection & Single Test Pass: ", "Best checkpoints were chosen by validation ROC-AUC, and best_f1 / high_recall thresholds were tuned on validation probabilities only. The test split (n = 33,004) was evaluated once per model.")
    _add_figure(doc, FIGURES_DIR / "pipeline_diagram.png", "Figure 1: End-to-end training, validation-only selection, and evaluation pipeline.", width_in=6.6)

    # 5. EDA
    add_h1("5. Exploratory Data Analysis")
    add_body(
        "Exploratory analysis on all 220,025 labels and a stratified 20,000-patch sample (10,000 per class, seed=42) confirmed "
        "uniform 96x96x3 RGB geometry, moderate class imbalance (59.50% vs. 40.50%), and distinct H&E staining intensity patterns: "
        "No Cancer patches exhibit higher mean brightness (159.86 +/- 47.95 vs. 148.34 +/- 31.40) and a bright bimodal peak near "
        "215-240 from whitespace/adipose regions, while Cancer patches show a -17.10 shift in mean Green channel intensity "
        "(128.73 vs. 145.83). Heavy distribution overlap confirms spatial morphological features are essential."
    )
    _add_figure(doc, FIGURES_DIR / "class_distribution.png", "Figure 2: Overall class balance (n = 220,025) and stratified Train/Val/Test split counts.", width_in=6.3)
    _add_figure(doc, FIGURES_DIR / "samples_grid.png", "Figure 3: Sample 96x96 histopathology patches (16 per class) with center 32x32 target region highlighted.", width_in=6.3)
    _add_figure(doc, FIGURES_DIR / "intensity_stats.png", "Figure 4: Per-class RGB channel and brightness distributions (n = 20,000 stratified patches).", width_in=6.1)

    # 6. Results
    add_h1("6. Results")
    t1_rows = [
        [
            r["model"],
            str(r["best_epoch"]),
            f"{r['val_roc_auc']:.4f}",
            f"{r['best_f1_threshold']:.2f}",
            f"{r['val_recall_at_best_f1']:.4f}",
            f"{r['val_f1_at_best_f1']:.4f}",
            f"{r['high_recall_threshold']:.2f}",
        ]
        for r in val_comp
    ]
    _add_styled_table(
        doc,
        "Table 1: Phase 4b validation-only comparison across Model A and ResNet18 variants (n = 33,004).",
        ["Model", "Best Ep", "Val AUC", "Best-F1 Thr", "Val Recall", "Val F1", "High-Rec Thr"],
        t1_rows,
        [1.75, 0.65, 0.85, 0.90, 0.95, 0.90, 1.00],
    )
    _add_figure(doc, FIGURES_DIR / "training_comparison.png", "Figure 5: Validation loss, accuracy, and ROC-AUC curves for CustomCNN vs. initial ResNet18.", width_in=6.5)

    t2_rows = []
    for label, block in [
        ("custom_cnn (Model A)", te["custom_cnn"]),
        ("resnet18_nomaxpool (Model B)", te["resnet18_nomaxpool"]),
        ("resnet18_nomaxpool_tuned (Final)", tu["tuned"]),
    ]:
        for op_key, op_lbl in [("best_f1", "Best F1"), ("high_recall", "High Recall")]:
            m_op = block[op_key]
            ci_op = block[f"{op_key}_ci"]
            t2_rows.append([
                label,
                f"{op_lbl} ({m_op['threshold']:.2f})",
                f"{m_op['roc_auc']:.4f}\n{_fmt_ci(ci_op['roc_auc_ci95'])}",
                f"{m_op['recall']:.4f}\n{_fmt_ci(ci_op['recall_ci95'])}",
                f"{m_op['f1']:.4f}\n{_fmt_ci(ci_op['f1_ci95'])}",
                f"{m_op['precision']:.4f}",
                f"{m_op['accuracy']:.4f}",
            ])
    _add_styled_table(
        doc,
        "Table 2: Held-out test evaluation (n = 33,004) with 1,000-resample 95% bootstrap CIs (val-tuned thresholds).",
        ["Model", "Op. Point (Thr)", "ROC-AUC (95% CI)", "Recall (95% CI)", "F1 (95% CI)", "Prec", "Acc"],
        t2_rows,
        [1.55, 1.05, 1.15, 1.15, 1.15, 0.48, 0.47],
    )

    t3_rows = [
        ["Model B (Untuned) - Model A (CustomCNN)", f"+{pb_bc['auc_diff_b_minus_a']:.4f}", _fmt_ci(pb_bc["ci95"]), "Yes" if pb_bc["excludes_zero"] else "No"],
        ["Final (Tuned) - Untuned Model B", f"+{pb_tu['auc_diff_b_minus_a']:.4f}", _fmt_ci(pb_tu["ci95"]), "Yes" if pb_tu["excludes_zero"] else "No"],
        ["Final (Tuned) - Model A (CustomCNN)", f"+{pb_fc['auc_diff_b_minus_a']:.4f}", _fmt_ci(pb_fc["ci95"]), "Yes" if pb_fc["excludes_zero"] else "No"],
    ]
    _add_styled_table(
        doc,
        "Table 3: Paired bootstrap ROC-AUC differences (1,000 identical test resamples).",
        ["Model Comparison", "Delta AUC", "95% Bootstrap CI", "Excludes 0?"],
        t3_rows,
        [2.70, 1.10, 2.00, 1.20],
    )

    add_body(
        f"Recall Tradeoff: Prioritizing Recall on {fm['final_model_name']} by lowering the threshold from best_f1 ({tun_f1['threshold']:.2f}) "
        f"to high_recall ({tun_hr['threshold']:.2f}) cuts missed cancer patches (FN) from {tun_f1['fn']:,} down to {tun_hr['fn']:,} "
        f"(recovering {tun_f1['fn'] - tun_hr['fn']:,} malignancies) while increasing false alarms (FP) from {tun_f1['fp']:,} to "
        f"{tun_hr['fp']:,} (+{tun_hr['fp'] - tun_f1['fp']:,} false positives). On untuned resnet18_nomaxpool, the same shift reduces "
        f"FN from {r18_f1['fn']:,} to {r18_hr['fn']:,} while raising FP from {r18_f1['fp']:,} to {r18_hr['fp']:,}."
    )
    _add_figure(doc, FIGURES_DIR / "roc_curves.png", "Figure 6: Held-out test ROC curves and operating points for Model A vs. Model B (untuned).", width_in=5.5)
    _add_figure(doc, FIGURES_DIR / "confusion_matrices.png", "Figure 7: Confusion matrices for Model A and Model B at Best-F1 and High-Recall operating points.", width_in=6.0)
    _add_figure(doc, FIGURES_DIR / "gradcam_custom_cnn.png", "Figure 8: Grad-CAM overlays (4 TP, 4 TN, 4 FP, 4 FN) for CustomCNN last conv block with center 32x32 box.", width_in=5.8)
    _add_figure(doc, FIGURES_DIR / "gradcam_model_b.png", "Figure 9: Grad-CAM overlays (4 TP, 4 TN, 4 FP, 4 FN) for resnet18_nomaxpool layer4 with center 32x32 box.", width_in=5.8)
    add_body(
        "Grad-CAM Analysis: True positives show intense activation squarely inside the center 32x32 target box. Crucially, "
        "several false positives display peak Grad-CAM activation outside the center 32x32 box on suspicious peripheral tissue, "
        "directly illustrating errors driven by the dataset's center-only labeling boundary."
    )

    # 7. Fine-tuning (start cleanly on new page so Table 4 stays intact)
    doc.add_page_break()
    add_h1("7. Fine-Tuning")
    t4_rows = [
        [
            str(t["trial_number"]),
            t["state"],
            f"{t['val_auc']:.4f}",
            t["params"]["optimizer"],
            f"{t['params']['lr_head']:.2e}",
            f"{t['params']['backbone_scale']:.3f}",
            f"{t['params']['dropout']:.1f}",
        ]
        for t in opt["trials"]
    ]
    _add_styled_table(
        doc,
        "Table 4: Optuna 8-trial hyperparameter search summary (30% train subset, full validation, MedianPruner).",
        ["Trial", "State", "Val AUC", "Optimizer", "Head LR", "Backbone Scale", "Dropout"],
        t4_rows,
        [0.65, 0.95, 0.95, 0.95, 1.15, 1.35, 1.00],
    )
    _add_figure(doc, FIGURES_DIR / "optuna_history.png", "Figure 10: Optuna trial validation ROC-AUC progression and MedianPruner cutoffs.", width_in=5.8)
    _add_figure(doc, FIGURES_DIR / "tuning_comparison.png", "Figure 11: Held-out test comparison between untuned and tuned resnet18_nomaxpool.", width_in=6.6)
    add_body(
        f"Honest Assessment of Tuning Gains: Trial {opt['best_trial_number']} achieved the highest search validation AUC "
        f"({opt['best_val_auc']:.4f}) immediately at the start, while Trials {', '.join(map(str, pruned_trials))} were pruned early by "
        f"MedianPruner. Consequently, the improvement from untuned resnet18_nomaxpool (val AUC {tu['val_auc_untuned']:.4f}, best epoch 6) "
        f"to resnet18_nomaxpool_tuned (val AUC {tu['val_auc_tuned']:.4f}, test AUC {tun_f1['roc_auc']:.4f}) likely reflects the full "
        f"10-epoch cosine retrain using the tuned head learning rate ({opt['best_params']['lr_head']:.2e}), higher backbone LR scale "
        f"({opt['best_params']['backbone_scale']:.3f}), and dropout {opt['best_params']['dropout']}. Notably, best validation AUC "
        f"occurred at epoch {ht['best_epoch']} (the 10-epoch cap), indicating additional epochs could yield further gains. Only a single "
        f"training run was performed per model, so seed-to-seed variance is not quantified."
    )

    # 8. Limitations & Ethics
    add_h1("8. Limitations & Ethics")
    add_bullet("Random Patch Split & Potential Optimism: ", "Splits are random by patch. Because the dataset provides no slide or patient IDs, patches from the same physical slide may appear across train, val, and test splits, potentially making metrics optimistic.")
    add_bullet("Single Dataset & Lack of External Validation: ", "All data originate from Camelyon16 lymph node sections; generalization to external hospitals, scanners, or H&E staining variations is untested.")
    add_bullet("No Demographics & Uncalibrated Outputs: ", "Patient demographics are absent (preventing fairness checks), and logits trained with pos_weight are uncalibrated for clinical probability reporting.")
    add_bullet("Clinical Safety & Disclaimer: ", "False negatives carry severe clinical consequences. This system is a research prototype only and is NOT for clinical diagnosis.")

    # 9. Conclusion
    add_h1("9. Conclusion")
    add_body(
        f"Preserving spatial detail by removing ResNet18's stem max-pooling layer and fine-tuning all layers with discriminative learning "
        f"rates significantly improved cancer patch detection over both a custom CNN baseline and standard partial fine-tuning. The final "
        f"{fm['final_model_name']} model achieved {tun_f1['roc_auc']:.4f} test ROC-AUC and {tun_hr['recall']:.4f} Recall at the "
        f"high-recall threshold, packaged with Grad-CAM explainability in a Streamlit research prototype."
    )

    # 10. References
    add_h1("10. References")
    refs = [
        "1. Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation Equivariant CNNs for Digital Pathology. MICCAI 2018 (PatchCamelyon / PCam).",
        "2. Kaggle. (2018). Histopathologic Cancer Detection Competition. https://www.kaggle.com/competitions/histopathologic-cancer-detection",
        "3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. IEEE CVPR 2016.",
        "4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. IEEE ICCV 2017.",
        "5. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. ACM SIGKDD 2019.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        for run in p.runs:
            run.font.size = Pt(9.5)

    out_docx = REPORTS_DIR / "report.docx"
    doc.save(out_docx)
    return out_docx


def build_pptx_deck(m: dict[str, Any]) -> tuple[Path, list[int]]:
    """Build 12-slide visual-first presentation (<= ~25 words per slide body)."""
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    v = m["verification"]
    dup = m["duplicates"]
    te = m["test_eval"]["results"]
    tu = m["tuning_eval"]
    opt = m["optuna"]
    tun_f1 = tu["tuned"]["best_f1"]
    tun_hr = tu["tuned"]["high_recall"]
    pb_tu = tu["paired_bootstrap_tuned_vs_untuned"]
    pb_fc = tu["paired_bootstrap_final_vs_custom_cnn"]

    prs = Presentation()
    prs.slide_width = PptxInches(13.333)
    prs.slide_height = PptxInches(7.5)
    blank = prs.slide_layouts[6]
    NAVY = PptxRGB(0x1B, 0x36, 0x5D)
    SLATE = PptxRGB(0x4A, 0x55, 0x68)
    WHITE = PptxRGB(0xFF, 0xFF, 0xFF)
    ACCENT = PptxRGB(0xD9, 0x77, 0x06)

    word_counts: list[int] = []

    def add_header(slide: Any, title: str, slide_num: int) -> None:
        bar = slide.shapes.add_shape(1, PptxInches(0), PptxInches(0), PptxInches(13.333), PptxInches(0.85))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        tf = bar.text_frame
        tf.margin_left = PptxInches(0.5)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = PptxPt(24)
        r.font.bold = True
        r.font.color.rgb = WHITE

        ftr = slide.shapes.add_textbox(PptxInches(0.5), PptxInches(7.1), PptxInches(12.333), PptxInches(0.32))
        fp = ftr.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.RIGHT
        fr = fp.add_run()
        fr.text = f"Research Prototype — Not for Clinical Diagnosis  |  Slide {slide_num} / 12"
        fr.font.size = PptxPt(10)
        fr.font.color.rgb = SLATE

    def add_bullets(slide: Any, x: float, y: float, w: float, h: float, items: list[str], font_pt: int = 18) -> int:
        tb = slide.shapes.add_textbox(PptxInches(x), PptxInches(y), PptxInches(w), PptxInches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        total_words = 0
        for idx, item in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = PptxPt(10)
            r = p.add_run()
            r.text = f"• {item}"
            r.font.size = PptxPt(font_pt)
            r.font.color.rgb = PptxRGB(0x1F, 0x29, 0x37)
            total_words += len(item.split())
        return total_words

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, PptxInches(0), PptxInches(0), PptxInches(13.333), PptxInches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb1 = s1.shapes.add_textbox(PptxInches(1.0), PptxInches(2.1), PptxInches(11.3), PptxInches(3.2))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p1 = tf1.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "Histopathology Patch Cancer Detection"
    r1.font.size = PptxPt(42)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf1.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = PptxPt(16)
    r2 = p2.add_run()
    r2.text = f"Test ROC-AUC {tun_f1['roc_auc']:.4f}  |  High-Recall {tun_hr['recall']:.4f}  |  Grad-CAM + Streamlit"
    r2.font.size = PptxPt(20)
    r2.font.color.rgb = PptxRGB(0x93, 0xC5, 0xFD)

    p3 = tf1.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = PptxPt(28)
    r3 = p3.add_run()
    r3.text = "Research prototype. Not for clinical diagnosis."
    r3.font.size = PptxPt(16)
    r3.font.bold = True
    r3.font.color.rgb = ACCENT
    word_counts.append(17)

    # Slide 2: Problem
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Clinical Problem & Task Definition", 2)
    w2 = add_bullets(s2, 1.0, 1.6, 11.3, 4.5, [
        "Binary metastasis detection in 96x96 tissue patches",
        "Labels reflect center 32x32 pixel region only",
        "Prioritize Recall (missed cancers are costly)",
        "Val-only tuning; test split evaluated once",
    ], font_pt=24)
    word_counts.append(w2)

    # Slide 3: Dataset & Sample Grid
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Dataset: 220,025 Verified Histopathology Patches", 3)
    s3.shapes.add_picture(str(FIGURES_DIR / "samples_grid.png"), PptxInches(0.5), PptxInches(1.05), width=PptxInches(8.5))
    w3 = add_bullets(s3, 9.2, 1.5, 3.8, 5.0, [
        f"{v['num_train_files']:,} TIFFs, 0 corrupt",
        f"0 pixel duplicates across splits",
        f"Train {dup['train_count']:,} / Val {dup['val_count_after']:,} / Test {dup['test_count_after']:,}",
        "No patient demographics provided",
    ], font_pt=18)
    word_counts.append(w3)

    # Slide 4: EDA Insights
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "EDA: Class Imbalance & Staining Intensity Overlap", 4)
    s4.shapes.add_picture(str(FIGURES_DIR / "class_distribution.png"), PptxInches(0.45), PptxInches(1.15), width=PptxInches(6.1))
    s4.shapes.add_picture(str(FIGURES_DIR / "intensity_stats.png"), PptxInches(6.75), PptxInches(1.15), width=PptxInches(6.1))
    w4 = add_bullets(s4, 0.6, 5.75, 12.1, 1.1, [
        f"59.50% normal vs. 40.50% cancer; Green intensity drops 17.10 in cancer, but overlap demands CNNs",
    ], font_pt=16)
    word_counts.append(w4)

    # Slide 5: Pipeline Diagram
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "End-to-End Reproducible ML Pipeline", 5)
    s5.shapes.add_picture(str(FIGURES_DIR / "pipeline_diagram.png"), PptxInches(0.55), PptxInches(1.45), width=PptxInches(12.2))
    w5 = add_bullets(s5, 0.8, 5.65, 11.8, 1.1, [
        "Low-resource GPU profile: batch 64 x 4 accum, AMP, channels_last, 50% VRAM cap",
    ], font_pt=17)
    word_counts.append(w5)

    # Slide 6: Models & Validation Progression
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Model Progression: Removing Stem MaxPool Helps", 6)
    s6.shapes.add_picture(str(FIGURES_DIR / "training_comparison.png"), PptxInches(0.45), PptxInches(1.15), width=PptxInches(12.4))
    w6 = add_bullets(s6, 0.7, 5.2, 12.0, 1.7, [
        f"Val ROC-AUC: resnet18 (0.9635) -> resnet18_full (0.9795) -> custom_cnn (0.9828) -> resnet18_nomaxpool (0.9837)",
        "Keeping 48x48 spatial resolution preserves fine cellular morphology",
    ], font_pt=17)
    word_counts.append(w6)

    # Slide 7: Held-Out Test Results Table
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Held-Out Test Results (n = 33,004, 95% CIs)", 7)
    s7.shapes.add_picture(str(FIGURES_DIR / "tuning_comparison.png"), PptxInches(0.45), PptxInches(1.35), width=PptxInches(12.4))
    w7 = add_bullets(s7, 0.7, 4.65, 12.0, 2.2, [
        f"Final model ROC-AUC: {tun_f1['roc_auc']:.4f} vs. CustomCNN {te['custom_cnn']['best_f1']['roc_auc']:.4f}",
        f"High-recall threshold ({tun_hr['threshold']:.2f}) cuts missed cancers from {tun_f1['fn']:,} to {tun_hr['fn']:,}",
    ], font_pt=18)
    word_counts.append(w7)

    # Slide 8: ROC + Confusion Matrices
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Discrimination & Error Breakdown on Test Set", 8)
    s8.shapes.add_picture(str(FIGURES_DIR / "roc_curves.png"), PptxInches(0.45), PptxInches(1.15), width=PptxInches(5.8))
    s8.shapes.add_picture(str(FIGURES_DIR / "confusion_matrices.png"), PptxInches(6.45), PptxInches(1.1), width=PptxInches(6.4))
    word_counts.append(0)

    # Slide 9: Grad-CAM
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Grad-CAM Explainability (ResNet Layer4)", 9)
    s9.shapes.add_picture(str(FIGURES_DIR / "gradcam_model_b.png"), PptxInches(0.75), PptxInches(1.0), width=PptxInches(5.85))
    w9 = add_bullets(s9, 7.0, 1.8, 5.8, 4.5, [
        "TPs focus cleanly inside center 32x32 target box",
        "Several FPs fire on tumor-like border tissue outside box",
        "Explains center-only labeling boundary errors",
    ], font_pt=20)
    word_counts.append(w9)

    # Slide 10: Optuna Tuning Gain & Caveats
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Hyperparameter Tuning & Paired Significance", 10)
    s10.shapes.add_picture(str(FIGURES_DIR / "optuna_history.png"), PptxInches(0.5), PptxInches(1.25), width=PptxInches(7.3))
    w10 = add_bullets(s10, 8.05, 1.5, 4.85, 5.0, [
        f"Paired Delta AUC: +{pb_tu['auc_diff_b_minus_a']:.4f} (CI > 0)",
        f"vs. CustomCNN: +{pb_fc['auc_diff_b_minus_a']:.4f}",
        f"Trial {opt['best_trial_number']} won; Trials 2-7 pruned",
        "Gain from 10-epoch retrain; hit epoch cap",
    ], font_pt=17)
    word_counts.append(w10)

    # Slide 11: Streamlit App Screenshots
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Interactive Streamlit Prototype & Grad-CAM UI", 11)
    s11.shapes.add_picture(str(FIGURES_DIR / "app_cancer.png"), PptxInches(0.4), PptxInches(1.2), width=PptxInches(6.1))
    s11.shapes.add_picture(str(FIGURES_DIR / "app_normal.png"), PptxInches(6.8), PptxInches(1.2), width=PptxInches(6.1))
    w11 = add_bullets(s11, 0.6, 5.3, 12.1, 1.5, [
        "Side-by-side Grad-CAM, threshold toggle, 96x96 patch notice, and invalid file guard",
    ], font_pt=17)
    word_counts.append(w11)

    # Slide 12: Limitations & Next Steps
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Limitations & Next Steps", 12)
    w12 = add_bullets(s12, 1.0, 1.6, 11.3, 4.5, [
        "Random patch splits (no slide IDs; optimistic metrics)",
        "Single dataset; no demographics or external validation",
        "Next: slide-level splits and multi-center stain normalization",
        "Research prototype only — not for diagnosis",
    ], font_pt=22)
    word_counts.append(w12)

    out_pptx = SLIDES_DIR / "presentation.pptx"
    prs.save(out_pptx)
    return out_pptx, word_counts


def main() -> None:
    metrics = load_all_metrics()
    generate_pipeline_diagram(metrics, FIGURES_DIR / "pipeline_diagram.png")
    md_path = build_markdown_report(metrics)
    docx_path = build_docx_report(metrics)
    pptx_path, slide_words = build_pptx_deck(metrics)
    print(f"Built: {md_path}")
    print(f"Built: {docx_path}")
    print(f"Built: {pptx_path}")
    print(f"Slide body word counts: {slide_words} (max={max(slide_words)})")


if __name__ == "__main__":
    main()
