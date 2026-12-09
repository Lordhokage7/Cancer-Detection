"""Phase 5 held-out test evaluation, bootstrap CIs, comparison plots, and Grad-CAM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    SEED,
    get_device,
    get_gpu_transforms,
    get_transforms,
    set_seed,
)
from src.models import CustomCNN, ResNetClassifier, load_checkpoint
from src.train import InMemoryBatchLoader

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def select_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return the Grad-CAM target layer: CustomCNN last conv block or ResNet layer4."""
    if isinstance(model, CustomCNN):
        return model.features[-1]
    if isinstance(model, ResNetClassifier):
        return model.backbone.layer4
    raise TypeError(f"Unsupported model type for Grad-CAM: {type(model).__name__}")


class GradCAM:
    """Gradient-weighted Class Activation Mapping for binary CNN/ResNet classifiers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._tensor_grad_hook)

    def _tensor_grad_hook(self, grad: torch.Tensor) -> None:
        self.gradients = grad

    def generate(self, input_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        """Compute normalized (H, W) Grad-CAM heatmap in [0, 1] and positive probability."""
        self.model.eval()
        self.activations = None
        self.gradients = None

        x = input_tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            prob = float(torch.sigmoid(logits).squeeze().item())
            logits.squeeze().backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, prob

    def close(self) -> None:
        self._fwd_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def overlay_gradcam(rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB uint8 image."""
    if cam.shape[:2] != rgb_uint8.shape[:2]:
        cam = cv2.resize(cam, (rgb_uint8.shape[1], rgb_uint8.shape[0]), interpolation=cv2.INTER_LINEAR)
    heatmap_bgr = cv2.applyColorMap(np.uint8(np.clip(cam, 0.0, 1.0) * 255), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion counts at a fixed threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_resamples: int = 1000,
    seed: int = SEED,
) -> dict[str, list[float]]:
    """Compute 95% percentile bootstrap CIs for ROC-AUC, Recall, and F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = (y_prob >= threshold).astype(int)

    aucs = np.empty(n_resamples, dtype=np.float64)
    recalls = np.empty(n_resamples, dtype=np.float64)
    f1s = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        while yt.min() == yt.max():
            idx = rng.integers(0, n, size=n)
            yt = y_true[idx]
        yp_prob = y_prob[idx]
        yp_bin = y_pred[idx]

        aucs[i] = roc_auc_score(yt, yp_prob)
        tp = float(np.sum((yt == 1) & (yp_bin == 1)))
        fn = float(np.sum((yt == 1) & (yp_bin == 0)))
        fp = float(np.sum((yt == 0) & (yp_bin == 1)))
        recalls[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = 2.0 * tp + fp + fn
        f1s[i] = (2.0 * tp / denom) if denom > 0 else 0.0

    return {
        "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "recall_ci95": [float(np.percentile(recalls, 2.5)), float(np.percentile(recalls, 97.5))],
        "f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI for AUC(model_b) - AUC(model_a) on identical resamples."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        while yt.min() == yt.max():
            idx = rng.integers(0, n, size=n)
            yt = y_true[idx]
        diffs[i] = roc_auc_score(yt, probs_b[idx]) - roc_auc_score(yt, probs_a[idx])

    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    point_diff = float(roc_auc_score(y_true, probs_b) - roc_auc_score(y_true, probs_a))
    excludes_zero = bool(ci_lo > 0.0 or ci_hi < 0.0)
    return {
        "auc_a": float(roc_auc_score(y_true, probs_a)),
        "auc_b": float(roc_auc_score(y_true, probs_b)),
        "auc_diff_b_minus_a": point_diff,
        "ci95": [ci_lo, ci_hi],
        "excludes_zero": excludes_zero,
    }


@torch.no_grad()
def predict_on_test(
    ckpt_path: Path,
    test_df: pd.DataFrame,
    test_imgs: np.ndarray | None,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[nn.Module, int, np.ndarray]:
    """Run single-pass inference on test.csv using a saved checkpoint."""
    model, ckpt = load_checkpoint(ckpt_path, device=device, pretrained=False)
    image_size = int(ckpt["image_size"])
    model = model.to(device, memory_format=torch.channels_last)
    model.eval()
    use_amp = device.type == "cuda"

    if test_imgs is not None:
        loader = InMemoryBatchLoader(
            test_imgs,
            test_df["label"].to_numpy(dtype=np.int64),
            batch_size=batch_size,
            shuffle=False,
            seed=SEED,
        )
        gpu_eval_tf = get_gpu_transforms(image_size=image_size, is_train=False)
        probs_list: list[np.ndarray] = []
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            if images.ndim == 4 and images.shape[-1] == 3:
                images = images.permute(0, 3, 1, 2)
            images = gpu_eval_tf(images).contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            probs_list.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
        return model, image_size, np.concatenate(probs_list)

    from src.data import HistopathologyDataset
    from torch.utils.data import DataLoader

    ds = HistopathologyDataset(test_df, transform=get_transforms(image_size=image_size, is_train=False))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs_list = []
    for images, _ in dl:
        images = images.to(device, memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        probs_list.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
    return model, image_size, np.concatenate(probs_list)


def plot_confusion_matrices(
    results: dict[str, dict[str, Any]],
    y_true: np.ndarray,
    probs_map: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot 2x2 confusion matrices for Model A and Model B at best_f1 and high_recall thresholds."""
    model_names = list(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))

    for row_idx, op_key in enumerate(["best_f1", "high_recall"]):
        op_title = "Best-F1 Threshold (Val-Tuned)" if op_key == "best_f1" else "High-Recall Threshold (Val-Tuned)"
        for col_idx, name in enumerate(model_names):
            ax = axes[row_idx, col_idx]
            m = results[name][op_key]
            cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
            annot = np.array(
                [[f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)" for c in range(2)] for r in range(2)]
            )
            sns.heatmap(
                cm,
                annot=annot,
                fmt="",
                cmap="Blues",
                cbar=False,
                xticklabels=["Pred: No Cancer", "Pred: Cancer"],
                yticklabels=["True: No Cancer", "True: Cancer"],
                ax=ax,
                annot_kws={"size": 10, "weight": "bold"},
            )
            ax.set_title(
                f"{name} | {op_title} (thr={m['threshold']:.2f})\n"
                f"Recall={m['recall']:.4f}, Prec={m['precision']:.4f}, F1={m['f1']:.4f}",
                fontsize=10.5,
                fontweight="bold",
            )

    fig.suptitle("Held-Out Test Set Confusion Matrices (n = 33,004)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    results: dict[str, dict[str, Any]],
    y_true: np.ndarray,
    probs_map: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot ROC curves for both Model A and Model B on one figure with 95% CIs."""
    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    colors = ["#4C72B0", "#DD8452"]

    for color, (name, y_prob) in zip(colors, probs_map.items()):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = results[name]["best_f1"]["roc_auc"]
        ci = results[name]["best_f1_ci"]["roc_auc_ci95"]
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.3,
            label=f"{name} (AUC = {auc_val:.4f}, 95% CI [{ci[0]:.4f}, {ci[1]:.4f}])",
        )
        # Mark best_f1 and high_recall operating points
        for op_key, marker, lbl in [("best_f1", "o", "best_f1"), ("high_recall", "^", "high_recall")]:
            thr = results[name][op_key]["threshold"]
            y_pred = (y_prob >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            op_fpr = fp / (fp + tn)
            op_tpr = tp / (tp + fn)
            ax.scatter(
                [op_fpr],
                [op_tpr],
                color=color,
                marker=marker,
                s=75,
                edgecolor="black",
                zorder=5,
                label=f"  {name} {lbl} (thr={thr:.2f}, TPR={op_tpr:.3f}, FPR={op_fpr:.3f})",
            )

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Classifier (AUC = 0.5000)")
    ax.set_title("Held-Out Test Set ROC Curves — Model A vs. Model B", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_table(results: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Render Model A vs. Model B test comparison table (best_f1 & high_recall) as PNG."""
    rows = []
    for name, res in results.items():
        for op_key, op_label in [("best_f1", "Best F1"), ("high_recall", "High Recall")]:
            m = res[op_key]
            ci = res[f"{op_key}_ci"]
            rows.append(
                [
                    name,
                    op_label,
                    f"{m['threshold']:.2f}",
                    f"{m['roc_auc']:.4f} [{ci['roc_auc_ci95'][0]:.4f}, {ci['roc_auc_ci95'][1]:.4f}]",
                    f"{m['recall']:.4f} [{ci['recall_ci95'][0]:.4f}, {ci['recall_ci95'][1]:.4f}]",
                    f"{m['f1']:.4f} [{ci['f1_ci95'][0]:.4f}, {ci['f1_ci95'][1]:.4f}]",
                    f"{m['precision']:.4f}",
                    f"{m['accuracy']:.4f}",
                ]
            )

    cols = [
        "Model",
        "Operating Point",
        "Thr (Val)",
        "ROC-AUC (95% CI)",
        "Recall (95% CI)",
        "F1 (95% CI)",
        "Precision",
        "Accuracy",
    ]
    fig, ax = plt.subplots(figsize=(15.0, 3.4))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.85)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F4F6F9")
        else:
            cell.set_facecolor("#FFFFFF")

    ax.set_title(
        "Held-Out Test Evaluation (n = 33,004) — Recall Prioritized (Missed Cancer Is Costly)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_gradcam_grid(
    model: nn.Module,
    model_name: str,
    image_size: int,
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    device: torch.device,
    out_path: Path,
    seed: int = SEED,
) -> dict[str, int]:
    """Generate 4x4 Grad-CAM grid (4 TP, 4 TN, 4 FP, 4 FN) with center 32x32 box."""
    y_true = test_df["label"].to_numpy(dtype=int)
    y_pred = (y_prob >= threshold).astype(int)

    groups = {
        "TP": np.where((y_true == 1) & (y_pred == 1))[0],
        "TN": np.where((y_true == 0) & (y_pred == 0))[0],
        "FP": np.where((y_true == 0) & (y_pred == 1))[0],
        "FN": np.where((y_true == 1) & (y_pred == 0))[0],
    }

    rng = np.random.default_rng(seed)
    eval_tf = get_transforms(image_size=image_size, is_train=False)
    target_layer = select_gradcam_target_layer(model)
    model = model.to(device)

    fig, axes = plt.subplots(4, 4, figsize=(13.0, 13.5))
    counts: dict[str, int] = {}

    with GradCAM(model, target_layer) as cam_engine:
        for row_idx, (cat, indices) in enumerate(groups.items()):
            counts[cat] = int(len(indices))
            chosen = (
                rng.choice(indices, size=min(4, len(indices)), replace=False)
                if len(indices) > 0
                else np.array([], dtype=int)
            )
            for col_idx in range(4):
                ax = axes[row_idx, col_idx]
                if col_idx >= len(chosen):
                    ax.axis("off")
                    continue
                sample_idx = int(chosen[col_idx])
                row_data = test_df.iloc[sample_idx]
                with Image.open(row_data["image_path"]) as img:
                    rgb_native = np.asarray(img.convert("RGB"), dtype=np.uint8)
                x = eval_tf(Image.fromarray(rgb_native)).unsqueeze(0).to(device)
                cam_map, prob = cam_engine.generate(x)
                overlay = overlay_gradcam(rgb_native, cam_map, alpha=0.45)

                ax.imshow(overlay)
                rect = patches.Rectangle(
                    (31.5, 31.5),
                    32,
                    32,
                    linewidth=1.5,
                    edgecolor="#00FF88",
                    facecolor="none",
                    linestyle="--",
                )
                ax.add_patch(rect)
                ax.set_title(
                    f"{cat} | true={int(row_data['label'])} | p={prob:.3f}",
                    fontsize=9.5,
                    fontweight="bold",
                )
                ax.set_xticks([])
                ax.set_yticks([])

    fig.suptitle(
        f"Grad-CAM Overlays — {model_name} (thr={threshold:.2f}, dashed box = center 32x32 target)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return counts


def evaluate_models(model_b_name: str | None = None) -> dict[str, Any]:
    """Evaluate Model A (CustomCNN) and Model B on held-out test.csv ONCE."""
    set_seed(SEED)
    device = get_device()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if model_b_name is None:
        model_b_meta = CHECKPOINTS_DIR / "model_b.json"
        if model_b_meta.exists():
            model_b_name = json.loads(model_b_meta.read_text(encoding="utf-8"))["model_b"]
        else:
            model_b_name = "resnet18"

    thresholds_all = json.loads((CHECKPOINTS_DIR / "thresholds.json").read_text(encoding="utf-8"))
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    y_true = test_df["label"].to_numpy(dtype=int)

    # Confirm zero leakage between train/val and test before touching test
    train_ids = set(pd.read_csv(PROCESSED_DATA_DIR / "train.csv")["id"])
    val_ids = set(pd.read_csv(PROCESSED_DATA_DIR / "val.csv")["id"])
    test_ids = set(test_df["id"])
    assert train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)

    test_npy = PROCESSED_DATA_DIR / "test_images.npy"
    test_imgs = np.load(test_npy) if test_npy.exists() else None

    models_to_eval = ["custom_cnn", model_b_name]
    results: dict[str, dict[str, Any]] = {}
    probs_map: dict[str, np.ndarray] = {}
    loaded_models: dict[str, tuple[nn.Module, int]] = {}

    for name in models_to_eval:
        ckpt_path = CHECKPOINTS_DIR / f"{name}_best.pt"
        model, img_size, y_prob = predict_on_test(ckpt_path, test_df, test_imgs, device)
        probs_map[name] = y_prob
        loaded_models[name] = (model, img_size)

        val_thr = thresholds_all[name]
        thr_best_f1 = float(val_thr["best_f1"]["threshold"])
        thr_high_rec = float(val_thr["high_recall"]["threshold"])

        m_best_f1 = compute_metrics_at_threshold(y_true, y_prob, thr_best_f1)
        m_high_rec = compute_metrics_at_threshold(y_true, y_prob, thr_high_rec)
        m_default = compute_metrics_at_threshold(y_true, y_prob, 0.50)

        ci_best_f1 = bootstrap_confidence_intervals(y_true, y_prob, thr_best_f1, n_resamples=1000, seed=SEED)
        ci_high_rec = bootstrap_confidence_intervals(y_true, y_prob, thr_high_rec, n_resamples=1000, seed=SEED)

        if m_best_f1["accuracy"] > 0.99 or m_high_rec["accuracy"] > 0.99:
            print(f"WARNING: {name} test accuracy > 99% — verify data leakage!")

        results[name] = {
            "image_size": img_size,
            "default_0_50": m_default,
            "best_f1": m_best_f1,
            "best_f1_ci": ci_best_f1,
            "high_recall": m_high_rec,
            "high_recall_ci": ci_high_rec,
        }

    plot_confusion_matrices(results, y_true, probs_map, FIGURES_DIR / "confusion_matrices.png")
    plot_roc_curves(results, y_true, probs_map, FIGURES_DIR / "roc_curves.png")
    plot_comparison_table(results, FIGURES_DIR / "model_comparison_table.png")

    gradcam_counts: dict[str, dict[str, int]] = {}
    for name in models_to_eval:
        model, img_size = loaded_models[name]
        thr = results[name]["best_f1"]["threshold"]
        out_name = "gradcam_custom_cnn.png" if name == "custom_cnn" else "gradcam_model_b.png"
        gradcam_counts[name] = generate_gradcam_grid(
            model=model,
            model_name=name,
            image_size=img_size,
            test_df=test_df,
            y_prob=probs_map[name],
            threshold=thr,
            device=device,
            out_path=FIGURES_DIR / out_name,
            seed=SEED,
        )

    recall_tradeoff_note = (
        "Recall is prioritized because false negatives (missed cancer patches) carry severe clinical risk "
        "compared to false positives (which trigger secondary review). Lowering the decision threshold to "
        "the validation-tuned high_recall operating point raises sensitivity >= ~95% at the cost of lower "
        "precision and more false alarms."
    )
    payload = {
        "test_samples": int(len(test_df)),
        "model_a": "custom_cnn",
        "model_b": model_b_name,
        "results": results,
        "gradcam_category_counts": gradcam_counts,
        "recall_tradeoff_note": recall_tradeoff_note,
    }
    (REPORTS_DIR / "test_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained models on held-out test set.")
    parser.add_argument("--model-b", type=str, default=None)
    args = parser.parse_args()
    evaluate_models(model_b_name=args.model_b)
