"""Inference, input validation, preprocessing, and Grad-CAM helpers for the Streamlit app."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data import CNN_IMAGE_SIZE, PROJECT_ROOT, get_device, get_transforms
from src.evaluate import GradCAM, overlay_gradcam, select_gradcam_target_layer
from src.models import load_checkpoint

MAX_IMAGE_BYTES: int = 10 * 1024 * 1024  # 10 MB
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
FINAL_MODEL_JSON = CHECKPOINTS_DIR / "final_model.json"
THRESHOLDS_JSON = CHECKPOINTS_DIR / "thresholds.json"


class InvalidImageError(ValueError):
    """Raised cleanly when uploaded bytes or file path is invalid, corrupt, or oversized."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference result returned by CancerPredictor."""

    probability: float
    label: str
    label_int: int
    confidence_pct: float
    threshold: float
    operating_point: str
    model_name: str
    was_resized: bool
    original_size: tuple[int, int]
    patch_rgb: np.ndarray
    heatmap: np.ndarray
    gradcam_overlay: np.ndarray
    patch_with_box: np.ndarray
    overlay_with_box: np.ndarray


def draw_center_box(rgb_uint8: np.ndarray, color: tuple[int, int, int] = (0, 255, 136)) -> np.ndarray:
    """Draw a 1px bounding box around the center 32x32 target region of a 96x96 patch."""
    out = rgb_uint8.copy()
    cv2.rectangle(out, (31, 31), (64, 64), color, thickness=1)
    return out


def prepare_patch(
    source: bytes | bytearray | Path | str,
    target_size: int = CNN_IMAGE_SIZE,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[np.ndarray, bool, tuple[int, int]]:
    """Validate image input, convert to RGB, center-crop & resize if needed."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise InvalidImageError(f"File not found: {path.name}")
        size_bytes = path.stat().st_size
        if size_bytes > max_bytes:
            raise InvalidImageError(
                f"File exceeds the 10 MB size limit ({size_bytes / (1024 ** 2):.2f} MB)."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        if len(raw_bytes) == 0:
            raise InvalidImageError("Uploaded file is empty.")
        if len(raw_bytes) > max_bytes:
            raise InvalidImageError(
                f"File exceeds the 10 MB size limit ({len(raw_bytes) / (1024 ** 2):.2f} MB)."
            )
    else:
        raise InvalidImageError("Unsupported input type; expected file path or image bytes.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            orig_w, orig_h = img.size
            if orig_w <= 0 or orig_h <= 0:
                raise InvalidImageError("Image has invalid zero dimensions.")
            if img.mode == "RGBA":
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img_rgb = Image.alpha_composite(bg, img).convert("RGB")
            else:
                img_rgb = img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(
            "Invalid or corrupted image file. Please upload a valid PNG, JPG, or TIF image."
        ) from exc

    was_resized = (orig_w, orig_h) != (target_size, target_size)
    if was_resized:
        if orig_w != orig_h:
            side = min(orig_w, orig_h)
            left = (orig_w - side) // 2
            top = (orig_h - side) // 2
            img_rgb = img_rgb.crop((left, top, left + side, top + side))
        img_rgb = img_rgb.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)

    patch_arr = np.asarray(img_rgb, dtype=np.uint8)
    return patch_arr, was_resized, (orig_w, orig_h)


def classify_probability(probability: float, threshold: float) -> tuple[str, int, float]:
    """Convert positive-class probability and threshold into (label, int_label, confidence_pct)."""
    is_cancer = probability >= threshold
    label_int = 1 if is_cancer else 0
    label = "Cancer" if is_cancer else "No cancer"
    confidence_pct = (probability if is_cancer else (1.0 - probability)) * 100.0
    return label, label_int, float(confidence_pct)


class CancerPredictor:
    """Loaded checkpoint predictor with validation-tuned thresholds and Grad-CAM support."""

    def __init__(
        self,
        final_model_path: Path = FINAL_MODEL_JSON,
        thresholds_path: Path = THRESHOLDS_JSON,
        device: torch.device | str | None = None,
    ) -> None:
        if not final_model_path.exists():
            raise FileNotFoundError(f"Missing final model config: {final_model_path}")

        meta = json.loads(final_model_path.read_text(encoding="utf-8"))
        self.model_name: str = str(meta["final_model_name"])
        self.image_size: int = int(meta["image_size"])
        self.checkpoint_path = Path(meta["checkpoint_path"])
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = PROJECT_ROOT / self.checkpoint_path

        if thresholds_path.exists():
            thr_all = json.loads(thresholds_path.read_text(encoding="utf-8"))
            self.thresholds: dict[str, Any] = thr_all.get(self.model_name, meta["thresholds"])
        else:
            self.thresholds = meta["thresholds"]

        self.device = torch.device(device) if device is not None else get_device()
        self.model, _ = load_checkpoint(
            self.checkpoint_path, device=self.device, pretrained=False
        )
        self.model.eval()
        self.target_layer = select_gradcam_target_layer(self.model)
        self.eval_transform = get_transforms(image_size=self.image_size, is_train=False)

    def get_threshold(self, operating_point: str = "high_recall") -> float:
        """Return validation-tuned threshold for 'high_recall' or 'best_f1'."""
        key = operating_point.lower()
        if key not in ("high_recall", "best_f1"):
            raise ValueError(f"Unknown operating_point: {operating_point!r}")
        return float(self.thresholds[key]["threshold"])

    def predict(
        self,
        source: bytes | bytearray | Path | str,
        operating_point: str = "high_recall",
        threshold_override: float | None = None,
    ) -> PredictionResult:
        """Run patch preprocessing, inference, threshold classification, and Grad-CAM."""
        patch_rgb, was_resized, orig_size = prepare_patch(source, target_size=self.image_size)
        tensor = self.eval_transform(Image.fromarray(patch_rgb)).unsqueeze(0).to(self.device)

        with GradCAM(self.model, self.target_layer) as cam_engine:
            heatmap, prob = cam_engine.generate(tensor)

        threshold = (
            float(threshold_override)
            if threshold_override is not None
            else self.get_threshold(operating_point)
        )
        label, label_int, confidence_pct = classify_probability(prob, threshold)

        gradcam_overlay = overlay_gradcam(patch_rgb, heatmap, alpha=0.45)
        patch_with_box = draw_center_box(patch_rgb)
        overlay_with_box = draw_center_box(gradcam_overlay)

        return PredictionResult(
            probability=float(prob),
            label=label,
            label_int=label_int,
            confidence_pct=confidence_pct,
            threshold=threshold,
            operating_point=operating_point,
            model_name=self.model_name,
            was_resized=was_resized,
            original_size=orig_size,
            patch_rgb=patch_rgb,
            heatmap=heatmap,
            gradcam_overlay=gradcam_overlay,
            patch_with_box=patch_with_box,
            overlay_with_box=overlay_with_box,
        )
