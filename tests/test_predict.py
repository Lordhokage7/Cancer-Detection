"""Phase 7 tests for inference, input validation, resizing, Grad-CAM, and threshold switching."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import PROJECT_ROOT
from src.predict import (
    MAX_IMAGE_BYTES,
    CancerPredictor,
    InvalidImageError,
    classify_probability,
    prepare_patch,
)


def test_predict_samples_return_valid_prob_and_heatmap() -> None:
    """Verify real cancer and normal demo samples predict cleanly with 96x96 Grad-CAM."""
    predictor = CancerPredictor(device="cpu")
    cancer_sample = PROJECT_ROOT / "app" / "samples" / "cancer_1.tif"
    normal_sample = PROJECT_ROOT / "app" / "samples" / "normal_1.tif"
    assert cancer_sample.exists() and normal_sample.exists()

    res_c = predictor.predict(cancer_sample, operating_point="high_recall")
    assert 0.0 <= res_c.probability <= 1.0
    assert res_c.label == "Cancer"
    assert res_c.heatmap.shape == (96, 96)
    assert res_c.patch_with_box.shape == (96, 96, 3)
    assert res_c.overlay_with_box.shape == (96, 96, 3)

    res_n = predictor.predict(normal_sample, operating_point="high_recall")
    assert 0.0 <= res_n.probability <= 1.0
    assert res_n.label == "No cancer"
    assert res_n.heatmap.shape == (96, 96)


def test_invalid_inputs_raise_handled_error() -> None:
    """Verify non-image bytes, empty bytes, corrupt files, and >10 MB raise InvalidImageError."""
    with pytest.raises(InvalidImageError):
        prepare_patch(b"not an image at all, renamed .txt to .png")

    with pytest.raises(InvalidImageError):
        prepare_patch(b"")

    with pytest.raises(InvalidImageError):
        prepare_patch(b"\x89PNG\r\n\x1a\ncorrupt_truncated_payload")

    oversized = b"\x00" * (MAX_IMAGE_BYTES + 1)
    with pytest.raises(InvalidImageError):
        prepare_patch(oversized)


def test_non96_and_color_modes_resized_and_converted() -> None:
    """Verify RGBA, grayscale, and CMYK non-96x96 images are cropped/resized to 96x96 RGB."""
    predictor = CancerPredictor(device="cpu")

    for mode, size in [("RGBA", (200, 140)), ("L", (150, 150)), ("CMYK", (120, 160))]:
        arr = np.full((size[1], size[0], 4 if mode in ("RGBA", "CMYK") else 1), 128, dtype=np.uint8)
        pil_img = Image.fromarray(arr.squeeze() if mode == "L" else arr, mode=mode)
        buf = io.BytesIO()
        pil_img.save(buf, format="TIFF" if mode == "CMYK" else "PNG")

        res = predictor.predict(buf.getvalue(), operating_point="high_recall")
        assert res.was_resized is True
        assert res.original_size == size
        assert res.patch_rgb.shape == (96, 96, 3)
        assert res.heatmap.shape == (96, 96)


def test_threshold_selection_changes_borderline_label() -> None:
    """Verify operating point thresholds flip the label for a borderline probability."""
    predictor = CancerPredictor(device="cpu")
    thr_hr = predictor.get_threshold("high_recall")
    thr_f1 = predictor.get_threshold("best_f1")
    assert thr_hr < thr_f1

    borderline = 0.5 * (thr_hr + thr_f1)
    lbl_hr, _, _ = classify_probability(borderline, thr_hr)
    lbl_f1, _, _ = classify_probability(borderline, thr_f1)
    assert lbl_hr == "Cancer"
    assert lbl_f1 == "No cancer"

    sample = PROJECT_ROOT / "app" / "samples" / "cancer_1.tif"
    assert predictor.predict(sample, threshold_override=0.0).label == "Cancer"
    assert predictor.predict(sample, threshold_override=1.01).label == "No cancer"
