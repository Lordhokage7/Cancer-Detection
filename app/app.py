"""Streamlit web application for histopathology patch cancer detection."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import CancerPredictor, InvalidImageError


@st.cache_resource
def load_predictor() -> CancerPredictor:
    """Load and cache the final trained model and thresholds."""
    return CancerPredictor()


def main() -> None:
    st.set_page_config(
        page_title="Histopathology Cancer Detection",
        page_icon="🔬",
        layout="wide",
    )

    st.title("Histopathology Patch Cancer Detection")
    st.warning("Research prototype. Not for clinical diagnosis.")

    predictor = load_predictor()

    with st.sidebar:
        st.header("Settings")
        op_choice = st.radio(
            "Operating Point",
            options=["High recall (default)", "Balanced (best F1)"],
            index=0,
        )
        op_key = "high_recall" if op_choice.startswith("High recall") else "best_f1"
        threshold = predictor.get_threshold(op_key)
        st.metric("Decision Threshold", f"{threshold:.2f}")
        st.caption(
            f"**Model:** `{predictor.model_name}`  \n"
            f"**Input Patch:** `{predictor.image_size}x{predictor.image_size}` px  \n"
            f"**Device:** `{predictor.device}`"
        )
        st.info(
            "This model classifies 96x96 tissue patches where the label depends on the "
            "center 32x32 pixel region (highlighted by the green dashed box)."
        )

    uploaded_file = st.file_uploader(
        "Upload a histopathology tissue patch (PNG, JPG, or TIF, max 10 MB)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
    )

    if "demo_sample" not in st.session_state:
        st.session_state["demo_sample"] = None

    demo_cols = st.columns([1, 1, 3])
    with demo_cols[0]:
        if st.button("Demo: Cancer Sample (cancer_1.tif)"):
            st.session_state["demo_sample"] = "cancer_1.tif"
    with demo_cols[1]:
        if st.button("Demo: Normal Sample (normal_1.tif)"):
            st.session_state["demo_sample"] = "normal_1.tif"
    st.caption("Hand-picked clear examples from the held-out test set. Not representative of typical performance.")

    if uploaded_file is not None:
        st.session_state["demo_sample"] = None
        raw_bytes = uploaded_file.getvalue()
    elif st.session_state["demo_sample"] is not None:
        sample_path = PROJECT_ROOT / "app" / "samples" / st.session_state["demo_sample"]
        raw_bytes = sample_path.read_bytes()
        st.caption(f"Showing built-in demo sample: `{sample_path.name}`")
    else:
        st.caption("Upload an image above or click a built-in demo sample from `app/samples/` to run inference and Grad-CAM.")
        return

    try:
        result = predictor.predict(raw_bytes, operating_point=op_key)
    except InvalidImageError as exc:
        st.error(f"Could not process uploaded file: {exc}")
        return
    except Exception:
        st.error("Unexpected error reading the uploaded file. Please upload a valid PNG, JPG, or TIF image.")
        return

    if result.was_resized:
        st.info(
            "This model analyzes 96x96 pixel tissue patches. Larger images are cropped and resized. "
            f"(Original size: {result.original_size[0]}x{result.original_size[1]} px)"
        )

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("Prediction", result.label)
    with col_m2:
        st.metric("Confidence", f"{result.confidence_pct:.2f}%")
    with col_m3:
        st.metric("Cancer Probability", f"{result.probability * 100.0:.2f}%")

    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.image(
            result.patch_with_box,
            caption="Input 96x96 Patch (green box = center 32x32 target region)",
            width=360,
        )
    with col_img2:
        st.image(
            result.overlay_with_box,
            caption="Grad-CAM Overlay (ResNet layer4 attention + center 32x32 box)",
            width=360,
        )


if __name__ == "__main__":
    main()
