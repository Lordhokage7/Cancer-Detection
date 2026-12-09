"""Phase 1 & 2 tests for data verification, preprocessing, deduplication, and DataLoaders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.data import (
    CNN_IMAGE_SIZE,
    DEFAULT_RESNET_MODEL,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LIMITATION_NOTE,
    LOW_RESOURCE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESNET18_IMAGE_SIZE,
    RESNET50_IMAGE_SIZE,
    RESNET_IMAGE_SIZE,
    SEED,
    PreprocessConfig,
    compute_pixel_hash,
    create_dataloaders,
    create_stratified_splits,
    deduplicate_splits,
    get_transforms,
    load_splits,
    set_seed,
)


def test_raw_dataset_present_and_verified() -> None:
    """Verify raw Kaggle dataset and verification report exist with zero errors."""
    labels_csv = RAW_DATA_DIR / "train_labels.csv"
    train_dir = RAW_DATA_DIR / "train"
    verification_json = PROCESSED_DATA_DIR / "dataset_verification.json"

    assert labels_csv.exists(), f"Missing {labels_csv}"
    assert train_dir.is_dir(), f"Missing {train_dir}"
    assert verification_json.exists(), f"Missing {verification_json}"

    report = json.loads(verification_json.read_text(encoding="utf-8"))
    assert report["num_label_rows"] > 0
    assert report["num_train_files"] == report["num_label_rows"]
    assert report["duplicate_label_ids"] == 0
    assert report["invalid_labels"] == 0
    assert report["missing_images_count"] == 0
    assert report["unlabeled_images_count"] == 0
    assert report["corrupt_train_count"] == 0
    assert report["corrupt_test_count"] == 0
    assert report["labels_match_images"] is True


def test_splits_exist_and_have_no_leakage() -> None:
    """Verify train/val/test CSVs have ~70/15/15 proportions and zero ID leakage."""
    train_df, val_df, test_df = load_splits(PROCESSED_DATA_DIR)

    total = len(train_df) + len(val_df) + len(test_df)
    assert total > 0
    assert abs(len(train_df) / total - 0.70) < 0.015
    assert abs(len(val_df) / total - 0.15) < 0.015
    assert abs(len(test_df) / total - 0.15) < 0.015

    train_ids = set(train_df["id"])
    val_ids = set(val_df["id"])
    test_ids = set(test_df["id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    train_pos = train_df["label"].mean()
    val_pos = val_df["label"].mean()
    test_pos = test_df["label"].mean()
    assert abs(train_pos - val_pos) < 0.005
    assert abs(train_pos - test_pos) < 0.005


def test_preprocess_config_and_transforms() -> None:
    """Verify configured image sizes, low-resource defaults, ImageNet norm, and train augmentations."""
    cfg = PreprocessConfig()
    assert LOW_RESOURCE is True
    assert cfg.low_resource is True
    assert cfg.default_resnet_model == DEFAULT_RESNET_MODEL == "resnet18"
    assert cfg.cnn_image_size == 96
    assert cfg.resnet18_image_size == RESNET18_IMAGE_SIZE == 96
    assert cfg.resnet50_image_size == RESNET50_IMAGE_SIZE == 128
    assert cfg.resnet_image_size == RESNET_IMAGE_SIZE == 96
    assert cfg.batch_size == 64
    assert cfg.grad_accum_steps == 4
    assert cfg.num_workers == 2
    assert cfg.persistent_workers is True
    assert cfg.prefetch_factor == 2

    train_df, _, _ = load_splits(PROCESSED_DATA_DIR)
    sample_path = train_df.iloc[0]["image_path"]
    with Image.open(sample_path) as img:
        rgb = img.convert("RGB")

    eval_96 = get_transforms(image_size=cfg.cnn_image_size, is_train=False)
    eval_128 = get_transforms(image_size=cfg.resnet50_image_size, is_train=False)
    train_128 = get_transforms(image_size=cfg.resnet50_image_size, is_train=True)

    t96_a = eval_96(rgb)
    t96_b = eval_96(rgb)
    assert t96_a.shape == (3, 96, 96)
    assert torch.allclose(t96_a, t96_b)

    t128 = eval_128(rgb)
    assert t128.shape == (3, 128, 128)

    # Verify ImageNet normalization matches explicit Resize + ToTensor + Normalize
    expected = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)(
        transforms.ToTensor()(rgb)
    )
    assert torch.allclose(t96_a, expected, atol=1e-6)

    # Train transforms should include stochastic augmentations
    set_seed(SEED)
    aug_a = train_128(rgb)
    aug_b = train_128(rgb)
    assert aug_a.shape == (3, 128, 128)
    assert not torch.allclose(aug_a, aug_b)


def test_dataloader_shapes_labels_and_workers() -> None:
    """Verify DataLoader shapes, {0,1} labels, and persistent worker loading."""
    set_seed(SEED)
    train_df, val_df, test_df = load_splits(PROCESSED_DATA_DIR)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_df.iloc[:16],
        val_df.iloc[:8],
        test_df.iloc[:8],
        batch_size=4,
        image_size=RESNET50_IMAGE_SIZE,
        num_workers=2,
        persistent_workers=True,
        prefetch_factor=2,
        augment_train=True,
        seed=SEED,
    )

    for loader in (train_loader, val_loader, test_loader):
        images, labels = next(iter(loader))
        assert images.shape == (4, 3, 128, 128)
        assert images.dtype == torch.float32
        assert torch.isfinite(images).all()
        assert labels.shape == (4,)
        assert set(labels.tolist()).issubset({0, 1})


def test_duplicate_check_report_and_deduplication_logic(tmp_path: Path) -> None:
    """Verify duplicate_check.json exists and deduplicate_splits drops train duplicates."""
    dup_json = PROCESSED_DATA_DIR / "duplicate_check.json"
    assert dup_json.exists(), f"Missing {dup_json}"
    report = json.loads(dup_json.read_text(encoding="utf-8"))
    assert report["limitation_note"] == LIMITATION_NOTE
    assert report["val_count_after"] <= report["val_count_before"]
    assert report["test_count_after"] <= report["test_count_before"]

    # Functional test: copy one real image into val & test and verify deduplication drops them
    train_df, val_df, test_df = load_splits(PROCESSED_DATA_DIR)
    dup_src = Path(train_df.iloc[0]["image_path"])
    dup_copy = tmp_path / "dup_copy.tif"
    shutil.copy2(dup_src, dup_copy)
    assert compute_pixel_hash(str(dup_src)) == compute_pixel_hash(str(dup_copy))

    sub_dir = tmp_path / "splits"
    sub_dir.mkdir()
    tr = train_df.iloc[:4].copy()
    va = pd.concat(
        [
            val_df.iloc[:3],
            pd.DataFrame(
                [{"id": "dup_val", "label": int(train_df.iloc[0]["label"]), "image_path": str(dup_copy)}]
            ),
        ],
        ignore_index=True,
    )
    te = pd.concat(
        [
            test_df.iloc[:3],
            pd.DataFrame(
                [{"id": "dup_test", "label": int(train_df.iloc[0]["label"]), "image_path": str(dup_copy)}]
            ),
        ],
        ignore_index=True,
    )
    tr.to_csv(sub_dir / "train.csv", index=False)
    va.to_csv(sub_dir / "val.csv", index=False)
    te.to_csv(sub_dir / "test.csv", index=False)

    res = deduplicate_splits(processed_dir=sub_dir, max_workers=1)
    assert res["val_duplicates_in_train_dropped"] == 1
    assert res["test_duplicates_in_train_dropped"] == 1
    va_after = pd.read_csv(sub_dir / "val.csv")
    te_after = pd.read_csv(sub_dir / "test.csv")
    assert "dup_val" not in set(va_after["id"])
    assert "dup_test" not in set(te_after["id"])


def test_split_reproducibility(tmp_path: Path) -> None:
    """Verify fixed seed yields identical splits across runs."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    tr1, va1, te1 = create_stratified_splits(
        raw_dir=RAW_DATA_DIR, output_dir=out1, seed=SEED, max_samples=500
    )
    tr2, va2, te2 = create_stratified_splits(
        raw_dir=RAW_DATA_DIR, output_dir=out2, seed=SEED, max_samples=500
    )

    pd.testing.assert_frame_equal(tr1, tr2)
    pd.testing.assert_frame_equal(va1, va2)
    pd.testing.assert_frame_equal(te1, te2)


def test_eda_figures_and_notebook_exist() -> None:
    """Verify executed EDA notebook and required figures exist and are non-empty."""
    project_root = PROCESSED_DATA_DIR.parent.parent
    nb_path = project_root / "notebooks" / "01_eda.ipynb"
    figures_dir = project_root / "reports" / "figures"

    assert nb_path.exists() and nb_path.stat().st_size > 0
    for fig_name in ("class_distribution.png", "samples_grid.png", "intensity_stats.png"):
        fig_path = figures_dir / fig_name
        assert fig_path.exists(), f"Missing EDA figure: {fig_path}"
        assert fig_path.stat().st_size > 10_000, f"EDA figure looks empty: {fig_path}"

