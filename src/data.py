"""Data ingestion, verification, splitting, deduplication, and PyTorch DataLoader utilities."""

from __future__ import annotations

import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import v2

SEED: int = 42
LOW_RESOURCE: bool = True
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
CNN_IMAGE_SIZE: int = 96
RESNET18_IMAGE_SIZE: int = 96
RESNET50_IMAGE_SIZE: int = 128
RESNET_IMAGE_SIZE: int = RESNET18_IMAGE_SIZE if LOW_RESOURCE else RESNET50_IMAGE_SIZE
DEFAULT_RESNET_MODEL: str = "resnet18" if LOW_RESOURCE else "resnet50"

LIMITATION_NOTE: str = (
    "Splits are random by patch. The dataset has no slide/patient IDs, "
    "so same-slide patches may appear across splits."
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for preprocessing, low-resource defaults, and DataLoader options."""

    low_resource: bool = LOW_RESOURCE
    cnn_image_size: int = CNN_IMAGE_SIZE
    resnet18_image_size: int = RESNET18_IMAGE_SIZE
    resnet50_image_size: int = RESNET50_IMAGE_SIZE
    resnet_image_size: int = RESNET_IMAGE_SIZE
    default_resnet_model: str = DEFAULT_RESNET_MODEL
    batch_size: int = 64 if LOW_RESOURCE else 256
    grad_accum_steps: int = 4 if LOW_RESOURCE else 1
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    num_workers: int = 2 if LOW_RESOURCE else 4
    persistent_workers: bool = True
    prefetch_factor: int = 2 if LOW_RESOURCE else 4


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _check_single_image(path: Path) -> Optional[str]:
    """Return string path if image is unreadable or corrupt, else None."""
    try:
        with Image.open(path) as img:
            img.load()
            if img.size[0] <= 0 or img.size[1] <= 0:
                return str(path)
        return None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return str(path)


def compute_pixel_hash(image_path: str) -> str:
    """Compute a deterministic BLAKE2b hash over raw RGB pixel bytes."""
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def verify_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_json: Optional[Path] = PROCESSED_DATA_DIR / "dataset_verification.json",
    check_corrupt: bool = True,
    max_workers: int = 32,
) -> dict:
    """Verify file counts, label-to-image alignment, and image integrity."""
    labels_path = raw_dir / "train_labels.csv"
    train_dir = raw_dir / "train"
    test_dir = raw_dir / "test"

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels file: {labels_path}")
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing train directory: {train_dir}")

    labels_df = pd.read_csv(labels_path)
    if not {"id", "label"}.issubset(labels_df.columns):
        raise ValueError("train_labels.csv must contain 'id' and 'label' columns")

    duplicate_ids = int(labels_df["id"].duplicated().sum())
    invalid_labels = int((~labels_df["label"].isin([0, 1])).sum())

    train_files = sorted(train_dir.glob("*.tif"))
    test_files = sorted(test_dir.glob("*.tif")) if test_dir.is_dir() else []

    train_stems = {p.stem for p in train_files}
    label_ids = set(labels_df["id"].astype(str))

    missing_images = sorted(label_ids - train_stems)
    unlabeled_images = sorted(train_stems - label_ids)

    corrupt_train: list[str] = []
    corrupt_test: list[str] = []
    if check_corrupt:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(_check_single_image, train_files):
                if res is not None:
                    corrupt_train.append(res)
            for res in pool.map(_check_single_image, test_files):
                if res is not None:
                    corrupt_test.append(res)

    class_counts = labels_df["label"].value_counts().sort_index().to_dict()
    report = {
        "raw_dir": str(raw_dir),
        "num_label_rows": int(len(labels_df)),
        "num_train_files": int(len(train_files)),
        "num_test_files": int(len(test_files)),
        "duplicate_label_ids": duplicate_ids,
        "invalid_labels": invalid_labels,
        "missing_images_count": len(missing_images),
        "unlabeled_images_count": len(unlabeled_images),
        "corrupt_train_count": len(corrupt_train),
        "corrupt_test_count": len(corrupt_test),
        "corrupt_train_files": corrupt_train[:20],
        "corrupt_test_files": corrupt_test[:20],
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "labels_match_images": (len(missing_images) == 0 and len(unlabeled_images) == 0),
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def create_stratified_splits(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    seed: int = SEED,
    max_samples: Optional[int] = None,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic stratified 70/15/15 train/val/test CSV splits."""
    labels_path = raw_dir / "train_labels.csv"
    train_dir = raw_dir / "train"

    df = pd.read_csv(labels_path)
    df["id"] = df["id"].astype(str)
    df["label"] = df["label"].astype(int)
    df["image_path"] = df["id"].map(lambda img_id: str(train_dir / f"{img_id}.tif"))

    if max_samples is not None and max_samples < len(df):
        df, _ = train_test_split(
            df,
            train_size=max_samples,
            stratify=df["label"],
            random_state=seed,
        )

    temp_frac = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_frac,
        stratify=df["label"],
        random_state=seed,
    )
    relative_test_frac = test_size / temp_frac
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_frac,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_ids = set(train_df["id"])
    val_ids = set(val_df["id"])
    test_ids = set(test_df["id"])
    assert train_ids.isdisjoint(val_ids), "Leakage between train and val!"
    assert train_ids.isdisjoint(test_ids), "Leakage between train and test!"
    assert val_ids.isdisjoint(test_ids), "Leakage between val and test!"

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    return train_df, val_df, test_df


def deduplicate_splits(
    processed_dir: Path = PROCESSED_DATA_DIR,
    max_workers: Optional[int] = None,
) -> dict:
    """Hash pixel content across splits and drop val/test duplicates present in train."""
    train_df, val_df, test_df = load_splits(processed_dir)
    workers = max_workers or max(1, min(os.cpu_count() or 4, 8))

    def _hash_paths(paths: list[str]) -> list[str]:
        if len(paths) < 500 or workers == 1:
            return [compute_pixel_hash(p) for p in paths]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(compute_pixel_hash, paths, chunksize=512))

    train_hashes = _hash_paths(train_df["image_path"].tolist())
    val_hashes = _hash_paths(val_df["image_path"].tolist())
    test_hashes = _hash_paths(test_df["image_path"].tolist())

    train_hash_series = pd.Series(train_hashes, index=train_df.index)
    val_hash_series = pd.Series(val_hashes, index=val_df.index)
    test_hash_series = pd.Series(test_hashes, index=test_df.index)

    train_hash_set = set(train_hashes)
    val_in_train_mask = val_hash_series.isin(train_hash_set)
    test_in_train_mask = test_hash_series.isin(train_hash_set)

    val_clean = val_df.loc[~val_in_train_mask].reset_index(drop=True)
    test_clean = test_df.loc[~test_in_train_mask].reset_index(drop=True)

    # Also check overlap between cleaned val and test (report count)
    val_clean_hash_set = set(val_hash_series.loc[~val_in_train_mask])
    test_clean_hashes = test_hash_series.loc[~test_in_train_mask]
    val_test_overlap_count = int(test_clean_hashes.isin(val_clean_hash_set).sum())

    within_train_dups = int(train_hash_series.duplicated().sum())
    within_val_dups = int(val_hash_series.duplicated().sum())
    within_test_dups = int(test_hash_series.duplicated().sum())

    val_dropped = int(val_in_train_mask.sum())
    test_dropped = int(test_in_train_mask.sum())

    if val_dropped > 0:
        val_clean.to_csv(processed_dir / "val.csv", index=False)
    if test_dropped > 0:
        test_clean.to_csv(processed_dir / "test.csv", index=False)

    report = {
        "train_count": int(len(train_df)),
        "val_count_before": int(len(val_df)),
        "test_count_before": int(len(test_df)),
        "val_count_after": int(len(val_clean)),
        "test_count_after": int(len(test_clean)),
        "within_train_duplicate_pixels": within_train_dups,
        "within_val_duplicate_pixels": within_val_dups,
        "within_test_duplicate_pixels": within_test_dups,
        "val_duplicates_in_train_dropped": val_dropped,
        "test_duplicates_in_train_dropped": test_dropped,
        "remaining_val_test_duplicate_pixels": val_test_overlap_count,
        "total_cross_split_duplicates_dropped": val_dropped + test_dropped,
        "limitation_note": LIMITATION_NOTE,
    }
    (processed_dir / "duplicate_check.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def load_splits(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load saved train, val, and test split CSVs from disk."""
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    return train_df, val_df, test_df


def get_transforms(
    image_size: int = CNN_IMAGE_SIZE,
    is_train: bool = False,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Return preprocessing and optional train-only augmentation transforms."""
    ops: list[Callable] = []
    if image_size != CNN_IMAGE_SIZE:
        ops.append(
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            )
        )

    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.05,
                ),
            ]
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transforms.Compose(ops)


def get_gpu_transforms(
    image_size: int = CNN_IMAGE_SIZE,
    is_train: bool = False,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> v2.Compose:
    """Return GPU-compatible v2 batch transforms operating on uint8 (B, C, H, W) tensors."""
    ops: list[Callable] = []
    if image_size != CNN_IMAGE_SIZE:
        ops.append(
            v2.Resize(
                (image_size, image_size),
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )

    if is_train:
        ops.extend(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomVerticalFlip(p=0.5),
                v2.RandomRotation(degrees=90),
                v2.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.05,
                ),
            ]
        )

    ops.extend(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return v2.Compose(ops)


def _load_rgb_array(path: str) -> np.ndarray:
    """Load a single image path as a (96, 96, 3) uint8 numpy array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def pack_splits_memmap(
    processed_dir: Path = PROCESSED_DATA_DIR,
    max_workers: int = 16,
) -> dict[str, int]:
    """Pack train/val/test RGB patches into contiguous uint8 .npy arrays for fast I/O."""
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        csv_path = processed_dir / f"{split}.csv"
        npy_path = processed_dir / f"{split}_images.npy"
        df = pd.read_csv(csv_path)
        n = len(df)
        counts[split] = n
        if npy_path.exists():
            arr = np.load(npy_path, mmap_mode="r")
            if arr.shape == (n, CNN_IMAGE_SIZE, CNN_IMAGE_SIZE, 3) and arr.dtype == np.uint8:
                continue

        mmap = np.lib.format.open_memmap(
            npy_path,
            mode="w+",
            dtype=np.uint8,
            shape=(n, CNN_IMAGE_SIZE, CNN_IMAGE_SIZE, 3),
        )
        paths = df["image_path"].tolist()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, img_arr in enumerate(pool.map(_load_rgb_array, paths, chunksize=64)):
                mmap[idx] = img_arr
        mmap.flush()
        del mmap
    return counts


class HistopathologyDataset(Dataset):
    """PyTorch Dataset for histopathology RGB patches with binary labels."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Optional[Callable] = None,
        memmap_path: Optional[Path | str] = None,
        raw_uint8: bool = False,
    ) -> None:
        self.labels = dataframe["label"].to_numpy(dtype=np.int64)
        self.paths = dataframe["image_path"].astype(str).tolist()
        self.transform = transform
        self.memmap_path = str(memmap_path) if memmap_path is not None else None
        self.raw_uint8 = raw_uint8
        self._mmap: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memmap_path is not None:
            if self._mmap is None:
                self._mmap = np.load(self.memmap_path, mmap_mode="r")
            arr = np.array(self._mmap[idx], copy=True)
        else:
            with Image.open(self.paths[idx]) as img:
                arr = np.asarray(img.convert("RGB"), dtype=np.uint8)

        if self.raw_uint8:
            tensor_img = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        else:
            rgb_img = Image.fromarray(arr, mode="RGB")
            if self.transform is not None:
                tensor_img = self.transform(rgb_img)
            else:
                tensor_img = transforms.ToTensor()(rgb_img)

        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return tensor_img, label


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 64,
    image_size: int = CNN_IMAGE_SIZE,
    num_workers: int = 2,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
    augment_train: bool = True,
    seed: int = SEED,
    train_memmap: Optional[Path | str] = None,
    val_memmap: Optional[Path | str] = None,
    test_memmap: Optional[Path | str] = None,
    raw_uint8: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible train, validation, and test PyTorch DataLoaders."""
    train_tf = None if raw_uint8 else get_transforms(image_size=image_size, is_train=augment_train)
    eval_tf = None if raw_uint8 else get_transforms(image_size=image_size, is_train=False)

    train_ds = HistopathologyDataset(
        train_df, transform=train_tf, memmap_path=train_memmap, raw_uint8=raw_uint8
    )
    val_ds = HistopathologyDataset(
        val_df, transform=eval_tf, memmap_path=val_memmap, raw_uint8=raw_uint8
    )
    test_ds = HistopathologyDataset(
        test_df, transform=eval_tf, memmap_path=test_memmap, raw_uint8=raw_uint8
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    pin_memory = torch.cuda.is_available()
    worker_kwargs: dict = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = persistent_workers
        worker_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
        **worker_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **worker_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **worker_kwargs,
    )
    return train_loader, val_loader, test_loader
