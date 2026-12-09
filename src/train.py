"""Training pipeline for CustomCNN and ResNet18/ResNet50 with low-resource support."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from src.data import (
    CNN_IMAGE_SIZE,
    DEFAULT_RESNET_MODEL,
    LOW_RESOURCE,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESNET18_IMAGE_SIZE,
    RESNET50_IMAGE_SIZE,
    SEED,
    PreprocessConfig,
    create_dataloaders,
    get_device,
    get_gpu_transforms,
    set_seed,
)
from src.models import ResNetClassifier, build_model, load_checkpoint, save_checkpoint

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"


def set_below_normal_priority() -> str:
    """Set Windows process priority to BELOW_NORMAL so the system stays responsive."""
    if sys.platform == "win32":
        try:
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            return "BELOW_NORMAL_PRIORITY_CLASS"
        except (psutil.Error, OSError, AttributeError):
            return "default"
    return "default"


def setup_logger(model_name: str, log_path: Path) -> logging.Logger:
    """Configure logger writing to both console and logs/train_<model>.log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"train.{model_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def compute_pos_weight(train_df: pd.DataFrame) -> float:
    """Compute BCEWithLogitsLoss pos_weight = n_neg / n_pos from TRAIN split only."""
    n_pos = int((train_df["label"] == 1).sum())
    n_neg = int((train_df["label"] == 0).sum())
    if n_pos == 0:
        raise ValueError("Train split contains zero positive samples.")
    return float(n_neg / n_pos)


def check_train_val_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, int]:
    """Verify zero ID overlap between train and val splits."""
    id_overlap = len(set(train_df["id"]).intersection(set(val_df["id"])))
    path_overlap = len(set(train_df["image_path"]).intersection(set(val_df["image_path"])))
    return {"id_overlap": id_overlap, "path_overlap": path_overlap}


class InMemoryBatchLoader:
    """Fast deterministic batch loader backed by contiguous in-RAM uint8 images."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool,
        seed: int = SEED,
        max_batches: int | None = None,
    ) -> None:
        self.images = torch.from_numpy(images)  # zero-copy (N, H, W, 3) uint8 view
        self.labels = torch.from_numpy(np.array(labels, dtype=np.int64, copy=True))
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_batches = max_batches
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        total_batches = (len(self.labels) + self.batch_size - 1) // self.batch_size
        if self.max_batches is not None:
            return min(total_batches, self.max_batches)
        return total_batches

    def __iter__(self):
        n = len(self.labels)
        perm = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        if self.max_batches is not None:
            perm = perm[: self.max_batches * self.batch_size]
        limit = len(perm)
        for start in range(0, limit, self.batch_size):
            idx = perm[start : start + self.batch_size]
            xb = self.images[idx].contiguous()
            yb = self.labels[idx]
            yield xb, yb


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    gpu_transform: Any | None = None,
    grad_accum_steps: int = 1,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Train model for one epoch using AMP, channels_last, and gradient accumulation."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    num_batches = len(loader)
    if max_batches is not None:
        num_batches = min(num_batches, max_batches)

    optimizer.zero_grad(set_to_none=True)
    for step, (images, labels) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        if images.ndim == 4 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)
        if gpu_transform is not None:
            images = gpu_transform(images)
        images = images.contiguous(memory_format=torch.channels_last)
        targets = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
            scaled_loss = loss / grad_accum_steps

        scaler.scale(scaled_loss).backward()

        is_step = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == num_batches)
        if is_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = (torch.sigmoid(logits.detach()) >= 0.5).long().squeeze(1)
        correct += int((preds.cpu() == labels).sum().item())
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    gpu_transform: Any | None = None,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Evaluate model on validation DataLoader and return loss, acc, ROC-AUC, probs, labels."""
    model.eval()
    running_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        if images.ndim == 4 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)
        if gpu_transform is not None:
            images = gpu_transform(images)
        images = images.contiguous(memory_format=torch.channels_last)
        targets = labels.float().unsqueeze(1).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        running_loss += loss.item() * labels.size(0)
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    y_pred = (y_prob >= 0.5).astype(int)

    val_loss = running_loss / len(y_true)
    val_acc = float(accuracy_score(y_true, y_pred))
    val_auc = float(roc_auc_score(y_true, y_prob))
    return val_loss, val_acc, val_auc, y_prob, y_true


def tune_val_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.95,
) -> dict[str, Any]:
    """Tune best-F1 and high-recall decision thresholds on validation probabilities only."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    records = []
    for thr in grid:
        y_pred = (y_prob >= thr).astype(int)
        records.append(
            {
                "threshold": float(thr),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )

    best_f1_rec = max(records, key=lambda r: (r["f1"], r["recall"]))
    high_recall_candidates = [r for r in records if r["recall"] >= target_recall]
    if high_recall_candidates:
        high_recall_rec = max(high_recall_candidates, key=lambda r: (r["threshold"], r["f1"]))
    else:
        high_recall_rec = max(records, key=lambda r: (r["recall"], r["f1"]))

    default_rec = min(records, key=lambda r: abs(r["threshold"] - 0.50))
    return {
        "val_roc_auc": float(roc_auc_score(y_true, y_prob)),
        "default_0_50": default_rec,
        "best_f1": best_f1_rec,
        "high_recall": high_recall_rec,
    }


def save_thresholds_entry(model_name: str, entry: dict[str, Any], path: Path) -> None:
    """Merge model threshold entry into checkpoints/thresholds.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    data[model_name] = entry
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _get_peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024**2))
    return 0.0


def run_training(
    model_name: str = DEFAULT_RESNET_MODEL,
    batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    max_epochs: int | None = None,
    stage1_epochs: int = 3,
    lr: float = 1e-3,
    lr_layer4: float = 1e-4,
    dropout: float = 0.3,
    weight_decay: float = 1e-4,
    patience: int = 3,
    num_workers: int | None = None,
    batches_per_epoch: int | None = None,
    low_resource: bool = LOW_RESOURCE,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train CustomCNN, ResNet18, or ResNet50 on train/val splits and save checkpoint & history."""
    priority_label = set_below_normal_priority()
    set_seed(seed)
    device = get_device()
    use_amp = device.type == "cuda"

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        try:
            torch.cuda.set_per_process_memory_fraction(0.5, device=device.index or 0)
        except RuntimeError:
            pass

    cfg = PreprocessConfig(
        low_resource=low_resource,
        batch_size=64 if low_resource else 256,
        grad_accum_steps=4 if low_resource else 1,
        num_workers=2 if low_resource else 4,
        persistent_workers=True,
        prefetch_factor=2 if low_resource else 4,
    )
    eff_batch_size = batch_size if batch_size is not None else cfg.batch_size
    eff_accum = grad_accum_steps if grad_accum_steps is not None else cfg.grad_accum_steps
    eff_workers = num_workers if num_workers is not None else cfg.num_workers

    if model_name == "custom_cnn":
        image_size = CNN_IMAGE_SIZE
        total_max_epochs = min(max_epochs or 15, 15)
    elif model_name in ("resnet18", "resnet18_full", "resnet18_nomaxpool"):
        image_size = RESNET18_IMAGE_SIZE
        total_max_epochs = min(max_epochs or 10, 10)
    elif model_name == "resnet50":
        image_size = RESNET50_IMAGE_SIZE
        total_max_epochs = min(max_epochs or 10, 10)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    log_path = LOGS_DIR / f"train_{model_name}.log"
    logger = setup_logger(model_name, log_path)
    logger.info(
        f"Starting training | model={model_name} | low_resource={low_resource} | "
        f"image_size={image_size} | device={device} | amp={use_amp} | "
        f"batch_size={eff_batch_size} x accum={eff_accum} (effective={eff_batch_size * eff_accum}) | "
        f"num_workers={eff_workers} prefetch={cfg.prefetch_factor} persistent={cfg.persistent_workers} | "
        f"batches_per_epoch={batches_per_epoch} | priority={priority_label} | seed={seed}"
    )

    # Load train and val splits ONLY (never touch test.csv in Phase 4)
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    leakage = check_train_val_leakage(train_df, val_df)
    assert leakage["id_overlap"] == 0 and leakage["path_overlap"] == 0, f"Leakage detected: {leakage}"

    pos_weight_val = compute_pos_weight(train_df)
    logger.info(
        f"Train samples={len(train_df):,}, Val samples={len(val_df):,} | "
        f"pos_weight (n_neg/n_pos)={pos_weight_val:.4f}"
    )

    train_npy = PROCESSED_DATA_DIR / "train_images.npy"
    val_npy = PROCESSED_DATA_DIR / "val_images.npy"
    if train_npy.exists() and val_npy.exists():
        logger.info("Using contiguous in-RAM uint8 arrays + GPU v2 transforms.")
        train_imgs = np.load(train_npy)
        val_imgs = np.load(val_npy)
        train_loader: Any = InMemoryBatchLoader(
            train_imgs,
            train_df["label"].to_numpy(dtype=np.int64),
            batch_size=eff_batch_size,
            shuffle=True,
            seed=seed,
            max_batches=batches_per_epoch,
        )
        val_loader: Any = InMemoryBatchLoader(
            val_imgs,
            val_df["label"].to_numpy(dtype=np.int64),
            batch_size=eff_batch_size,
            shuffle=False,
            seed=seed,
        )
    else:
        train_loader, val_loader, _ = create_dataloaders(
            train_df=train_df,
            val_df=val_df,
            test_df=val_df.iloc[:1],
            batch_size=eff_batch_size,
            image_size=image_size,
            num_workers=eff_workers,
            persistent_workers=cfg.persistent_workers,
            prefetch_factor=cfg.prefetch_factor,
            augment_train=True,
            seed=seed,
            raw_uint8=True,
        )
    gpu_train_tf = get_gpu_transforms(image_size=image_size, is_train=True)
    gpu_eval_tf = get_gpu_transforms(image_size=image_size, is_train=False)

    model = build_model(model_name=model_name, pretrained=True, dropout=dropout)
    model = model.to(device, memory_format=torch.channels_last)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = CHECKPOINTS_DIR / f"{model_name}_best.pt"
    history: list[dict[str, Any]] = []
    best_val_auc = -1.0
    best_epoch = -1
    no_improve_epochs = 0

    def _run_epoch_and_log(epoch: int, stage: str, optimizer: torch.optim.Optimizer, lr_extra: float | None = None) -> tuple[float, float, float]:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            gpu_train_tf,
            grad_accum_steps=eff_accum,
            max_batches=batches_per_epoch,
        )
        va_loss, va_acc, va_auc, _, _ = evaluate_validation(
            model, val_loader, criterion, device, use_amp, gpu_eval_tf
        )
        elapsed = time.perf_counter() - t0
        peak_vram = _get_peak_vram_mb(device)
        cur_lr = optimizer.param_groups[-1]["lr"]
        row: dict[str, Any] = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(va_loss, 6),
            "val_acc": round(va_acc, 6),
            "val_auc": round(va_auc, 6),
            "lr": cur_lr,
            "peak_vram_mb": round(peak_vram, 1),
            "epoch_time_sec": round(elapsed, 2),
        }
        if lr_extra is not None:
            row["lr_layer4"] = lr_extra
        history.append(row)
        logger.info(
            f"[{stage}] Epoch {epoch:02d}/{total_max_epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_auc={va_auc:.4f} | "
            f"lr={cur_lr:.2e} | peak_vram={peak_vram:.1f}MB | {elapsed:.1f}s"
        )
        return va_loss, va_acc, va_auc

    if model_name == "custom_cnn":
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

        for epoch in range(1, total_max_epochs + 1):
            _, _, val_auc = _run_epoch_and_log(epoch, "full", optimizer)
            scheduler.step(val_auc)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                no_improve_epochs = 0
                save_checkpoint(
                    model,
                    ckpt_path,
                    model_name=model_name,
                    image_size=image_size,
                    extra={"epoch": epoch, "val_auc": val_auc, "dropout": dropout},
                )
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= patience:
                    logger.info(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                    break

    else:
        assert isinstance(model, ResNetClassifier)
        is_full_ft = model_name in ("resnet18_full", "resnet18_nomaxpool")
        s1_epochs = min(2 if is_full_ft and stage1_epochs == 3 else stage1_epochs, total_max_epochs)
        s2_epochs = total_max_epochs - s1_epochs

        model.freeze_backbone()
        optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
        logger.info(f"Stage 1 (head-only, lr={lr:.1e}) for {s1_epochs} epochs.")

        for epoch in range(1, s1_epochs + 1):
            _, _, val_auc = _run_epoch_and_log(epoch, "stage1_head", optimizer)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                save_checkpoint(
                    model,
                    ckpt_path,
                    model_name=model_name,
                    image_size=image_size,
                    extra={"epoch": epoch, "val_auc": val_auc, "dropout": dropout},
                )

        if s2_epochs > 0:
            if is_full_ft:
                model.unfreeze_all()
                optimizer = AdamW(
                    model.get_full_param_groups(lr_early=1e-5, lr_late=5e-5, lr_head=lr),
                    weight_decay=weight_decay,
                )
                s2_stage_name = "stage2_full_ft"
                logger.info(
                    f"Stage 2 (full unfreeze: early=1e-5, layer3-4=5e-5, head={lr:.1e}, CosineAnnealingLR) "
                    f"for up to {s2_epochs} epochs."
                )
            else:
                model.unfreeze_layer4_and_head()
                optimizer = AdamW(
                    model.get_stage2_param_groups(lr_layer4=lr_layer4, lr_head=lr),
                    weight_decay=weight_decay,
                )
                s2_stage_name = "stage2_layer4_head"
                logger.info(
                    f"Stage 2 (layer4 lr={lr_layer4:.1e}, head lr={lr:.1e}, CosineAnnealingLR) "
                    f"for up to {s2_epochs} epochs."
                )

            scheduler = CosineAnnealingLR(optimizer, T_max=s2_epochs, eta_min=1e-6)
            no_improve_epochs = 0

            for offset in range(1, s2_epochs + 1):
                epoch = s1_epochs + offset
                lr_l4 = optimizer.param_groups[-2]["lr"]
                _, _, val_auc = _run_epoch_and_log(epoch, s2_stage_name, optimizer, lr_extra=lr_l4)
                scheduler.step()

                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_epoch = epoch
                    no_improve_epochs = 0
                    save_checkpoint(
                        model,
                        ckpt_path,
                        model_name=model_name,
                        image_size=image_size,
                        extra={"epoch": epoch, "val_auc": val_auc, "dropout": dropout},
                    )
                else:
                    no_improve_epochs += 1
                    if no_improve_epochs >= patience:
                        logger.info(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
                        break

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = REPORTS_DIR / f"history_{model_name}.json"
    history_payload = {
        "model_name": model_name,
        "low_resource": low_resource,
        "image_size": image_size,
        "batch_size": eff_batch_size,
        "grad_accum_steps": eff_accum,
        "effective_batch_size": eff_batch_size * eff_accum,
        "pos_weight": pos_weight_val,
        "best_epoch": best_epoch,
        "best_val_auc": best_val_auc,
        "epochs": history,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    best_model, _ = load_checkpoint(ckpt_path, device=device, pretrained=False, dropout=dropout)
    best_model = best_model.to(device, memory_format=torch.channels_last)
    _, _, _, y_prob_val, y_true_val = evaluate_validation(
        best_model, val_loader, criterion, device, use_amp, gpu_eval_tf
    )
    thr_entry = tune_val_thresholds(y_true_val, y_prob_val, target_recall=0.95)
    thr_entry["best_epoch"] = best_epoch
    save_thresholds_entry(model_name, thr_entry, CHECKPOINTS_DIR / "thresholds.json")

    if best_val_auc > 0.99:
        logger.warning(
            f"ALERT: best_val_auc={best_val_auc:.4f} > 0.99. Re-checking train/val leakage: {leakage}"
        )

    logger.info(
        f"Training complete | best_epoch={best_epoch} | best_val_auc={best_val_auc:.4f} | "
        f"best_f1_thr={thr_entry['best_f1']['threshold']:.2f} (F1={thr_entry['best_f1']['f1']:.4f}, "
        f"Recall={thr_entry['best_f1']['recall']:.4f}) | "
        f"high_recall_thr={thr_entry['high_recall']['threshold']:.2f} "
        f"(Recall={thr_entry['high_recall']['recall']:.4f}, F1={thr_entry['high_recall']['f1']:.4f})"
    )
    return {"history": history_payload, "thresholds": thr_entry}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train cancer detection models.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_RESNET_MODEL,
        choices=["custom_cnn", "resnet18", "resnet18_full", "resnet18_nomaxpool", "resnet50"],
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-layer4", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--batches_per_epoch", "--batches-per-epoch", dest="batches_per_epoch", type=int, default=None)
    parser.add_argument("--no-low-resource", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        model_name=args.model,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_epochs=args.max_epochs,
        stage1_epochs=args.stage1_epochs,
        lr=args.lr,
        lr_layer4=args.lr_layer4,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        patience=args.patience,
        num_workers=args.num_workers,
        batches_per_epoch=args.batches_per_epoch,
        low_resource=not args.no_low_resource,
        seed=args.seed,
    )
