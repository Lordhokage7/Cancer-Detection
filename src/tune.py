"""Phase 6 Optuna hyperparameter search, full retrain, and paired evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RESNET18_IMAGE_SIZE,
    SEED,
    get_device,
    get_gpu_transforms,
    set_seed,
)
from src.evaluate import (
    bootstrap_confidence_intervals,
    compute_metrics_at_threshold,
    paired_bootstrap_auc_diff,
    predict_on_test,
)
from src.models import ResNetClassifier, build_model, load_checkpoint, save_checkpoint
from src.train import (
    InMemoryBatchLoader,
    compute_pos_weight,
    evaluate_validation,
    save_thresholds_entry,
    set_below_normal_priority,
    setup_logger,
    train_one_epoch,
    tune_val_thresholds,
)

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def _make_optimizer(
    model: ResNetClassifier,
    optimizer_name: str,
    lr_head: float,
    backbone_scale: float,
    weight_decay: float,
    stage: str,
) -> torch.optim.Optimizer:
    """Create AdamW or SGD+momentum optimizer for Stage 1 or Stage 2 discriminative LRs."""
    if stage == "stage1":
        params: Any = filter(lambda p: p.requires_grad, model.parameters())
    else:
        lr_late = lr_head * backbone_scale
        lr_early = 0.2 * lr_late
        params = model.get_full_param_groups(lr_early=lr_early, lr_late=lr_late, lr_head=lr_head)

    if optimizer_name == "adamw":
        if stage == "stage1":
            return AdamW(params, lr=lr_head, weight_decay=weight_decay)
        return AdamW(params, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        if stage == "stage1":
            return SGD(params, lr=lr_head, momentum=0.9, nesterov=True, weight_decay=weight_decay)
        return SGD(params, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def run_optuna_search(
    base_model: str = "resnet18_nomaxpool",
    n_trials: int = 8,
    train_frac: float = 0.30,
    max_epochs: int = 4,
    stage1_epochs: int = 1,
    batch_size: int = 64,
    grad_accum_steps: int = 4,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    train_imgs: np.ndarray | None = None,
    val_imgs: np.ndarray | None = None,
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    pretrained: bool = True,
    save_artifacts: bool = True,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run Optuna search on a stratified/random train subset evaluated on VAL only."""
    set_below_normal_priority()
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

    logger = setup_logger("optuna_search", LOGS_DIR / "optuna_search.log") if save_artifacts else None

    if train_df is None:
        train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    if val_df is None:
        val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    if train_imgs is None:
        train_imgs = np.load(PROCESSED_DATA_DIR / "train_images.npy")
    if val_imgs is None:
        val_imgs = np.load(PROCESSED_DATA_DIR / "val_images.npy")

    # Deterministic random 30% subset of train split (VAL remains complete unless capped for smoke test)
    rng = np.random.default_rng(seed)
    n_sub = max(1, int(round(len(train_df) * train_frac)))
    sub_idx = np.sort(rng.choice(len(train_df), size=n_sub, replace=False))
    sub_imgs = train_imgs[sub_idx]
    sub_labels = train_df["label"].to_numpy(dtype=np.int64)[sub_idx]

    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    if max_val_batches is not None:
        val_limit = min(len(val_labels), max_val_batches * batch_size)
        val_imgs = val_imgs[:val_limit]
        val_labels = val_labels[:val_limit]

    pos_weight_val = compute_pos_weight(train_df)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    gpu_train_tf = get_gpu_transforms(image_size=RESNET18_IMAGE_SIZE, is_train=True)
    gpu_eval_tf = get_gpu_transforms(image_size=RESNET18_IMAGE_SIZE, is_train=False)

    if logger:
        logger.info(
            f"Starting Optuna search | base_model={base_model} | trials={n_trials} | "
            f"train_subset={len(sub_labels):,} ({train_frac:.0%}) | val={len(val_labels):,} | "
            f"max_epochs={max_epochs} | batch={batch_size}x{grad_accum_steps}"
        )

    trial_records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        set_seed(seed + trial.number)
        lr_head = trial.suggest_float("lr_head", 3e-4, 3e-3, log=True)
        backbone_scale = trial.suggest_float("backbone_scale", 0.02, 0.20, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.1)
        optimizer_name = trial.suggest_categorical("optimizer", ["adamw", "sgd"])
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

        train_loader = InMemoryBatchLoader(
            sub_imgs, sub_labels, batch_size=batch_size, shuffle=True, seed=seed, max_batches=max_train_batches
        )
        val_loader = InMemoryBatchLoader(
            val_imgs, val_labels, batch_size=batch_size, shuffle=False, seed=seed
        )

        model = build_model(base_model, pretrained=pretrained, dropout=dropout)
        assert isinstance(model, ResNetClassifier)
        model = model.to(device, memory_format=torch.channels_last)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_trial_auc = -1.0
        s1_ep = min(stage1_epochs, max_epochs)
        s2_ep = max_epochs - s1_ep

        # Stage 1
        model.freeze_backbone()
        optimizer = _make_optimizer(model, optimizer_name, lr_head, backbone_scale, weight_decay, "stage1")
        for ep in range(1, s1_ep + 1):
            t0 = time.perf_counter()
            train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, use_amp,
                gpu_train_tf, grad_accum_steps=grad_accum_steps, max_batches=max_train_batches
            )
            _, _, val_auc, _, _ = evaluate_validation(
                model, val_loader, criterion, device, use_amp, gpu_eval_tf
            )
            best_trial_auc = max(best_trial_auc, val_auc)
            if logger:
                logger.info(
                    f"[Trial {trial.number}] Ep {ep}/{max_epochs} (S1) | val_auc={val_auc:.4f} | {time.perf_counter()-t0:.1f}s"
                )
            trial.report(val_auc, step=ep)
            if trial.should_prune():
                trial_records.append({
                    "trial_number": trial.number, "state": "PRUNED", "pruned_epoch": ep,
                    "val_auc": best_trial_auc, "params": dict(trial.params),
                })
                raise optuna.TrialPruned()

        # Stage 2
        if s2_ep > 0:
            model.unfreeze_all()
            optimizer = _make_optimizer(model, optimizer_name, lr_head, backbone_scale, weight_decay, "stage2")
            scheduler = CosineAnnealingLR(optimizer, T_max=s2_ep, eta_min=1e-6)
            for offset in range(1, s2_ep + 1):
                ep = s1_ep + offset
                t0 = time.perf_counter()
                train_one_epoch(
                    model, train_loader, criterion, optimizer, scaler, device, use_amp,
                    gpu_train_tf, grad_accum_steps=grad_accum_steps, max_batches=max_train_batches
                )
                _, _, val_auc, _, _ = evaluate_validation(
                    model, val_loader, criterion, device, use_amp, gpu_eval_tf
                )
                scheduler.step()
                best_trial_auc = max(best_trial_auc, val_auc)
                if logger:
                    logger.info(
                        f"[Trial {trial.number}] Ep {ep}/{max_epochs} (S2) | val_auc={val_auc:.4f} | {time.perf_counter()-t0:.1f}s"
                    )
                trial.report(val_auc, step=ep)
                if trial.should_prune():
                    trial_records.append({
                        "trial_number": trial.number, "state": "PRUNED", "pruned_epoch": ep,
                        "val_auc": best_trial_auc, "params": dict(trial.params),
                    })
                    raise optuna.TrialPruned()

        trial_records.append({
            "trial_number": trial.number, "state": "COMPLETE",
            "val_auc": best_trial_auc, "params": dict(trial.params),
        })
        return best_trial_auc

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    summary = {
        "base_model": base_model,
        "n_trials": n_trials,
        "train_subset_size": int(len(sub_labels)),
        "val_size": int(len(val_labels)),
        "best_trial_number": int(best_trial.number),
        "best_val_auc": float(best_trial.value),
        "best_params": dict(best_trial.params),
        "trials": trial_records,
    }
    if save_artifacts:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "optuna_trials.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        plot_optuna_history(trial_records, FIGURES_DIR / "optuna_history.png")
    if logger:
        logger.info(f"Optuna complete | best_trial={best_trial.number} | best_val_auc={best_trial.value:.4f} | params={best_trial.params}")
    return summary


def plot_optuna_history(trials: list[dict[str, Any]], out_path: Path) -> None:
    """Plot Optuna optimization trial ROC-AUC and best-so-far envelope."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nums = [t["trial_number"] for t in trials]
    aucs = [t["val_auc"] for t in trials]
    states = [t["state"] for t in trials]

    best_so_far = []
    cur = -1.0
    for a in aucs:
        cur = max(cur, a)
        best_so_far.append(cur)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for n, a, st in zip(nums, aucs, states):
        color = "#4C72B0" if st == "COMPLETE" else "#C44E52"
        marker = "o" if st == "COMPLETE" else "x"
        ax.scatter([n], [a], color=color, marker=marker, s=80, zorder=4)
    ax.plot(nums, best_so_far, color="#55A868", linewidth=2.2, label="Best Val ROC-AUC So Far")
    ax.scatter([], [], color="#4C72B0", marker="o", label="Complete Trial")
    ax.scatter([], [], color="#C44E52", marker="x", label="Pruned Trial")
    ax.set_title("Optuna Hyperparameter Search History (30% Train, Full Val)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Validation ROC-AUC")
    ax.set_xticks(nums)
    ax.grid(True, alpha=0.35)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def retrain_best_config(
    best_params: dict[str, Any],
    base_model: str = "resnet18_nomaxpool",
    max_epochs: int = 10,
    stage1_epochs: int = 2,
    batch_size: int = 64,
    grad_accum_steps: int = 4,
    patience: int = 3,
    seed: int = SEED,
) -> dict[str, Any]:
    """Retrain best Optuna config on FULL train split and tune thresholds on VAL only."""
    set_below_normal_priority()
    set_seed(seed)
    device = get_device()
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    tuned_name = f"{base_model}_tuned"
    logger = setup_logger(tuned_name, LOGS_DIR / "train_tuned.log")

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    train_imgs = np.load(PROCESSED_DATA_DIR / "train_images.npy")
    val_imgs = np.load(PROCESSED_DATA_DIR / "val_images.npy")

    train_loader = InMemoryBatchLoader(
        train_imgs, train_df["label"].to_numpy(dtype=np.int64), batch_size=batch_size, shuffle=True, seed=seed
    )
    val_loader = InMemoryBatchLoader(
        val_imgs, val_df["label"].to_numpy(dtype=np.int64), batch_size=batch_size, shuffle=False, seed=seed
    )

    lr_head = float(best_params["lr_head"])
    backbone_scale = float(best_params["backbone_scale"])
    dropout = float(best_params["dropout"])
    optimizer_name = str(best_params["optimizer"])
    weight_decay = float(best_params["weight_decay"])

    logger.info(
        f"Retraining {tuned_name} on FULL train ({len(train_df):,}) | "
        f"params={best_params} | batch={batch_size}x{grad_accum_steps}"
    )

    model = build_model(base_model, pretrained=True, dropout=dropout)
    assert isinstance(model, ResNetClassifier)
    model = model.to(device, memory_format=torch.channels_last)

    pos_weight_val = compute_pos_weight(train_df)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gpu_train_tf = get_gpu_transforms(image_size=RESNET18_IMAGE_SIZE, is_train=True)
    gpu_eval_tf = get_gpu_transforms(image_size=RESNET18_IMAGE_SIZE, is_train=False)

    ckpt_path = CHECKPOINTS_DIR / f"{tuned_name}_best.pt"
    history: list[dict[str, Any]] = []
    best_val_auc = -1.0
    best_epoch = -1
    no_improve = 0

    def _log_ep(ep: int, stage: str, opt: torch.optim.Optimizer, t0: float, tr_l: float, tr_a: float, va_l: float, va_a: float, va_auc: float) -> None:
        vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
        elapsed = time.perf_counter() - t0
        history.append({
            "epoch": ep, "stage": stage, "train_loss": round(tr_l, 6), "train_acc": round(tr_a, 6),
            "val_loss": round(va_l, 6), "val_acc": round(va_a, 6), "val_auc": round(va_auc, 6),
            "lr": opt.param_groups[-1]["lr"], "peak_vram_mb": round(vram, 1), "epoch_time_sec": round(elapsed, 2),
        })
        logger.info(
            f"[{stage}] Epoch {ep:02d}/{max_epochs} | train_loss={tr_l:.4f} train_acc={tr_a:.4f} | "
            f"val_loss={va_l:.4f} val_acc={va_a:.4f} val_auc={va_auc:.4f} | peak_vram={vram:.1f}MB | {elapsed:.1f}s"
        )

    # Stage 1
    model.freeze_backbone()
    opt = _make_optimizer(model, optimizer_name, lr_head, backbone_scale, weight_decay, "stage1")
    for ep in range(1, stage1_epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tr_l, tr_a = train_one_epoch(
            model, train_loader, criterion, opt, scaler, device, use_amp, gpu_train_tf, grad_accum_steps=grad_accum_steps
        )
        va_l, va_a, va_auc, _, _ = evaluate_validation(model, val_loader, criterion, device, use_amp, gpu_eval_tf)
        _log_ep(ep, "stage1_head", opt, t0, tr_l, tr_a, va_l, va_a, va_auc)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_epoch = ep
            save_checkpoint(model, ckpt_path, model_name=base_model, image_size=RESNET18_IMAGE_SIZE,
                            extra={"epoch": ep, "val_auc": va_auc, "dropout": dropout, "tuned": True})

    # Stage 2
    s2_epochs = max_epochs - stage1_epochs
    model.unfreeze_all()
    opt = _make_optimizer(model, optimizer_name, lr_head, backbone_scale, weight_decay, "stage2")
    scheduler = CosineAnnealingLR(opt, T_max=s2_epochs, eta_min=1e-6)
    for offset in range(1, s2_epochs + 1):
        ep = stage1_epochs + offset
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        tr_l, tr_a = train_one_epoch(
            model, train_loader, criterion, opt, scaler, device, use_amp, gpu_train_tf, grad_accum_steps=grad_accum_steps
        )
        va_l, va_a, va_auc, _, _ = evaluate_validation(model, val_loader, criterion, device, use_amp, gpu_eval_tf)
        scheduler.step()
        _log_ep(ep, "stage2_full_ft", opt, t0, tr_l, tr_a, va_l, va_a, va_auc)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_epoch = ep
            no_improve = 0
            save_checkpoint(model, ckpt_path, model_name=base_model, image_size=RESNET18_IMAGE_SIZE,
                            extra={"epoch": ep, "val_auc": va_auc, "dropout": dropout, "tuned": True})
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"Early stopping triggered at epoch {ep} (patience={patience}).")
                break

    hist_payload = {
        "model_name": tuned_name, "base_model": base_model, "image_size": RESNET18_IMAGE_SIZE,
        "best_epoch": best_epoch, "best_val_auc": best_val_auc, "params": best_params, "epochs": history,
    }
    (REPORTS_DIR / f"history_{tuned_name}.json").write_text(json.dumps(hist_payload, indent=2), encoding="utf-8")

    # Tune thresholds on VAL only
    best_model, _ = load_checkpoint(ckpt_path, device=device, pretrained=False, dropout=dropout)
    best_model = best_model.to(device, memory_format=torch.channels_last)
    _, _, _, y_prob_val, y_true_val = evaluate_validation(best_model, val_loader, criterion, device, use_amp, gpu_eval_tf)
    thr_entry = tune_val_thresholds(y_true_val, y_prob_val, target_recall=0.95)
    thr_entry["best_epoch"] = best_epoch
    save_thresholds_entry(tuned_name, thr_entry, CHECKPOINTS_DIR / "thresholds.json")
    logger.info(f"Retrain complete | best_epoch={best_epoch} | best_val_auc={best_val_auc:.4f}")
    return {"history": hist_payload, "thresholds": thr_entry, "ckpt_path": str(ckpt_path)}


def plot_tuning_comparison(
    untuned_res: dict[str, Any],
    tuned_res: dict[str, Any],
    paired_tuned_vs_untuned: dict[str, Any],
    out_path: Path,
) -> None:
    """Render untuned vs. tuned test comparison table with 95% CIs."""
    rows = []
    for label, res in [("resnet18_nomaxpool (Untuned)", untuned_res), ("resnet18_nomaxpool_tuned", tuned_res)]:
        for op_key, op_lbl in [("best_f1", "Best F1"), ("high_recall", "High Recall")]:
            m = res[op_key]
            ci = res[f"{op_key}_ci"]
            rows.append([
                label, op_lbl, f"{m['threshold']:.2f}",
                f"{m['roc_auc']:.4f} [{ci['roc_auc_ci95'][0]:.4f}, {ci['roc_auc_ci95'][1]:.4f}]",
                f"{m['recall']:.4f} [{ci['recall_ci95'][0]:.4f}, {ci['recall_ci95'][1]:.4f}]",
                f"{m['f1']:.4f} [{ci['f1_ci95'][0]:.4f}, {ci['f1_ci95'][1]:.4f}]",
                f"{m['precision']:.4f}", f"{m['accuracy']:.4f}",
            ])

    cols = ["Model", "Operating Point", "Thr (Val)", "ROC-AUC (95% CI)", "Recall (95% CI)", "F1 (95% CI)", "Precision", "Accuracy"]
    fig, ax = plt.subplots(figsize=(15.5, 3.6))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    table.auto_set_column_width(col=list(range(len(cols))))
    table.scale(1.0, 1.85)
    for (r, _), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F4F6F9")
        else:
            cell.set_facecolor("#FFFFFF")

    diff = paired_tuned_vs_untuned["auc_diff_b_minus_a"]
    ci = paired_tuned_vs_untuned["ci95"]
    sig = "excludes 0" if paired_tuned_vs_untuned["excludes_zero"] else "includes 0 (within noise)"
    ax.set_title(
        f"Untuned vs. Tuned Test Comparison (n=33,004) | Paired Delta AUC = {diff:+.4f}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}] ({sig})",
        fontsize=11.5, fontweight="bold", pad=14,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_select_final(base_model: str = "resnet18_nomaxpool") -> dict[str, Any]:
    """Evaluate tuned model ONCE on test.csv, run paired bootstraps, and write final_model.json."""
    set_seed(SEED)
    device = get_device()
    tuned_name = f"{base_model}_tuned"
    thresholds_all = json.loads((CHECKPOINTS_DIR / "thresholds.json").read_text(encoding="utf-8"))

    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")
    y_true = test_df["label"].to_numpy(dtype=int)
    test_imgs = np.load(PROCESSED_DATA_DIR / "test_images.npy")

    # Predict ONCE on test.csv for custom_cnn, untuned Model B, and tuned Model B
    _, _, probs_cnn = predict_on_test(CHECKPOINTS_DIR / "custom_cnn_best.pt", test_df, test_imgs, device)
    _, _, probs_untuned = predict_on_test(CHECKPOINTS_DIR / f"{base_model}_best.pt", test_df, test_imgs, device)
    _, _, probs_tuned = predict_on_test(CHECKPOINTS_DIR / f"{tuned_name}_best.pt", test_df, test_imgs, device)

    def _summarize(name: str, y_prob: np.ndarray) -> dict[str, Any]:
        thr_cfg = thresholds_all[name]
        t_f1 = float(thr_cfg["best_f1"]["threshold"])
        t_hr = float(thr_cfg["high_recall"]["threshold"])
        return {
            "val_roc_auc": float(thr_cfg["val_roc_auc"]),
            "best_f1": compute_metrics_at_threshold(y_true, y_prob, t_f1),
            "best_f1_ci": bootstrap_confidence_intervals(y_true, y_prob, t_f1, n_resamples=1000, seed=SEED),
            "high_recall": compute_metrics_at_threshold(y_true, y_prob, t_hr),
            "high_recall_ci": bootstrap_confidence_intervals(y_true, y_prob, t_hr, n_resamples=1000, seed=SEED),
        }

    untuned_res = _summarize(base_model, probs_untuned)
    tuned_res = _summarize(tuned_name, probs_tuned)

    paired_tuned_vs_untuned = paired_bootstrap_auc_diff(y_true, probs_untuned, probs_tuned, n_resamples=1000, seed=SEED)
    paired_model_b_vs_cnn = paired_bootstrap_auc_diff(y_true, probs_cnn, probs_untuned, n_resamples=1000, seed=SEED)

    plot_tuning_comparison(untuned_res, tuned_res, paired_tuned_vs_untuned, FIGURES_DIR / "tuning_comparison.png")

    # Pick final model strictly by VAL ROC-AUC
    val_auc_untuned = float(thresholds_all[base_model]["val_roc_auc"])
    val_auc_tuned = float(thresholds_all[tuned_name]["val_roc_auc"])
    if val_auc_tuned > val_auc_untuned:
        winner = tuned_name
        winner_ckpt = str(CHECKPOINTS_DIR / f"{tuned_name}_best.pt")
        winner_val_auc = val_auc_tuned
        winner_test_probs = probs_tuned
    else:
        winner = base_model
        winner_ckpt = str(CHECKPOINTS_DIR / f"{base_model}_best.pt")
        winner_val_auc = val_auc_untuned
        winner_test_probs = probs_untuned

    paired_final_vs_cnn = paired_bootstrap_auc_diff(y_true, probs_cnn, winner_test_probs, n_resamples=1000, seed=SEED)

    final_payload = {
        "final_model_name": winner,
        "arch": base_model,
        "checkpoint_path": winner_ckpt,
        "image_size": RESNET18_IMAGE_SIZE,
        "val_roc_auc": winner_val_auc,
        "thresholds": thresholds_all[winner],
    }
    (CHECKPOINTS_DIR / "final_model.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")

    eval_summary = {
        "untuned": untuned_res,
        "tuned": tuned_res,
        "paired_bootstrap_tuned_vs_untuned": paired_tuned_vs_untuned,
        "paired_bootstrap_model_b_vs_custom_cnn": paired_model_b_vs_cnn,
        "paired_bootstrap_final_vs_custom_cnn": paired_final_vs_cnn,
        "final_model_selected_by_val_auc": winner,
        "val_auc_untuned": val_auc_untuned,
        "val_auc_tuned": val_auc_tuned,
    }
    (REPORTS_DIR / "tuning_evaluation.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(json.dumps(eval_summary, indent=2))
    return eval_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 6 Optuna tuning, retrain, and final evaluation.")
    parser.add_argument("--base-model", type=str, default="resnet18_nomaxpool")
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument("--train-frac", type=float, default=0.30)
    parser.add_argument("--search-epochs", type=int, default=4)
    parser.add_argument("--retrain-epochs", type=int, default=10)
    args = parser.parse_args()

    search_res = run_optuna_search(
        base_model=args.base_model,
        n_trials=args.n_trials,
        train_frac=args.train_frac,
        max_epochs=args.search_epochs,
    )
    retrain_best_config(
        best_params=search_res["best_params"],
        base_model=args.base_model,
        max_epochs=args.retrain_epochs,
    )
    evaluate_and_select_final(base_model=args.base_model)
