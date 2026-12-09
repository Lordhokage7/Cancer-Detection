"""Phase 4 unit tests for model architectures, low-resource step/VRAM, overfit, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data import (
    CNN_IMAGE_SIZE,
    RESNET18_IMAGE_SIZE,
    RESNET50_IMAGE_SIZE,
    SEED,
    set_seed,
)
from src.models import (
    ResNet18Classifier,
    ResNet50Classifier,
    ResNetClassifier,
    build_model,
    load_checkpoint,
    save_checkpoint,
)
from src.evaluate import GradCAM, bootstrap_confidence_intervals, paired_bootstrap_auc_diff, select_gradcam_target_layer
from src.train import compute_pos_weight, tune_val_thresholds
from src.tune import run_optuna_search


def test_model_output_shapes() -> None:
    """Verify CustomCNN, ResNet18 variants (incl. nomaxpool), and ResNet50 output (B, 1) logits."""
    set_seed(SEED)
    cnn = build_model("custom_cnn", pretrained=False)
    res18 = build_model("resnet18", pretrained=False)
    res18_full = build_model("resnet18_full", pretrained=False)
    res18_nomax = build_model("resnet18_nomaxpool", pretrained=False)
    res50 = build_model("resnet50", pretrained=False)

    for m in (cnn, res18, res18_full, res18_nomax, res50):
        m.eval()

    assert isinstance(res18_nomax.backbone.maxpool, nn.Identity)

    x_cnn = torch.randn(2, 3, CNN_IMAGE_SIZE, CNN_IMAGE_SIZE)
    x_r18 = torch.randn(2, 3, RESNET18_IMAGE_SIZE, RESNET18_IMAGE_SIZE)
    x_r50 = torch.randn(2, 3, RESNET50_IMAGE_SIZE, RESNET50_IMAGE_SIZE)

    with torch.no_grad():
        out_cnn = cnn(x_cnn)
        out_r18 = res18(x_r18)
        out_r18_full = res18_full(x_r18)
        out_r18_nomax = res18_nomax(x_r18)
        out_r50 = res50(x_r50)

    assert out_cnn.shape == (2, 1)
    assert out_r18.shape == out_r18_full.shape == out_r18_nomax.shape == (2, 1)
    assert out_r50.shape == (2, 1)
    for out in (out_cnn, out_r18, out_r18_full, out_r18_nomax, out_r50):
        assert torch.isfinite(out).all()


def test_resnet_two_stage_freezing() -> None:
    """Verify Stage 1 freezes backbone and Stage 2 unfreezes only layer4 + head."""
    for cls in (ResNet18Classifier, ResNet50Classifier):
        model = cls(pretrained=False)
        model.freeze_backbone()
        assert not any(p.requires_grad for p in model.backbone.layer1.parameters())
        assert not any(p.requires_grad for p in model.backbone.layer4.parameters())
        assert all(p.requires_grad for p in model.backbone.fc.parameters())

        model.unfreeze_layer4_and_head()
        assert not any(p.requires_grad for p in model.backbone.layer3.parameters())
        assert all(p.requires_grad for p in model.backbone.layer4.parameters())
        assert all(p.requires_grad for p in model.backbone.fc.parameters())

    full_model = ResNetClassifier(arch="resnet18_nomaxpool", pretrained=False)
    full_model.freeze_backbone()
    assert not any(p.requires_grad for p in full_model.backbone.layer1.parameters())
    full_model.unfreeze_all()
    assert all(p.requires_grad for p in full_model.backbone.parameters())
    groups = full_model.get_full_param_groups(lr_early=1e-5, lr_late=5e-5, lr_head=1e-3)
    assert [g["lr"] for g in groups] == [1e-5, 5e-5, 1e-3]


def test_one_batch_overfit() -> None:
    """Verify loss drops cleanly over 30 gradient steps on a single fixed batch."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for model_name, img_size in [("custom_cnn", CNN_IMAGE_SIZE), ("resnet18", RESNET18_IMAGE_SIZE)]:
        model = build_model(model_name, pretrained=False, dropout=0.0).to(device)
        model.train()
        x = torch.randn(8, 3, img_size, img_size, device=device)
        y = torch.tensor([[0.0], [1.0], [0.0], [1.0], [1.0], [0.0], [1.0], [0.0]], device=device)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

        losses = []
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        assert losses[-1] < losses[0] * 0.5, (
            f"{model_name} failed to overfit one batch: start={losses[0]:.4f}, end={losses[-1]:.4f}"
        )


def test_low_resource_batch64_step_and_peak_vram() -> None:
    """Verify one AMP + channels_last training step at batch size 64 and print peak VRAM."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model("resnet18", pretrained=False, dropout=0.3).to(
        device, memory_format=torch.channels_last
    )
    model.train()
    x = torch.randn(64, 3, RESNET18_IMAGE_SIZE, RESNET18_IMAGE_SIZE, device=device).contiguous(
        memory_format=torch.channels_last
    )
    y = torch.randint(0, 2, (64, 1), dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        logits = model(x)
        loss = criterion(logits, y)
    scaler.scale(loss / 4).backward()
    scaler.step(optimizer)
    scaler.update()

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(f"\n[VRAM Check] Batch-64 ResNet18 step peak VRAM: {peak_vram_mb:.2f} MB (device={device})")
    if device.type == "cuda":
        assert peak_vram_mb > 0.0
    assert torch.isfinite(loss).all()


def test_checkpoint_save_load_roundtrip(tmp_path: Path) -> None:
    """Verify saving and reloading a checkpoint produces identical eval outputs."""
    set_seed(SEED)
    for model_name, img_size in [
        ("custom_cnn", CNN_IMAGE_SIZE),
        ("resnet18", RESNET18_IMAGE_SIZE),
        ("resnet18_full", RESNET18_IMAGE_SIZE),
        ("resnet18_nomaxpool", RESNET18_IMAGE_SIZE),
        ("resnet50", RESNET50_IMAGE_SIZE),
    ]:
        model = build_model(model_name, pretrained=False, dropout=0.25)
        model.eval()
        x = torch.randn(3, 3, img_size, img_size)
        with torch.no_grad():
            expected = model(x)

        ckpt_file = tmp_path / f"{model_name}.pt"
        save_checkpoint(
            model,
            ckpt_file,
            model_name=model_name,
            image_size=img_size,
            extra={"dropout": 0.25, "val_auc": 0.91},
        )
        loaded_model, ckpt_meta = load_checkpoint(ckpt_file, device="cpu", pretrained=False)
        assert ckpt_meta["model_name"] == model_name
        assert ckpt_meta["image_size"] == img_size
        with torch.no_grad():
            actual = loaded_model(x)

        assert torch.allclose(expected, actual, atol=1e-6)


def test_pos_weight_and_threshold_tuning() -> None:
    """Verify pos_weight calculation and validation threshold tuning helpers."""
    df = pd.DataFrame({"label": [0, 0, 0, 1, 1]})
    assert abs(compute_pos_weight(df) - 1.5) < 1e-6

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.45, 0.40, 0.70, 0.85, 0.95])
    tuned = tune_val_thresholds(y_true, y_prob, target_recall=0.95)
    assert tuned["high_recall"]["recall"] >= 0.95
    assert tuned["best_f1"]["f1"] >= tuned["default_0_50"]["f1"]


def test_gradcam_and_bootstrap_ci() -> None:
    """Verify GradCAM works on CustomCNN & ResNet18_nomaxpool and bootstrap CIs are bounded."""
    set_seed(SEED)
    for model_name in ("custom_cnn", "resnet18_nomaxpool"):
        model = build_model(model_name, pretrained=False)
        target_layer = select_gradcam_target_layer(model)
        x = torch.randn(1, 3, 96, 96)
        with GradCAM(model, target_layer) as cam_engine:
            cam, prob = cam_engine.generate(x)
        assert cam.shape == (96, 96)
        assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
        assert 0.0 <= prob <= 1.0

    y_true = np.array([0, 0, 1, 1] * 25)
    y_prob = np.array([0.1, 0.3, 0.7, 0.9] * 25)
    cis = bootstrap_confidence_intervals(y_true, y_prob, threshold=0.5, n_resamples=50, seed=SEED)
    for key in ("roc_auc_ci95", "recall_ci95", "f1_ci95"):
        lo, hi = cis[key]
        assert 0.0 <= lo <= hi <= 1.0

    p_diff = paired_bootstrap_auc_diff(y_true, y_prob, y_prob, n_resamples=50, seed=SEED)
    assert p_diff["auc_diff_b_minus_a"] == 0.0
    assert p_diff["excludes_zero"] is False


def test_optuna_search_smoke() -> None:
    """Verify Optuna search runs 1 trial cleanly on a tiny subset without touching test.csv."""
    rng = np.random.default_rng(SEED)
    tiny_imgs = rng.integers(0, 255, size=(16, 96, 96, 3), dtype=np.uint8)
    tiny_df = pd.DataFrame({"label": [0, 1] * 8})
    res = run_optuna_search(
        base_model="resnet18_nomaxpool",
        n_trials=1,
        train_frac=1.0,
        max_epochs=2,
        stage1_epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        max_train_batches=2,
        max_val_batches=2,
        train_imgs=tiny_imgs,
        val_imgs=tiny_imgs[:8],
        train_df=tiny_df,
        val_df=tiny_df.iloc[:8],
        pretrained=False,
        save_artifacts=False,
        seed=SEED,
    )
    assert res["n_trials"] == 1
    assert len(res["trials"]) == 1
    assert 0.0 <= res["best_val_auc"] <= 1.0


def test_final_model_loads_and_predicts() -> None:
    """Verify checkpoints/final_model.json exists, loads cleanly, and predicts in [0, 1]."""
    import json
    from src.data import PROJECT_ROOT, get_transforms
    from PIL import Image

    final_json = PROJECT_ROOT / "checkpoints" / "final_model.json"
    assert final_json.exists(), f"Missing {final_json}"
    meta = json.loads(final_json.read_text(encoding="utf-8"))
    ckpt_path = Path(meta["checkpoint_path"])
    assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"

    model, ckpt = load_checkpoint(ckpt_path, device="cpu", pretrained=False)
    img_size = int(meta["image_size"])
    assert ckpt["image_size"] == img_size
    dummy = Image.fromarray(np.zeros((96, 96, 3), dtype=np.uint8), mode="RGB")
    x = get_transforms(image_size=img_size, is_train=False)(dummy).unsqueeze(0)
    with torch.no_grad():
        prob = float(torch.sigmoid(model(x)).item())
    assert 0.0 <= prob <= 1.0

