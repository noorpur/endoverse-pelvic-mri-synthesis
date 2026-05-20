from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch import nn


def _finite(x):
    """Clamp tensors to finite values."""
    return torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)


def charbonnier(pred, target, eps=1e-3):
    """Smooth L1-like loss that is stable on MPS."""
    pred = _finite(pred)
    target = _finite(target)
    return torch.sqrt((pred - target) ** 2 + eps ** 2).mean()


def masked_charbonnier(pred, target, mask, mask_weight=1.0):
    """Mask-weighted Charbonnier loss for organ-aware emphasis."""
    pred = _finite(pred)
    target = _finite(target)
    mask = _finite(mask)
    weights = 1.0 + mask_weight * mask
    return (torch.sqrt((pred - target) ** 2 + 1e-3 ** 2) * weights).mean()


def sobel_edges(x):
    """Sobel edge magnitude used for structure-aware supervision."""
    x = _finite(x.clamp(0, 1))
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = nn.functional.conv2d(x, kx, padding=1)
    gy = nn.functional.conv2d(x, ky, padding=1)
    return torch.sqrt(torch.clamp(gx * gx + gy * gy, min=1e-6))


def edge_loss(pred, target):
    """Difference in edge magnitude."""
    return torch.mean(torch.abs(sobel_edges(pred) - sobel_edges(target)))


def soft_ssim_loss(pred, target):
    """Numerically stable local SSIM-style loss."""
    pred = _finite(pred.clamp(0, 1))
    target = _finite(target.clamp(0, 1))
    mu_x = nn.functional.avg_pool2d(pred, 5, 1, 2)
    mu_y = nn.functional.avg_pool2d(target, 5, 1, 2)
    sigma_x = torch.clamp(nn.functional.avg_pool2d(pred * pred, 5, 1, 2) - mu_x * mu_x, min=0.0)
    sigma_y = torch.clamp(nn.functional.avg_pool2d(target * target, 5, 1, 2) - mu_y * mu_y, min=0.0)
    sigma_xy = nn.functional.avg_pool2d(pred * target, 5, 1, 2) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = torch.clamp((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2), min=1e-4)
    ssim = torch.nan_to_num(numerator / denominator, nan=0.0, posinf=1.0, neginf=0.0)
    return torch.clamp((1 - ssim) / 2, 0, 1).mean()


def loss_fn(outputs, batch, config):
    """Combined objective for cross-sequence synthesis."""
    source_center = _finite(batch["source_center"])
    target = _finite(batch["target"])
    mask = _finite(batch["mask"])

    recon = _finite(outputs["reconstruction"].clamp(0, 1))
    translation = _finite(outputs["translation"].clamp(0, 1))
    cycle = _finite(outputs["cycle"].clamp(0, 1))

    recon_loss = masked_charbonnier(recon, source_center, mask, config.mask_weight)
    trans_l1 = masked_charbonnier(translation, target, mask, config.mask_weight)
    cycle_loss = masked_charbonnier(cycle, source_center, mask, config.mask_weight)
    ssim_loss = soft_ssim_loss(translation, target)
    grad_loss = edge_loss(translation, target)

    total = (
        config.recon_weight * (recon_loss + trans_l1)
        + config.cycle_weight * cycle_loss
        + config.ssim_weight * ssim_loss
        + config.edge_weight * grad_loss
    )
    total = torch.nan_to_num(total, nan=1e3, posinf=1e3, neginf=1e3)

    return total, {
        "recon_loss": float(recon_loss.detach().cpu()),
        "translation_l1": float(trans_l1.detach().cpu()),
        "cycle_loss": float(cycle_loss.detach().cpu()),
        "ssim_loss": float(ssim_loss.detach().cpu()),
        "edge_loss": float(grad_loss.detach().cpu()),
        "total_loss": float(total.detach().cpu()),
    }


def run_epoch(model, loader, optimizer, device, config, train=True):
    """Run one train or validation epoch."""
    model.train(train)
    rows = []
    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            outputs = model(batch["source"], batch["source_id"], batch["target_id"])
            loss, parts = loss_fn(outputs, batch, config)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        rows.append(parts)
    return pd.DataFrame(rows).mean().to_dict()


def fit_model(model, train_loader, val_loader, optimizer, scheduler, device, config, out_dir: Path):
    """Train with early stopping and always keep a usable checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = float("inf")
    best_path = out_dir / "best_model.pt"
    bad_epochs = 0

    # Save an initial checkpoint so there is always something to load even if
    # the first validation value is pathological.
    torch.save(model.state_dict(), best_path)

    for epoch in range(1, config.epochs + 1):
        train_stats = run_epoch(model, train_loader, optimizer, device, config, train=True)
        val_stats = run_epoch(model, val_loader, optimizer, device, config, train=False)
        if scheduler is not None:
            scheduler.step()

        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_stats.items()})
        row.update({f"val_{k}": v for k, v in val_stats.items()})
        history.append(row)

        print(
            f"  epoch {epoch:03d}/{config.epochs}: "
            f"train_total={row['train_total_loss']:.4f}, "
            f"val_total={row['val_total_loss']:.4f}, "
            f"val_l1={row['val_translation_l1']:.4f}, "
            f"val_edge={row['val_edge_loss']:.4f}, bad_epochs={bad_epochs}"
        )

        current = row["val_total_loss"]
        if pd.notna(current) and current < best_val - 1e-4:
            best_val = current
            torch.save(model.state_dict(), best_path)
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= config.patience:
            print(f"  Early stopping at epoch {epoch}; best_val_total={best_val:.4f}")
            break

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "history.csv", index=False)
    model.load_state_dict(torch.load(best_path, map_location=device))
    return hist_df, str(best_path)
