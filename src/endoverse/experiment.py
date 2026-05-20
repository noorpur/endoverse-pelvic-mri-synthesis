from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import optim
from .data import make_dataloaders
from .models import SharedLatentWorldModel
from .train import fit_model
from .metrics import compute_image_metrics, baseline_metrics
from .visualization import save_training_curves, save_translation_grid, save_error_map_grid, save_embedding_plot, save_baseline_comparison, save_best_case_grid
from .reporting import generate_report
from .utils import save_json, resolve_device, ensure_dirs

def _collect_predictions(model, loader, device):
    model.eval()
    source_centers, targets, preds, subj, embed = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            outputs = model(batch["source"], batch["source_id"], batch["target_id"])
            source_centers.append(batch["source_center"].cpu().numpy())
            targets.append(batch["target"].cpu().numpy())
            preds.append(outputs["translation"].cpu().numpy())
            embed.append(outputs["latent_pooled"].cpu().numpy())
            subj.extend(batch["subject_id"])
    return (
        np.concatenate(source_centers),
        np.concatenate(targets),
        np.concatenate(preds),
        np.concatenate(embed),
        np.array(subj),
    )

def run_full_experiment(config):
    paths = config.paths()
    ensure_dirs(paths)
    device = resolve_device(config.device)
    print(f"Resolved device: {device}")
    bundle = make_dataloaders(config)
    print(f"Dataset ready: {bundle.dataset_sizes}")
    print(f"Using cached slice-pair file: {bundle.cache_path}")

    model = SharedLatentWorldModel(
        in_channels=config.context_slices,
        hidden_channels=config.hidden_channels,
        latent_dim=config.latent_dim,
        depth=config.transformer_depth,
        num_heads=config.num_heads,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    print("Starting EndoVerse v10 polished Mac/MPS training with 2.5D context, geometry-safe crops, edge loss, SSIM loss, and skip decoding...")
    history_df, best_model_path = fit_model(model, bundle.train_loader, bundle.val_loader, optimizer, scheduler, device, config, paths["models"])

    source_center, target, pred, embedding, subjects = _collect_predictions(model, bundle.test_loader, device)
    model_metrics = compute_image_metrics(target, pred)
    baselines = baseline_metrics(source_center, target)

    rows = [{"method": "EndoVerse_v10", **model_metrics}]
    for name, vals in baselines.items():
        rows.append({"method": name, **vals})
    metrics_df = pd.DataFrame(rows)
    metrics_path = paths["results"] / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    history_path = paths["results"] / "history.csv"
    history_df.to_csv(history_path, index=False)

    pred_rows = []
    abs_err = np.mean(np.abs(target - pred), axis=(1, 2, 3))
    for i in range(len(source_center)):
        pred_rows.append({"subject_id": subjects[i], "sample_index": i, "mae": float(abs_err[i])})
    pred_path = paths["results"] / "predictions_test.csv"
    pd.DataFrame(pred_rows).to_csv(pred_path, index=False)

    figs = []
    fig1 = paths["figures"] / "training_curves.png"
    save_training_curves(history_df, fig1)
    figs.append(str(fig1))

    fig2 = paths["figures"] / "translation_grid.png"
    save_translation_grid(source_center, target, pred, fig2)
    figs.append(str(fig2))

    fig3 = paths["figures"] / "error_map_grid.png"
    save_error_map_grid(target, pred, fig3)
    figs.append(str(fig3))

    fig4 = paths["figures"] / "latent_embedding_pca.png"
    save_embedding_plot(embedding, subjects, fig4)
    figs.append(str(fig4))

    fig5 = paths["figures"] / "baseline_comparison_grid.png"
    save_baseline_comparison(source_center, target, pred, fig5)
    figs.append(str(fig5))

    fig6 = paths["figures"] / "best_case_gallery.png"
    save_best_case_grid(source_center, target, pred, fig6)
    figs.append(str(fig6))

    summary = {
        "dataset_sizes": bundle.dataset_sizes,
        "cache_path": bundle.cache_path,
        "best_model_path": str(best_model_path),
        "metrics_path": str(metrics_path),
        "history_path": str(history_path),
        "predictions_path": str(pred_path),
        "figures_dir": str(paths["figures"]),
        "figures": figs,
        "split_manifest": bundle.split_manifest,
        "test_metrics": model_metrics,
        "baseline_metrics": baselines,
    }
    summary_path = paths["results"] / "experiment_summary.json"
    save_json(summary, summary_path)
    report_path = paths["analysis"] / "experiment_report.md"
    generate_report(config, summary, metrics_df, report_path)
    return {"metrics": metrics_df, "history": history_df, "summary": summary, "analysis_report": str(report_path)}
