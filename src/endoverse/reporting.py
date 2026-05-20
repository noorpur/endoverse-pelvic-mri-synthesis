from pathlib import Path

import pandas as pd


def _fmt(x):
    try:
        return f"{float(x):.4f}"
    except Exception:
        return str(x)


def generate_report(config, summary: dict, metrics_df: pd.DataFrame, out_path: Path):
    """Write a concise experiment report from saved results."""
    baseline_rows = []
    for _, row in metrics_df.iterrows():
        baseline_rows.append(f"| {row['method']} | {_fmt(row['mae'])} | {_fmt(row['ssim'])} | {_fmt(row['psnr'])} |")
    table = "\n".join(["| Method | MAE ↓ | SSIM ↑ | PSNR ↑ |", "|---|---:|---:|---:|"] + baseline_rows)

    text = f"""
# EndoVerse v10 experiment report

## Overview

EndoVerse v10 is a local, Apple-Silicon-friendly latent world model for **T1FS → T2FS pelvic MRI synthesis** using the public UT-EndoMRI dataset. The model uses cropped 2.5D source context, sequence-conditioning, a checkerboard-free skip decoder, SSIM-aware loss, Sobel edge loss, cycle consistency, and baseline comparisons.

## Configuration

- Source sequence: `{config.source_sequence}`
- Target sequence: `{config.target_sequence}`
- Fallback target: `{config.fallback_target_sequence}`
- Image size: `{config.image_size}`
- Context slices: `{config.context_slices}`
- Max subjects: `{config.max_subjects}`
- Epoch budget: `{config.epochs}`
- Batch size: `{config.batch_size}`

## Data split

- Train slices: **{summary['dataset_sizes']['train']}**
- Validation slices: **{summary['dataset_sizes']['val']}**
- Test slices: **{summary['dataset_sizes']['test']}**

## Test performance

{table}

## Interpretation

The key comparison is against the naive baselines. EndoVerse should improve MAE, SSIM, and PSNR over both raw source copying and linear intensity matching. When that happens, the model is learning a non-trivial cross-sequence mapping rather than a simple brightness transform.

The generated images should be interpreted as **research synthesis outputs**, not clinical reconstructions. The strongest expected behavior is preservation of broad pelvic structure and target-sequence contrast. Fine diagnostic structures remain the most difficult part of slice-level synthesis, especially when source and target acquisitions differ in geometry or slice spacing.

## What changed in v10

- Checkerboard-free upsampling decoder for cleaner images.
- MPS-stable loss functions and NaN-safe data loading.
- Representative, best-case, baseline, and error-map galleries.
- Clipped training plots for readability while preserving raw history CSV.
- GitHub-focused naming, comments, and report language.

## Limitations

- Generated images are research outputs, not patient-specific diagnostic replacements.
- The working subset is intentionally limited for MacBook feasibility.
- Slice-level modeling lacks full 3D volumetric consistency.
- MRI sequences can differ in acquisition geometry despite registration, making perfect pixel-wise synthesis unrealistic.

## Artifact paths

- Metrics CSV: `{summary['metrics_path']}`
- History CSV: `{summary['history_path']}`
- Model checkpoint: `{summary['best_model_path']}`
- Figures directory: `{summary['figures_dir']}`
"""
    out_path.write_text(text.strip() + "\n", encoding="utf-8")
