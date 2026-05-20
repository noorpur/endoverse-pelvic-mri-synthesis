# EndoVerse v10: Polished Pelvic MRI Synthesis on Apple Silicon

EndoVerse is a local-terminal generative imaging project for **cross-sequence pelvic MRI synthesis** using the public **UT-EndoMRI** dataset.

The project studies T1FS-to-T2FS pelvic MRI synthesis with a lightweight latent world model that can run on a MacBook M2/M3 through PyTorch MPS.

## Highlights

- Public real dataset: **UT-EndoMRI**, DOI `10.5281/zenodo.13749613`
- Apple Silicon / MPS support
- 2.5D neighboring-slice context
- D2-first subject selection
- geometry-safe foreground cropping
- checkerboard-free skip-connected latent transformer decoder
- SSIM-aware and Sobel edge-aware losses
- baseline comparisons against identity and linear intensity matching
- generated figures, metrics, checkpoint, and experiment report

## Quick start

```bash
cd ~/Downloads/EndoVerse_pelvic_mri_world_model_repo
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-mac.txt
pip install -e .
python run_endoverse_mac.py
```

The first run downloads the UT-EndoMRI dataset, which is large. Later runs reuse the downloaded zip and cached slice pairs.

## Expected outputs

```text
figures/
  training_curves.png
  translation_grid.png
  best_case_gallery.png
  baseline_comparison_grid.png
  error_map_grid.png
  latent_embedding_pca.png

results/
  metrics.csv
  history.csv
  predictions_test.csv
  experiment_summary.json
  models/best_model.pt

analysis/
  experiment_report.md
```

## What makes a good result?

The key result is whether `EndoVerse_v10` beats both baselines:

- `identity_source`
- `linear_intensity_matched_source`

The model should improve MAE, SSIM, and PSNR. Visual outputs should show better target-sequence contrast and broad anatomical layout than the naive baselines.

## Important scientific note

Generated images are research synthesis outputs, not diagnostic replacements for acquired MRI. The project is strongest when framed as a cross-sequence representation and synthesis benchmark, not as a clinical reconstruction system.
