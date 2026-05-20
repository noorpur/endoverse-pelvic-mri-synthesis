# EndoVerse v8 Experiment Protocol

1. Resolve the repository root in Kaggle.
2. Confirm the active GPU.
3. Download or reuse UT-EndoMRI from Zenodo.
4. Select a D2-first working subset.
5. Build geometry-safe cropped 2.5D paired slices.
6. Split by subject into train / validation / test.
7. Train the skip-connected latent transformer world model.
8. Select the best checkpoint by validation loss.
9. Evaluate held-out test slices using MAE, SSIM, and PSNR.
10. Compare EndoVerse v8 against raw source and linear intensity-matched source baselines.
11. Save figures, tables, predictions, checkpoint, summary JSON, and generated analysis.
