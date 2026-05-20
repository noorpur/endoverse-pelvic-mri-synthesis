# GitHub Polish Notes

Before publishing:

1. Keep lightweight outputs:
   - `figures/*.png`
   - `results/metrics.csv`
   - `analysis/experiment_report.md`

2. Do not commit large local artifacts:
   - `data/UT-EndoMRI.zip`
   - `data/UT-EndoMRI_extracted/`
   - `results/cache/`
   - `results/models/*.pt`

3. The `.gitignore` is configured to avoid committing raw data and checkpoints.

4. Best README claim:

   EndoVerse v10 improves T1FS-to-T2FS pelvic MRI slice synthesis over identity and intensity-matching baselines on UT-EndoMRI, while exposing remaining limits in fine-structure preservation.
