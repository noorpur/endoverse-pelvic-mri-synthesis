# EndoVerse v10: Pelvic MRI Cross-Sequence Synthesis Report

## Project summary

EndoVerse v10 is a personal research project for **T1FS → T2FS pelvic MRI synthesis** using the public **UT-EndoMRI** dataset. The goal is to test whether a compact latent world model can learn a non-trivial mapping between pelvic MRI sequences while remaining reproducible on accessible hardware.

The project is not framed as a clinical replacement for acquired MRI. It is framed as a cross-sequence synthesis and representation-learning experiment: source MRI slices are translated into target-sequence style, compared against simple baselines, and evaluated using image similarity metrics and visual error analysis.

The final model uses:

- 2.5D neighboring-slice context
- geometry-safe foreground cropping
- D2-first subject selection
- a checkerboard-free skip-connected decoder
- sequence-conditioned latent transformer blocks
- Charbonnier reconstruction loss
- SSIM-aware structure loss
- Sobel edge-aware loss
- cycle consistency
- subject-level train/validation/test splitting
- baseline comparisons against identity copying and linear intensity matching

## Dataset

The project uses the **UT-EndoMRI** dataset.

- Dataset: UTHealth Endometriosis MRI Dataset, also referred to here as UT-EndoMRI
- DOI: `10.5281/zenodo.13749613`
- Source: Zenodo
- Task used in this project: `T1FS → T2FS` pelvic MRI slice synthesis
- Fallback target sequence: `T2`, when needed

The dataset contains de-identified pelvic MRI scans and structural labels. Real MRI acquisitions are heterogeneous: source and target sequences can differ in slice count, in-plane resolution, acquisition geometry, and contrast. EndoVerse therefore includes a geometry-safe preprocessing pipeline that resizes source, target, and optional masks onto a common working canvas before cropping and caching paired slices.

## Final experiment configuration

| Setting | Value |
|---|---:|
| Source sequence | `T1FS` |
| Target sequence | `T2FS` |
| Fallback target | `T2` |
| Image size | `160 × 160` |
| Crop canvas | `192 × 192` |
| Context slices | `3` |
| Max subjects | `24` |
| Epoch budget | `100` |
| Batch size | `4` |
| Learning rate | `5e-5` |
| Early stopping patience | `20` |

## Data split

The final run used a subject-level split so that test slices came from held-out subjects rather than randomly mixed slices from the same subjects.

| Split | Slices |
|---|---:|
| Train | 497 |
| Validation | 186 |
| Test | 175 |

This is important because slice-level random splitting would overstate performance by allowing the model to see neighboring slices or anatomy from the same subjects during training.

## Method

### Preprocessing

The preprocessing stage downloads or reuses the UT-EndoMRI archive, selects usable subjects, extracts the needed NIfTI files, and builds a cached paired-slice dataset.

Key preprocessing decisions:

1. **D2-first subject selection**  
   The D2 subset is preferred because it is more standardized for this synthesis task.

2. **Geometry-safe resizing**  
   Source, target, and mask slices may have different in-plane sizes. Each slice is resized onto a shared working canvas before cropping.

3. **Foreground cropping**  
   Foreground-aware cropping reduces wasted background area and focuses training on anatomy.

4. **2.5D input context**  
   The model receives three neighboring source slices as channels. This gives limited through-plane context while keeping the model lightweight.

5. **NaN/Inf safety**  
   Clinical image exports can contain non-finite padding values. The pipeline sanitizes volumes and cached slices before training.

### Model architecture

EndoVerse v10 is a compact sequence-conditioned latent world model.

The architecture has four main parts:

1. **Convolutional encoder**  
   Encodes the 2.5D source context into a spatial latent representation.

2. **Latent transformer blocks**  
   Model global context in the compressed latent space.

3. **Sequence embeddings**  
   Source and target MRI sequence identities are embedded so that the same latent anatomy can be decoded into different sequence styles.

4. **Checkerboard-free skip decoder**  
   The final decoder uses nearest-neighbor upsampling followed by convolution instead of transposed convolution. This reduces visible checkerboard artifacts in generated images.

### Training objective

The training loss combines several terms:

| Loss component | Purpose |
|---|---|
| Source reconstruction | Keeps the latent representation anatomically grounded |
| Target translation loss | Directly supervises T1FS → T2FS synthesis |
| Cycle consistency | Encourages generated target images to preserve source anatomy |
| SSIM-aware loss | Rewards local structural similarity |
| Sobel edge loss | Encourages boundary and high-frequency structure preservation |
| Mask-weighting | Gives extra emphasis to labeled foreground regions when available |

The final implementation uses a stable Charbonnier-style reconstruction term rather than raw L1 loss. This made training less sensitive to outliers and occasional numerical instability.

## Development history

This repository contains the final v10 implementation. Earlier versions were used to identify failure modes and improve the final design.

### v1: Minimal baseline

The first prototype established the basic task:

- load a real women’s health imaging dataset
- create a simple source-to-target synthesis pipeline
- save metrics and figures
- verify that an end-to-end experiment could run

This version was useful as a proof of concept, but the outputs were visually weak and the model lacked enough structure-aware supervision.

### v2: Reproducible project structure

The next iteration reorganized the project into a reusable repository layout:

- `src/endoverse/`
- `notebooks/`
- `figures/`
- `results/`
- `analysis/`

This made the experiment easier to rerun and easier to publish.

### v3: Result and report generation

This version added automatic artifact generation:

- metrics CSV
- training history
- prediction summaries
- saved figures
- generated experiment report

The goal was to make the project inspectable after a run instead of relying only on notebook output.

### v4: Baseline comparisons

A key improvement was adding naive baselines:

- identity source copying
- linear intensity-matched source

This made the evaluation more meaningful. A synthesis model is only interesting if it beats these simple alternatives.

### v5: 2.5D context and stronger model capacity

The model was upgraded from a plain slice-level generator to a 2.5D system that uses neighboring slices as input channels. This gave the model limited through-plane context while keeping training lightweight.

### v6: Structure-aware loss design

The training objective was expanded beyond simple pixel loss. SSIM-aware and edge-aware terms were added to encourage local structure and boundary preservation.

This improved the scientific framing of the project because the target was no longer only low pixel error, but better structural similarity.

### v7: Geometry-safe preprocessing

Real MRI volumes exposed an important preprocessing failure: source and target sequences often had different in-plane sizes and depths.

This iteration added:

- shared working canvas resizing
- safe source/target/mask alignment before cropping
- shared-depth clipping
- foreground-aware cropping

This was one of the most important engineering changes because it made the project robust to real NIfTI geometry differences.

### v8: Subject-level splitting and D2-first selection

The split logic was tightened so that train, validation, and test sets are separated by subject. This reduces leakage compared with random slice-level splitting.

The subject selector was also changed to prefer the more standardized D2 subset for this particular cross-sequence synthesis task.

### v9: Numerical stability

This iteration addressed unstable training behavior caused by non-finite image values and sensitive loss terms.

Changes included:

- NaN/Inf-safe normalization
- safer SSIM denominator handling
- gradient clipping
- lower learning rate
- stable checkpoint saving

These changes made the experiment more reliable.

### v10: Polished synthesis model

The final version focused on visual quality and clean presentation.

Main changes:

- checkerboard-free upsampling decoder
- Charbonnier reconstruction loss
- more stable edge and SSIM weighting
- representative synthesis gallery
- best-case synthesis gallery
- baseline comparison gallery
- error-map gallery
- readable training curves
- GitHub-ready report and repository formatting

## Results

The final run completed successfully with early stopping after 40 epochs. The best validation loss was:

| Metric | Value |
|---|---:|
| Best validation total loss | 0.2393 |

### Test-set performance

| Method | MAE ↓ | SSIM ↑ | PSNR ↑ |
|---|---:|---:|---:|
| EndoVerse_v10 | **0.0784** | **0.4700** | **17.9628** |
| identity_source | 0.1738 | 0.2330 | 12.1770 |
| linear_intensity_matched_source | 0.1015 | 0.2894 | 16.9535 |

EndoVerse v10 outperformed both baselines on all three reported metrics.

The strongest comparison is against `linear_intensity_matched_source`. That baseline is more competitive than raw source copying because it matches the first-order intensity statistics of the target. EndoVerse still improves over it, which suggests that the model learns more than a simple brightness or contrast transformation.

## Visual analysis

### Baseline comparison

The baseline comparison grid shows five columns:

1. T1FS source
2. Linear intensity matched source
3. T2FS target
4. EndoVerse v10 synthesis
5. Absolute error

The linear matched baseline preserves source appearance and does not truly become target-like. EndoVerse v10 moves closer to the target sequence distribution and better captures broad T2FS-style contrast.

### Best-case synthesis gallery

The best-case gallery shows the strongest held-out examples. These examples demonstrate that the model can produce plausible target-style contrast and broad pelvic structure. The outputs are smoother than the acquired target images, but they are visually more target-like than either baseline.

### Representative synthesis grid

The representative grid is intentionally less cherry-picked. It shows that performance varies across anatomy, slice position, and acquisition geometry. This gives a more honest view of the model’s behavior than best-case examples alone.

### Error maps

The error maps show that mistakes concentrate around bright pelvic structures, boundaries, and high-contrast regions. This is expected for cross-sequence synthesis because fluid-sensitive structures and sharp local signal changes are difficult to infer from another sequence.

### Latent PCA

The latent PCA plot shows structure in the held-out latent representations. The separation suggests that the model’s latent space is sensitive to acquisition, slice structure, or subject-level differences. This is useful as a representation diagnostic, though the main evidence remains the test metrics and synthesis galleries.

## Interpretation

The final results support the following claim:

> EndoVerse v10 improves T1FS-to-T2FS pelvic MRI slice synthesis over identity and intensity-matching baselines on UT-EndoMRI, while preserving broad anatomy and target-sequence contrast.

The results do **not** support a claim of diagnostic-quality synthetic MRI. The generated images are still smoother than real MRI, and fine anatomical detail is not recovered perfectly.

A fair interpretation is that EndoVerse v10 is a strong research prototype for cross-sequence pelvic MRI synthesis. It demonstrates meaningful improvement over naive baselines and provides a foundation for stronger future work.

## Limitations

1. **Slice-level modeling**  
   The model operates on 2.5D slices, not full 3D volumes. This limits volumetric consistency.

2. **Acquisition mismatch**  
   T1FS and T2FS scans may differ in slice count, spacing, orientation, and in-plane resolution. Perfect pixel-wise synthesis is therefore unrealistic.

3. **Small working subset**  
   The working subset is intentionally limited so the experiment remains reproducible on accessible hardware. Larger-scale training would likely improve robustness.

4. **Smooth predictions**  
   Generated images preserve broad structure better than fine detail. Fine diagnostic features remain challenging.

5. **Research-only outputs**  
   The synthetic images are not intended for clinical decision-making.

## Future work

The most promising next steps are:

- train on a larger subject set using stronger hardware
- move from 2.5D to full 3D or hybrid 2.5D/3D modeling
- add stronger registration and quality control
- compare against diffusion-based or latent diffusion synthesis models
- evaluate subject-level generalization more deeply
- add segmentation-aware metrics if labels are available
- add uncertainty maps to identify unreliable synthetic regions
- train bidirectional sequence translation models
- test more pelvic MRI sequence pairs

## Reproducibility

The project writes all major outputs to disk:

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

analysis/
  experiment_report.md
