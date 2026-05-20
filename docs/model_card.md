# Model Card

## Model

EndoVerse v5 shared latent world model.

## Input

A cropped 2.5D stack of source-sequence pelvic MRI slices.

## Output

A generated target-sequence MRI center slice.

## Architecture

- convolutional encoder,
- latent transformer blocks,
- modality embeddings,
- skip-connected decoder,
- cycle reconstruction branch.

## Training objective

- source reconstruction loss,
- target translation L1 loss,
- cycle consistency,
- soft SSIM loss,
- Sobel edge loss,
- optional mask-weighted emphasis.

## Intended use

Research-grade cross-sequence generation and representation analysis for pelvic MRI.

## Not intended for

Clinical diagnosis, replacing acquired MRI, or patient-specific medical decision-making.
