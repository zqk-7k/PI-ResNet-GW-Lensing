# Reproducibility notes

## Original code provenance

The repository is based on four groups of scripts:

1. ET/LIGO data generation for PM, SIS, and unlensed signals.
2. ET 1D pairwise classifier training and ablation scripts.
3. LIGO 1D pairwise classifier training and ablation scripts.
4. SEMD baseline model scripts.

## Important implementation choices

- The 1D pairwise classifier uses two input channels corresponding to two candidate events.
- The default fusion is `concat(f1 * f2, abs(f1 - f2))`.
- ReLU is used as the default activation in the cleaned implementation.
- Snake activation is retained as an ablation option only.
- SE blocks are retained by default and can be removed with `model.use_se=false`.
- The validation and test pairs are fixed using the config seed.

## Data storage

Do not store generated GW arrays in GitHub. Store scripts and configs in GitHub; store large `.npy` files in an external archive.
