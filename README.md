# GW Lensing Pair Classifier

This repository organizes the data-generation, 1D pairwise classification, ablation, and SEMD baseline code used for strongly lensed gravitational-wave (GW) pair prescreening experiments.

The current repository is structured for **reproducibility and APJS-style code release**. It keeps the original scripts under `legacy/` and provides a cleaner package-style interface under `src/gw_lens_classifier/`.

## What is included

```text
.
├── configs/                    # YAML configs for ET/LIGO, SIS/PM, PI-ResNet and SEMD
├── scripts/                    # User-facing entry scripts
├── src/gw_lens_classifier/     # Refactored package code
│   ├── data.py                 # 1D pair dataset and augmentation
│   ├── models/pi_resnet.py     # PI-ResNet / ablation model
│   ├── training/train_classifier.py
│   ├── semd/                   # SEMD image baseline modules
│   └── utils/config.py
├── legacy/                     # Original uploaded scripts, preserved for traceability
├── docs/                       # Chinese GitHub upload and reproducibility notes
├── requirements.txt
├── environment.yml
└── CITATION.cff
```

## Recommended data layout

Large `.npy`, `.csv`, model checkpoints, and generated image datasets should **not** be committed to GitHub. Keep them locally or publish them through Zenodo/OSF/Google Drive, then cite the permanent dataset DOI or URL in the paper and README.

Recommended local layout:

```text
data/
├── ET/
│   ├── PM_data/
│   │   ├── PM_data_strain_1.npy
│   │   ├── PM_data_strain_2.npy
│   │   ├── PM_h_strain_1.npy
│   │   ├── PM_h_strain_2.npy
│   │   └── ...
│   ├── SIS_data/
│   │   ├── SIS_data_strain_1.npy
│   │   ├── SIS_data_strain_2.npy
│   │   └── ...
│   └── Unlensed_data/
│       └── unlensed_data_strain.npy
└── LIGO/
    ├── PM_data/
    ├── SIS_data/
    └── Unlensed_data/
```

## Installation

Using conda is recommended because GW packages may have compiled dependencies.

```bash
conda env create -f environment.yml
conda activate gw-lensing-pair-classifier
pip install -e .
```

A minimal pip installation is also possible:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 1D PI-ResNet training

Example: ET + SIS + noisy strain:

```bash
python scripts/train_classifier.py --config configs/classifier_et_sis_noisy.yaml
```

Example: LIGO + PM + noisy strain:

```bash
python scripts/train_classifier.py --config configs/classifier_ligo_pm_noisy.yaml
```

Ablation examples:

```bash
# Remove SE blocks
python scripts/train_classifier.py --config configs/classifier_et_sis_noisy.yaml model.use_se=false

# Remove Physics-Fusion and use plain concatenation
python scripts/train_classifier.py --config configs/classifier_et_sis_noisy.yaml model.use_physics_fusion=false

# Use Snake activation for ablation. The recommended default is ReLU.
python scripts/train_classifier.py --config configs/classifier_et_sis_noisy.yaml model.use_snake=true
```

The default model uses ReLU, SE blocks, and Physics-Fusion. Snake is retained only as an ablation option.

## Legacy data generation

The original ET/LIGO data generation scripts are preserved in `legacy/data_generation/`. They are long, notebook-derived scripts with hard-coded paths in the original version. To run them with a new output directory, use the wrapper:

```bash
python scripts/run_legacy_generation.py \
  --script legacy/data_generation/ET_SIS_GW_events.py \
  --output-dir data/ET/SIS_data \
  --tmp-dir tmp
```

For APJS submission, this keeps the exact historical generation logic while allowing the output path to be configured.

## SEMD baseline

SEMD is an image/time-frequency baseline model. The uploaded SEMD code did not include the referenced `dataset.py`; this repository supplies a compatible implementation in `src/gw_lens_classifier/semd/dataset.py`.

Train SEMD with pre-generated images:

```bash
python scripts/train_semd.py --config configs/semd_ligo_pm_noisy.yaml
```

The expected image layout is:

```text
data/LIGO/dataset_images_PM_noisy_cqt/
├── lensed/
│   ├── pos_000000.png
│   └── ...
└── unlensed/
    ├── neg_000000.png
    └── ...
```

A lightweight preprocessing helper is provided:

```bash
python scripts/preprocess_for_semd.py --config configs/semd_ligo_pm_noisy.yaml
```

This helper creates two-panel time-frequency images from paired 1D strain arrays. If your original SEMD preprocessing differs, place the exact original preprocessing script under `legacy/semd_baseline/` and document it in this README.

## Suggested citation text

If this repository supports a paper submission, update `CITATION.cff` and add the final DOI after publication. For data that are too large for GitHub, archive the generated datasets separately and cite the dataset DOI.

## Notes for reviewers

- `legacy/` preserves the exact original scripts used during development.
- `src/` provides a cleaner, configurable training interface.
- Large generated arrays and model checkpoints are excluded by `.gitignore`.
- Random seeds and dataset split ratios are specified in YAML configs.
