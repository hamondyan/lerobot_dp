# datasets_preprocess

## Purpose
- This directory contains offline preprocessing scripts that convert raw datasets into the processed format expected by CUT3R dataset loaders.
- These scripts are for data preparation, not for runtime training or inference.
- `docs/preprocess.md` is the authoritative catalog for dataset-specific commands, extra downloads, and licensing notes.

## Start Here
- `docs/preprocess.md`: which datasets are supported, which extra files must be downloaded, and which commands to run.
- `preprocess_<dataset>.py`: the main conversion scripts for each dataset family.
- `generate_set_arkitscenes.py`, `generate_set_scannet.py`, and `generate_set_scannetpp.py`: second-stage indexing scripts for datasets that need generated sequence lists.
- `path_to_root.py`: small helper that lets these scripts import project modules from the repository root.

## Key Files
- `preprocess_*.py`: the primary one-off conversion entrypoints; start from the dataset closest to the one you care about.
- `generate_set_*.py`: build training / evaluation split files after raw conversion for selected datasets.
- `merge_dl3dv.py`: merges or post-processes DL3DV artifacts after extraction.
- `custom_convert2TUM.py`: format conversion helper for TUM-style outputs.
- `read_write_model.py`: COLMAP model IO helpers used by scripts that rely on COLMAP geometry.

## Subdirectories
- `utils/`: small shared helpers such as cropping and parallel utilities used during preprocessing.

## Common Edit Tasks
- If you want to support a new raw dataset, copy the closest existing `preprocess_*.py` and then register the processed dataset separately under `src/dust3r/datasets/`.
- If you want to change file naming, filtering, or metadata extraction for a dataset, edit that dataset's `preprocess_*.py` and check whether a matching `generate_set_*.py` also needs updates.
- If you want to troubleshoot COLMAP-based artifacts, inspect `read_write_model.py` and the dataset script that calls it.
- If you want to verify processed paths used in training, compare the output directory you generate here with the `ROOT=` paths inside `config/*.yaml`.

## Gotchas
- The docs estimate roughly 25 TB of total storage for the full processed data recipe. These scripts are expensive to run and usually fail late if paths are wrong.
- Several datasets need extra precomputed pairs, overlap files, or invalid-file lists that are documented in `docs/preprocess.md` but are not stored in this directory.
- Not every dataset follows the same two-step flow. Some need only one `preprocess_*.py`, while others also need `generate_set_*.py` or extra merge steps.
- Processed data layout is part of the training contract. A mismatch between output directories here and dataset `ROOT=` paths in the configs will surface later during training.
