# H-DrugNet

Source release for the corrected H-DrugNet revision implementation: molecular graph encoding, per-drug contextual attention, masked differentiable pooling, explicit supervision masks, and warm/cold evaluation.

## Layout

- `src/hdrugnet/`: model, DiffPool, molecular features, splitting, losses and metrics.
- `scripts/train.py`: fixed model and pooling/depth controls; training, validation selection, test evaluation and profiling.
- `scripts/train_table5.py`, `table5_models.py`: component, input, pretrained-encoder and cluster-count controls.
- `scripts/run_suite.py`, `run_table5.py`: GPU scheduling and checkpoint recovery.
- `scripts/analyze_checkpoint.py`, `postprocess_revision.py`, `update_kde_figure.py`: representation, cluster, PU, chemical-similarity and descriptive KDE analyses.
- `configs/`: fixed settings and experiment registries.
- `tests/`: correctness and orchestration checks.
- `reference_results/table5/`: completed ten-fold reference statistics and plot.
- `docs/`: packaging provenance and experiment definitions.

## Environment

Tested with Python 3.10.13, PyTorch 2.2.1 + CUDA 11.8 and PyG 2.8.1. The full tested versions are in `requirements.txt`. Use a CUDA-capable Linux host for formal runs. Install the matching CUDA PyTorch wheel first:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.2.1+cu118' --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

Pinned versions describe the validated runtime; installing from a fresh external package index was not tested as part of packaging. If a pinned wheel is unavailable, use the validated environment or record and validate a compatible replacement rather than silently claiming exact reproduction.

## Data

Data are **not bundled**. Prepare a data root with this structure:

```text
datasets/
  data/
    raw_frequency_750.mat
    mask_mat_750.mat
    blind_mask_mat_750.mat
    drug_SMILES_750.csv
    side_effect_label_750.mat
```

The frequency matrix has shape 750 x 994, with values 0–5. Zero denotes an unobserved entry, not a clinically verified negative. MAT keys and molecular ordering must match the supplied dataset. `datasets/expected_files.json` contains the expected SHA256 and sizes. No download link is asserted for files whose redistribution route has not been verified.

Either use `datasets/` or point to an existing authorized dataset root (the parent of `data/`):

```bash
export HDRUGNET_DATA_ROOT='/path/to/dataset_root'
python scripts/verify_data.py
```

## Smoke run and single-fold training

Run from the repository root with the environment activated. Choose a fresh output folder; smoke results are marked separately and are not scientific experiment results.

```bash
PYTHONPATH=src python scripts/train.py --legacy "${HDRUGNET_DATA_ROOT:-datasets}" --scene warm --fold 0 --device cuda:0 --epochs 1 --smoke-batches 1 --output experiments/smoke_main
```

Formal fixed configuration, with validation-only checkpoint selection:

```bash
PYTHONPATH=src python scripts/train.py --config configs/experiments/main.json --legacy "${HDRUGNET_DATA_ROOT:-datasets}" --scene warm --fold 0 --device cuda:0 --output experiments/main_warm_fold0
```

Add `--resume` to the same command to restore `last.pt`. Resumption checks configuration, data and source hashes. Historical outputs from a different trainer must not be relabeled as corrected results. Saved outputs include selected and last checkpoints, epoch logs, masks, environment/provenance, predictions and metrics. CUDA hardware/library differences may affect numerical reproducibility.

## Full suite and Table 5

A fresh release contains no checkpoints or experiment outputs. First generate the corrected main warm/cold runs and pooling controls:

```bash
bash scripts/run_revision.sh --stage all --gpus 0,1,2,3
```

Then run the Table 5 suite:

```bash
bash scripts/platform_table5.sh --stage all --gpus 0,1,2,3
```

For two allocated GPUs use `--gpus 0,1`. Submit one coordinator per output directory; do not submit duplicate commands to share the same output. Each worker runs one fold job per GPU. Keep the default `experiments/revision_suite` output layout: Table 5 reuses the ten warm main and alpha=0 results there, and the pretrained controls require the same-fold main `best.pt`. A source-only fresh checkout therefore needs these prerequisite runs even though the original working project already completed them.

Table 5 performs 70 new fold runs and reuses 20 existing folds. Completed runs are skipped, interrupted runs resume from `last.pt`, and final outputs appear in `experiments/table5_ablation/summary/`. The `--stage pilot` option runs only fold 0 of the seven new settings. `--stage summarize` only regenerates statistics and figures from existing outputs.

Use the default environment location `.venv` for shell wrappers, or set `HDRUGNET_PYTHON=/absolute/path/to/python`. Formal jobs use validation observed-pair RMSE, seed 20261125 and the checked-in fixed configs; no test-driven hyperparameter selection is intended. Across-fold mean/SD and descriptive intervals are provided. Paired tests are exploratory because CV fitting sets overlap.

## Interpretation and figures

The reference exports contain measured results, not placeholders. The full C=32 configuration does not lead this ablation table: removing the structural branch has the best means on seven metrics; C=64 has the lowest mean RMSE. Mean rankings alone do not establish statistical significance. The frozen/fine-tuned encoder pair shares additional same-fold supervised pretraining and must not be described as an equal-cost from-scratch comparison. Disabling CAM with alpha=0 removes its prediction contribution but does not physically remove its computation.

Descriptive KDE curves use observed frequency levels 1–5. A density plot does not establish usable classification thresholds. External figure audits are optional via `HDRUGNET_FIGURE_QA=/path/to/audit/scripts`; otherwise inspect exported figures manually. Absence of external QA must not be reported as an audit pass.

## Attribution and release scope

The implementation derives from supplied A3Net/DiffPool code and the historical molecular feature converter. Engineering corrections and renaming are not claims of new methodological components. See `docs/PACKAGING_NOTES.md`. No blanket open-source license is assigned in this package; confirm authorship, upstream terms and data redistribution rights before a public release.

This folder contains source and reference summaries only. It does not include datasets, trained weights, private review correspondence or the original experimental archive.
