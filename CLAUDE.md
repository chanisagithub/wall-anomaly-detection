# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PatchCore anomaly detector for wall surface inspection, built on Anomalib. Trains on normal wall photos only, scores test photos, and renders anomaly heatmaps. Flat layout: five standalone Python scripts at the root, no package structure, no tests, no linter, not a git repository.

## Environment — IMPORTANT

There are three venvs at the root. Only `.venv310` works; `.venv` and `venv` are broken (their base interpreter no longer exists). Run everything with:

```powershell
& ".venv310\Scripts\python.exe" <script>
```

The project targets Python 3.12 / torch 2.11+cu128 / anomalib 2.5.0, which is what `.venv310` contains and what README.md, requirements.txt, and setup_check.py now document (despite the venv's misleading "310" name). Notes:

- The compatibility shims at the top of `train.py` (`apply_torchvision_v2_compatibility`, `apply_anomalib_windows_workspace_compatibility`) were written for anomalib 1.1.0 / torchvision 0.15. They are defensively `hasattr`-guarded so they no-op on the current versions and are kept for safety.
- In anomalib 2.x, resize + ImageNet normalization happen **inside the model** via its PreProcessor (applied in `forward`). `train.py` passes a pre-processor built from `dataset.image_size`, and it is saved into the checkpoint. `detect.py`/`evaluate.py` must therefore feed raw 0-1 tensors — adding manual normalization double-normalizes and makes every patch look anomalous.
- `wall_anomaly_kaggle.ipynb` still pins the old anomalib 1.1.0 stack and is unmaintained relative to the scripts.

The machine may not have a working CUDA GPU — prior training ran on CPU (`select_runtime` falls back automatically with a warning).

## Commands

```powershell
& ".venv310\Scripts\python.exe" setup_check.py                      # env + dataset sanity checks (run from project root — uses cwd)
& ".venv310\Scripts\python.exe" train.py                            # train PatchCore, evaluate, save checkpoint + metrics
& ".venv310\Scripts\python.exe" detect.py --image path\to\img.jpg --save   # single-image inference + heatmap
& ".venv310\Scripts\python.exe" evaluate.py                         # full test-set eval: CSV + ROC/PR/histogram plots
& ".venv310\Scripts\python.exe" benchmark.py                        # backbone/image-size ablations (EXPERIMENTS list at top of file)
```

Order matters: `detect.py`, `evaluate.py`, and `benchmark.py` require the checkpoint that `train.py` produces at `results/checkpoints/model.ckpt`.

## Architecture

- **`config.yaml` is the single source of truth.** Every script loads it from its own directory and resolves relative paths against `project.root`, which is a **hardcoded absolute path** (`E:/Akash/Testing Model/wall_anomaly`) — it must be updated if the project moves.
- **Helpers are duplicated, not shared.** `cfg_get`, `load_config`, `resolve_project_path`, `extract_prediction`, and `metric_from_results` are copy-pasted across the scripts with no common module. A change to one usually needs to be mirrored in the others.
- **Heavy imports are deferred** (`import torch` inside functions) so config errors surface fast; keep that pattern.
- **Data flow:** Anomalib `Folder` datamodule over `dataset/wall/` (`train/good`, `test/good`, `test/defect`, optional masks in `ground_truth/defect`). Validation is split from test (`ValSplitMode.FROM_TEST`). `train.py`'s `apply_dataset_limits` monkey-patches `datamodule._setup` to cap sample counts per `dataset.max_train_images` / `dataset.max_eval_images_per_class` (PatchCore stores patch features in memory, so train-set size bounds GPU/RAM use).
- **Inference path** (`detect.py` / `evaluate.py`): bypasses the datamodule — manual PIL resize + ImageNet normalization, `Patchcore.load_from_checkpoint`, then `extract_prediction` handles dict/object/tuple output variants across Anomalib versions. Verdicts use a fixed 0.5 threshold on `pred_score`.
- **Outputs** go under `results/`: `checkpoints/model.ckpt` (copied from Lightning's `last.ckpt`), `metrics/*.csv` + plots, `images/` heatmaps.
- **`wall_anomaly_kaggle.ipynb`** is a self-contained Kaggle port of the same pipeline (its own config cell, `/kaggle/input` paths); it shares no code with the scripts and pins the old anomalib 1.1.0.

## Repo-Specific Gotchas

- Recursive file searches from the project root time out: `dataset/`, `results/`, and the three venvs contain huge file counts. Always scope Glob/Grep to specific files or shallow paths.
- `setup_check.py` resolves the dataset via `Path.cwd()`, not the script location — run it from the project root.
