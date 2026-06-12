# Wall Surface Anomaly Detection

This project trains a PatchCore anomaly detector for wall surface inspection. It learns from normal wall photos, scores new photos for unusual surface changes, and displays heatmaps that highlight likely defect regions.

## Quick Start

1. Install PyTorch:
   `pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118`
2. Install project dependencies:
   `pip install -r requirements.txt`
3. Take photos and place them in the correct dataset folders.
4. Run the setup checker:
   `python setup_check.py`
5. Train the model:
   `python train.py`

## PyTorch Installation

```powershell
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
```

## Folder Structure

```text
C:\wall_anomaly\
|-- dataset\
|   |-- wall\
|       |-- train\
|       |   |-- good\
|       |-- test\
|       |   |-- good\
|       |   |-- defect\
|       |-- ground_truth\
|           |-- defect\
|-- results\
|   |-- images\
|   |-- checkpoints\
|   |-- metrics\
|-- train.py
|-- detect.py
|-- evaluate.py
|-- benchmark.py
|-- setup_check.py
|-- requirements.txt
|-- README.md
|-- config.yaml
```

## Scripts

| Script | What it does | How to run |
| --- | --- | --- |
| `setup_check.py` | Checks Python, dependencies, CUDA, folders, and image counts | `python setup_check.py` |
| `train.py` | Trains PatchCore, evaluates the test set, saves metrics and checkpoint | `python train.py` |
| `detect.py` | Runs inference on one image and displays a heatmap | `python detect.py --image path\to\photo.jpg` |
| `evaluate.py` | Evaluates all test images and saves CSV reports and plots | `python evaluate.py` |
| `benchmark.py` | Runs backbone and image-size ablation experiments | `python benchmark.py` |

## Configuration

All tunable parameters are in `config.yaml`. Important values include `dataset.image_size`, `dataset.train_batch_size`, `model.backbone`, `model.layers`, `model.coreset_sampling_ratio`, `model.num_neighbors`, `training.accelerator`, `output.checkpoint_path`, and `output.image_save_path`.

## Understanding Results

AUROC measures how well anomaly scores separate normal and defect images across thresholds; higher is better, with 1.0 being perfect. F1 balances precision and recall at the selected threshold. In heatmaps, cooler colors indicate lower anomaly evidence and warmer colors indicate stronger anomaly evidence; red/yellow regions are the areas the model considers most unusual.

## Troubleshooting

| Problem | Likely cause | Fix |
| --- | --- | --- |
| `torch.cuda.is_available()` is false | CPU-only PyTorch is installed | Reinstall PyTorch with the CUDA 11.8 command above |
| `ModuleNotFoundError: anomalib` | Dependencies are missing | Run `pip install -r requirements.txt` |
| `Model checkpoint not found` | Detection was run before training | Run `python train.py` first |
| Setup check says too few images | Dataset folders are empty or underfilled | Add at least 30 train normal images and 5 defect test images |
| Training runs very slowly | GPU fallback to CPU occurred | Check NVIDIA driver, CUDA-capable PyTorch install, and README PyTorch command |
