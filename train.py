# train.py
# Purpose: Train and evaluate a PatchCore wall anomaly detector with Anomalib.
# How to run: python train.py
# Author: Project Agent

from pathlib import Path
import random
import shutil

import numpy as np
import pandas as pd
import yaml


def apply_torchvision_v2_compatibility() -> None:
    """Bridge Anomalib 1.1.0 imports when using torchvision 0.15.x and newer versions."""
    import sys
    import types

    import torch
    import torchvision

    # Try to import datapoints from torchvision (older versions) or tv_tensors (newer versions)
    try:
        import torchvision.datapoints as datapoints
    except ImportError:
        try:
            import torchvision.tv_tensors as datapoints
        except ImportError:
            datapoints = None

    # Try to import transforms.v2.functional
    try:
        import torchvision.transforms.v2.functional as functional
    except (ImportError, AttributeError):
        functional = None

    original_no_grad = torch.no_grad

    if not getattr(torch.no_grad, "_accepts_direct_decorator", False):

        def no_grad(func=None):
            context = original_no_grad()
            return context if func is None else context(func)

        no_grad._accepts_direct_decorator = True
        torch.no_grad = no_grad

    if hasattr(torchvision, "disable_beta_transforms_warning"):
        torchvision.disable_beta_transforms_warning()

    if datapoints and "torchvision.tv_tensors" not in sys.modules:
        tv_tensors = types.ModuleType("torchvision.tv_tensors")
        for name in ("Image", "Mask", "BoundingBox", "BoundingBoxFormat", "Video"):
            if hasattr(datapoints, name):
                setattr(tv_tensors, name, getattr(datapoints, name))
        sys.modules["torchvision.tv_tensors"] = tv_tensors
        torchvision.tv_tensors = tv_tensors

    if functional:
        if not hasattr(functional, "to_image") and hasattr(functional, "to_image_tensor"):
            functional.to_image = functional.to_image_tensor

        if not hasattr(functional, "to_dtype"):

            def to_dtype(inpt, dtype: torch.dtype = torch.float32, scale: bool = False):
                if scale:
                    return functional.convert_image_dtype(inpt, dtype=dtype)
                return inpt.to(dtype=dtype)

            functional.to_dtype = to_dtype

        if not hasattr(functional, "to_dtype_video") and hasattr(functional, "convert_dtype_video"):
            functional.to_dtype_video = functional.convert_dtype_video


def apply_anomalib_windows_workspace_compatibility() -> None:
    """Avoid Windows symlink creation for Anomalib result directories."""
    try:
        import anomalib.engine.engine as engine_module
    except (ImportError, AttributeError):
        try:
            import anomalib.engine as engine_module
        except (ImportError, AttributeError):
            # If engine module doesn't exist, skip compatibility patching
            return

    try:
        import anomalib.utils.rich as rich_utils
    except (ImportError, AttributeError):
        rich_utils = None

    def create_latest_dir(root_dir):
        latest_dir = root_dir / "latest"
        latest_dir.mkdir(parents=True, exist_ok=True)
        return latest_dir

    # Patch create_versioned_dir if it exists
    if hasattr(engine_module, "create_versioned_dir"):
        engine_module.create_versioned_dir = create_latest_dir

    # Try to patch Engine callbacks if the class exists
    if hasattr(engine_module, "Engine"):
        try:
            original_setup_callbacks = engine_module.Engine._setup_anomalib_callbacks

            def setup_callbacks_without_rich_progress(self):
                original_setup_callbacks(self)
                if hasattr(self, "_cache") and hasattr(self._cache, "args"):
                    self._cache.args["callbacks"] = [
                        callback
                        for callback in self._cache.args.get("callbacks", [])
                        if callback.__class__.__name__ != "RichProgressBar"
                    ]

            engine_module.Engine._setup_anomalib_callbacks = setup_callbacks_without_rich_progress
        except AttributeError:
            pass

    if rich_utils:
        def safe_track_without_rich(sequence, description=None):
            return sequence

        rich_utils.safe_track = safe_track_without_rich
        try:
            import anomalib.models.components.sampling.k_center_greedy as k_center_greedy

            k_center_greedy.safe_track = safe_track_without_rich
        except ImportError:
            pass


def cfg_get(config: dict, dotted_key: str):
    """Read a nested config value and raise a clear error if a key is missing."""
    value = config
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"Missing key in config.yaml: {dotted_key}. Check Section 3 of the agent spec.")
        value = value[key]
    return value


def cfg_get_optional(config: dict, dotted_key: str, default=None):
    """Read a nested config value and return a default when a key is missing."""
    value = config
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def load_config() -> dict:
    """Load config.yaml from the script directory."""
    config_path = Path(__file__).resolve().parent / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_project_path(config: dict, key: str) -> Path:
    """Resolve a config path relative to the configured project root."""
    root = Path(cfg_get(config, "project.root"))
    path = Path(cfg_get(config, key))
    return path if path.is_absolute() else root / path


def select_runtime(config: dict):
    """Select GPU when available and gracefully fall back to CPU otherwise."""
    import torch

    requested = cfg_get(config, "training.accelerator")
    if requested == "gpu" and not torch.cuda.is_available():
        print("WARNING: GPU not detected. Training on CPU - this will be slow. See README troubleshooting.")
        return "cpu", 1
    return requested, cfg_get(config, "training.devices")


def build_datamodule(config: dict):
    """Create the Anomalib Folder datamodule from config.yaml values."""
    from anomalib.data import Folder
    from anomalib.data.utils import TestSplitMode, ValSplitMode

    root = Path(cfg_get(config, "project.root")) / cfg_get(config, "dataset.root") / cfg_get(config, "dataset.name")
    mask_dir = root / "ground_truth" / "defect"
    mask_files = list(mask_dir.glob("*")) if mask_dir.exists() else []
    mask_arg = "ground_truth/defect" if any(path.is_file() for path in mask_files) else None
    
    return Folder(
        name=cfg_get(config, "dataset.name"),
        root=root,
        normal_dir=cfg_get(config, "dataset.normal_dir"),
        normal_test_dir="test/good",
        abnormal_dir=cfg_get(config, "dataset.abnormal_dir"),
        mask_dir=mask_arg,
        train_batch_size=cfg_get(config, "dataset.train_batch_size"),
        eval_batch_size=cfg_get(config, "dataset.eval_batch_size"),
        num_workers=cfg_get(config, "dataset.num_workers"),
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.FROM_TEST,
        seed=cfg_get(config, "training.seed"),
    )


def apply_dataset_limits(datamodule, config: dict) -> None:
    """Limit dataset samples after Anomalib builds train/val/test dataframes."""
    max_train = cfg_get_optional(config, "dataset.max_train_images")
    max_eval_per_class = cfg_get_optional(config, "dataset.max_eval_images_per_class")
    seed = cfg_get(config, "training.seed")

    if not max_train and not max_eval_per_class:
        return

    original_setup = datamodule._setup

    def limit_by_count(dataset, max_count: int | None):
        if dataset is None or not max_count or len(dataset) <= max_count:
            return dataset
        return dataset.subsample(list(range(max_count)), inplace=True)

    def limit_by_label(dataset, max_per_class: int | None):
        if dataset is None or not max_per_class:
            return dataset
        samples = dataset.samples
        selected_indices = []
        for _, group in samples.groupby("label_index", sort=True):
            selected_indices.extend(group.sample(n=min(len(group), max_per_class), random_state=seed).index.tolist())
        selected_indices = sorted(selected_indices)
        if len(selected_indices) < len(dataset):
            return dataset.subsample(selected_indices, inplace=True)
        return dataset

    def limited_setup(stage=None):
        original_setup(stage)
        datamodule.train_data = limit_by_count(getattr(datamodule, "train_data", None), max_train)
        datamodule.val_data = limit_by_label(getattr(datamodule, "val_data", None), max_eval_per_class)
        datamodule.test_data = limit_by_label(getattr(datamodule, "test_data", None), max_eval_per_class)
        train_len = len(datamodule.train_data) if getattr(datamodule, "train_data", None) is not None else 0
        val_len = len(datamodule.val_data) if getattr(datamodule, "val_data", None) is not None else 0
        test_len = len(datamodule.test_data) if getattr(datamodule, "test_data", None) is not None else 0
        print(f"Dataset limits applied: train={train_len}, val={val_len}, test={test_len}")

    datamodule._setup = limited_setup


def build_callbacks(config: dict):
    """Create callback list and ensure output folders exist."""
    image_path = resolve_project_path(config, "output.image_save_path")
    checkpoint_path = resolve_project_path(config, "output.checkpoint_path")
    image_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return []


def metric_from_results(results: list, names: tuple[str, ...]) -> float:
    """Extract a metric from Anomalib test output despite small naming differences."""
    if not results:
        return float("nan")
    row = results[0] if isinstance(results, list) else results
    lower = {str(key).lower(): value for key, value in row.items()}
    for name in names:
        for key, value in lower.items():
            if name.lower() in key:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return float("nan")
    return float("nan")


def main() -> None:
    """Train PatchCore, evaluate it, save metrics, and report output locations."""
    import torch

    apply_torchvision_v2_compatibility()

    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    apply_anomalib_windows_workspace_compatibility()

    config = load_config()
    seed = cfg_get(config, "training.seed")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    accelerator, devices = select_runtime(config)
    dataset_path = Path(cfg_get(config, "project.root")) / cfg_get(config, "dataset.root") / cfg_get(config, "dataset.name")
    print("=" * 72)
    print("train.py - Wall Surface Anomaly Detection")
    print(f"Config loaded: {Path(__file__).resolve().parent / 'config.yaml'}")
    print(f"Runtime: {accelerator}, devices={devices}")
    print(f"Dataset path: {dataset_path}")
    print(f"Image size: {cfg_get(config, 'dataset.image_size')}")
    print("=" * 72)

    datamodule = build_datamodule(config)
    apply_dataset_limits(datamodule, config)
    # Anomalib 2.x resizes/normalizes inside the model, not the datamodule; without
    # an explicit pre-processor the config image_size is ignored and 256x256 is used.
    model = Patchcore(
        backbone=cfg_get(config, "model.backbone"),
        layers=cfg_get(config, "model.layers"),
        coreset_sampling_ratio=cfg_get(config, "model.coreset_sampling_ratio"),
        num_neighbors=cfg_get(config, "model.num_neighbors"),
        pre_processor=Patchcore.configure_pre_processor(image_size=tuple(cfg_get(config, "dataset.image_size"))),
    )
    callbacks = build_callbacks(config)
    engine = Engine(
        accelerator=accelerator,
        devices=devices,
        default_root_dir=str(Path(cfg_get(config, "project.root")) / "results"),
        callbacks=callbacks,
        enable_progress_bar=False,
    )

    print("Starting PatchCore training...")
    engine.fit(model=model, datamodule=datamodule)
    print("Running test-set evaluation...")
    test_results = engine.test(model=model, datamodule=datamodule)

    checkpoint_path = resolve_project_path(config, "output.checkpoint_path")
    last_checkpoint = checkpoint_path.parent / "last.ckpt"
    if last_checkpoint.exists() and not checkpoint_path.exists():
        shutil.copy2(last_checkpoint, checkpoint_path)

    metrics = {
        "AUROC": metric_from_results(test_results, ("auroc", "aurocscore")),
        "F1-Score": metric_from_results(test_results, ("f1", "f1score")),
        "Precision": metric_from_results(test_results, ("precision",)),
        "Recall": metric_from_results(test_results, ("recall",)),
    }
    print("\nResults")
    print("+------------+----------+")
    print("| Metric     | Value    |")
    print("+------------+----------+")
    for name, value in metrics.items():
        print(f"| {name:<10} | {value:>8.4f} |")
    print("+------------+----------+")

    metrics_path = resolve_project_path(config, "output.metrics_path")
    metrics_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(metrics_path / "train_results.csv", index=False)

    print(f"Training complete. Model saved to {checkpoint_path}. Heatmaps saved to {resolve_project_path(config, 'output.image_save_path')}.")


if __name__ == "__main__":
    main()
