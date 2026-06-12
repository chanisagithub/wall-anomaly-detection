# benchmark.py
# Purpose: Run PatchCore backbone/image-size ablation experiments.
# How to run: python benchmark.py
# Author: Project Agent

from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import yaml


EXPERIMENTS = [
    {"backbone": "wide_resnet50_2", "image_size": 256},
    {"backbone": "wide_resnet50_2", "image_size": 128},
    {"backbone": "resnet50", "image_size": 256},
    {"backbone": "resnet50", "image_size": 128},
]


def cfg_get(config: dict, dotted_key: str):
    """Read a nested config value and raise a clear error if a key is missing."""
    value = config
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"Missing key in config.yaml: {dotted_key}. Check Section 3 of the agent spec.")
        value = value[key]
    return value


def load_config() -> dict:
    """Load config.yaml from the script directory."""
    with (Path(__file__).resolve().parent / "config.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def select_runtime(config: dict):
    """Use GPU when available and otherwise fall back to CPU with a clear warning."""
    import torch

    requested = cfg_get(config, "training.accelerator")
    if requested == "gpu" and not torch.cuda.is_available():
        print("WARNING: GPU not detected. Training on CPU - this will be slow. See README troubleshooting.")
        return "cpu", 1
    return requested, cfg_get(config, "training.devices")


def build_datamodule(config: dict, image_size: int):
    """Create an Anomalib Folder datamodule for one benchmark image size."""
    from anomalib.data import Folder
    from anomalib.data.utils import TestSplitMode, ValSplitMode

    root = Path(cfg_get(config, "project.root")) / cfg_get(config, "dataset.root") / cfg_get(config, "dataset.name")
    return Folder(
        name=cfg_get(config, "dataset.name"),
        root=root,
        normal_dir=cfg_get(config, "dataset.normal_dir"),
        normal_test_dir="test/good",
        abnormal_dir=cfg_get(config, "dataset.abnormal_dir"),
        mask_dir="ground_truth/defect",
        train_batch_size=cfg_get(config, "dataset.train_batch_size"),
        eval_batch_size=cfg_get(config, "dataset.eval_batch_size"),
        num_workers=cfg_get(config, "dataset.num_workers"),
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.FROM_TEST,
        seed=cfg_get(config, "training.seed"),
    )


def metric_from_results(results: list, names: tuple[str, ...]) -> float:
    """Extract a metric from Anomalib test output dictionaries."""
    if not results:
        return float("nan")
    row = results[0] if isinstance(results, list) else results
    lower = {str(key).lower(): value for key, value in row.items()}
    for name in names:
        for key, value in lower.items():
            if name.lower() in key:
                return float(value)
    return float("nan")


def main() -> None:
    """Train and compare the configured benchmark experiments."""
    import torch
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    config = load_config()
    accelerator, devices = select_runtime(config)
    results = []
    seed = cfg_get(config, "training.seed")
    metrics_dir = Path(cfg_get(config, "project.root")) / cfg_get(config, "output.metrics_path")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for experiment in EXPERIMENTS:
        print(f"\nRunning benchmark: backbone={experiment['backbone']}, image_size={experiment['image_size']}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        datamodule = build_datamodule(config, experiment["image_size"])
        # Anomalib 2.x applies resize inside the model pre-processor, not the datamodule.
        model = Patchcore(
            backbone=experiment["backbone"],
            layers=cfg_get(config, "model.layers"),
            coreset_sampling_ratio=cfg_get(config, "model.coreset_sampling_ratio"),
            num_neighbors=cfg_get(config, "model.num_neighbors"),
            pre_processor=Patchcore.configure_pre_processor(
                image_size=(experiment["image_size"], experiment["image_size"]),
            ),
        )
        engine = Engine(
            accelerator=accelerator,
            devices=devices,
            default_root_dir=str(Path(cfg_get(config, "project.root")) / "results" / "benchmark"),
        )
        train_start = time.perf_counter()
        engine.fit(model=model, datamodule=datamodule)
        train_seconds = time.perf_counter() - train_start

        infer_start = time.perf_counter()
        test_results = engine.test(model=model, datamodule=datamodule)
        infer_seconds = time.perf_counter() - infer_start
        datamodule.setup("test")
        try:
            image_count = len(datamodule.test_data)
        except Exception:
            image_count = 1

        results.append(
            {
                "backbone": experiment["backbone"],
                "image_size": experiment["image_size"],
                "AUROC": metric_from_results(test_results, ("auroc", "aurocscore")),
                "F1": metric_from_results(test_results, ("f1", "f1score")),
                "training_time_seconds": train_seconds,
                "inference_time_ms_per_image": (infer_seconds / max(image_count, 1)) * 1000,
            }
        )

    df = pd.DataFrame(results)
    print("\nBenchmark Results")
    print(df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    df.to_csv(metrics_dir / "benchmark_results.csv", index=False)
    best = df.sort_values("AUROC", ascending=False).iloc[0]
    print(f"Best config: backbone={best['backbone']}, image_size={int(best['image_size'])}, AUROC={best['AUROC']:.4f}")


if __name__ == "__main__":
    main()
