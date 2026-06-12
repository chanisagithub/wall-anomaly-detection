# detect.py
# Purpose: Run single-image PatchCore inference and display an anomaly heatmap.
# How to run: python detect.py --image path\to\photo.jpg --save
# Author: Project Agent

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml


def cfg_get(config: dict, dotted_key: str):
    """Read a nested config value and raise a clear error if a key is missing."""
    value = config
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"Missing key in config.yaml: {dotted_key}. Check Section 3 of the agent spec.")
        value = value[key]
    return value


def load_config() -> dict:
    """Load the project configuration."""
    with (Path(__file__).resolve().parent / "config.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_project_path(config: dict, key: str) -> Path:
    """Resolve a path from config.yaml against the configured project root."""
    root = Path(cfg_get(config, "project.root"))
    path = Path(cfg_get(config, key))
    return path if path.is_absolute() else root / path


def image_to_tensor(image: Image.Image):
    """Convert an RGB PIL image to a raw 0-1 tensor.

    Resize and ImageNet normalization are applied inside the model by its
    PreProcessor (anomalib 2.x runs it in forward); normalizing here too
    would double-normalize and make every patch look anomalous.
    """
    import torch
    from torchvision import transforms

    return transforms.ToTensor()(image).unsqueeze(0).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def extract_prediction(output):
    """Extract anomaly_map and pred_score from Anomalib output objects or dictionaries."""
    if isinstance(output, dict):
        anomaly_map = output.get("anomaly_map")
        pred_score = output.get("pred_score")
    else:
        anomaly_map = getattr(output, "anomaly_map", None)
        pred_score = getattr(output, "pred_score", None)
        if anomaly_map is None and isinstance(output, (tuple, list)) and len(output) >= 2:
            anomaly_map, pred_score = output[0], output[1]
    if anomaly_map is None or pred_score is None:
        raise RuntimeError("Inference output did not include anomaly_map and pred_score. Check Anomalib 1.1.0 installation.")
    anomaly_map = anomaly_map.detach().cpu().squeeze().numpy()
    pred_score = float(pred_score.detach().cpu().reshape(-1)[0]) if hasattr(pred_score, "detach") else float(pred_score)
    return anomaly_map, pred_score


def main() -> None:
    """Load the checkpoint, run inference, display the result, and optionally save it."""
    parser = ArgumentParser(description="Detect wall surface anomalies in one image.")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for image score and mask")
    parser.add_argument("--save", action="store_true", help="Save the displayed figure to results/images")
    args = parser.parse_args()

    import torch
    from anomalib.models import Patchcore

    config = load_config()
    checkpoint_path = resolve_project_path(config, "output.checkpoint_path")
    if not checkpoint_path.exists():
        print(f"ERROR: Model checkpoint not found at {checkpoint_path}. You must run train.py before using detect.py.")
        sys.exit(1)

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: Input image not found at {image_path}. Provide a valid --image path.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: GPU not detected. Training on CPU - this will be slow. See README troubleshooting.")

    image_size = tuple(cfg_get(config, "dataset.image_size"))
    original = Image.open(image_path).convert("RGB").resize(image_size)
    tensor = image_to_tensor(original)

    model = Patchcore.load_from_checkpoint(str(checkpoint_path)).to(device)
    model.eval()
    with torch.no_grad():
        output = model(tensor)
    anomaly_map, score = extract_prediction(output)

    mask = anomaly_map >= args.threshold
    verdict = "NORMAL" if score < args.threshold else "DEFECT DETECTED"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(original)
    heatmap = axes[1].imshow(anomaly_map, cmap="jet", alpha=0.5)
    axes[1].set_title("Anomaly Heatmap")
    axes[1].axis("off")
    fig.colorbar(heatmap, ax=axes[1], fraction=0.046, pad=0.04)
    axes[2].imshow(mask, cmap="gray")
    axes[2].set_title("Threshold Mask")
    axes[2].axis("off")
    fig.suptitle(f"Anomaly Score: {score:.3f} | {verdict}")
    fig.tight_layout()

    if args.save:
        save_dir = resolve_project_path(config, "output.image_save_path")
        save_dir.mkdir(parents=True, exist_ok=True)
        output_path = save_dir / f"detect_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved result image to {output_path}")

    print(f"Image: {image_path.name} | Anomaly Score: {score:.3f} | Verdict: {verdict}")
    plt.show()


if __name__ == "__main__":
    main()
