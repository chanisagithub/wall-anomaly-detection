# evaluate.py
# Purpose: Evaluate the trained PatchCore model on all test images and save reports.
# How to run: python evaluate.py
# Author: Project Agent

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from tqdm import tqdm
import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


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


def resolve_project_path(config: dict, key: str) -> Path:
    """Resolve a configured path against the project root."""
    root = Path(cfg_get(config, "project.root"))
    path = Path(cfg_get(config, key))
    return path if path.is_absolute() else root / path


def preprocess(image: Image.Image, image_size: tuple[int, int]):
    """Convert a PIL image to a raw 0-1 tensor for PatchCore inference.

    Resize and ImageNet normalization are applied inside the model by its
    PreProcessor (anomalib 2.x runs it in forward); normalizing here too
    would double-normalize and make every patch look anomalous.
    """
    import torch
    from torchvision import transforms

    return transforms.ToTensor()(image.convert("RGB").resize(image_size)).unsqueeze(0).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def extract_prediction(output):
    """Extract score and anomaly map from Anomalib model output."""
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
    return float(pred_score.detach().cpu().reshape(-1)[0]), anomaly_map.detach().cpu().squeeze().numpy()


def collect_images(folder: Path) -> list[Path]:
    """Collect supported images recursively so defect subfolders are included."""
    if not folder.exists():
        return []
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def safe_metric(func, y_true, y_score_or_pred):
    """Return NaN instead of crashing when a metric is undefined for one class."""
    try:
        return float(func(y_true, y_score_or_pred))
    except Exception:
        return float("nan")


def save_plots(metrics_dir: Path, y_true: list[int], scores: list[float], records: list[dict], heatmaps: dict[str, np.ndarray]) -> None:
    """Generate ROC, PR, histogram, and sample heatmap plots."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if len(set(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_value = roc_auc_score(y_true, scores)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(metrics_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

        precision, recall, _ = precision_recall_curve(y_true, scores)
        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.tight_layout()
        plt.savefig(metrics_dir / "precision_recall_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    normal_scores = [row["anomaly_score"] for row in records if row["true_label"] == 0]
    defect_scores = [row["anomaly_score"] for row in records if row["true_label"] == 1]
    plt.figure(figsize=(7, 5))
    plt.hist(normal_scores, bins=20, alpha=0.6, label="Normal")
    plt.hist(defect_scores, bins=20, alpha=0.6, label="Defect")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Image Count")
    plt.title("Anomaly Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(metrics_dir / "score_histogram.png", dpi=150, bbox_inches="tight")
    plt.close()

    top_defects = sorted((row for row in records if row["true_label"] == 1), key=lambda row: row["anomaly_score"], reverse=True)[:4]
    if top_defects:
        fig, axes = plt.subplots(1, len(top_defects), figsize=(4 * len(top_defects), 4))
        axes = np.atleast_1d(axes)
        for axis, row in zip(axes, top_defects):
            axis.imshow(heatmaps[row["filename"]], cmap="jet")
            axis.set_title(f"{Path(row['filename']).name}\n{row['anomaly_score']:.3f}")
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(metrics_dir / "sample_heatmaps.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    """Run image-level evaluation and write CSV/plot outputs."""
    import torch
    from anomalib.models import Patchcore

    config = load_config()
    checkpoint_path = resolve_project_path(config, "output.checkpoint_path")
    if not checkpoint_path.exists():
        print(f"ERROR: Model checkpoint not found at {checkpoint_path}. You must run train.py before using evaluate.py.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: GPU not detected. Training on CPU - this will be slow. See README troubleshooting.")

    model = Patchcore.load_from_checkpoint(str(checkpoint_path)).to(device)
    model.eval()

    project_root = Path(cfg_get(config, "project.root"))
    dataset_root = project_root / cfg_get(config, "dataset.root") / cfg_get(config, "dataset.name")
    image_size = tuple(cfg_get(config, "dataset.image_size"))
    threshold = 0.5
    images = [(path, 0) for path in collect_images(dataset_root / "test" / "good")]
    images += [(path, 1) for path in collect_images(dataset_root / "test" / "defect")]

    records = []
    heatmaps = {}
    print(f"Evaluating {len(images)} test images...")
    with torch.no_grad():
        for path, label in tqdm(images):
            image = Image.open(path)
            score, anomaly_map = extract_prediction(model(preprocess(image, image_size)))
            relative_name = str(path.relative_to(dataset_root))
            records.append({"filename": relative_name, "true_label": label, "anomaly_score": score, "predicted_label": int(score >= threshold)})
            if label == 1:
                heatmaps[relative_name] = anomaly_map

    metrics_dir = resolve_project_path(config, "output.metrics_path")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(metrics_dir / "evaluation_results.csv", index=False)

    y_true = [row["true_label"] for row in records]
    scores = [row["anomaly_score"] for row in records]
    preds = [row["predicted_label"] for row in records]
    summary = {
        "AUROC": safe_metric(roc_auc_score, y_true, scores),
        "Average Precision": safe_metric(average_precision_score, y_true, scores),
        "F1 at threshold": safe_metric(f1_score, y_true, preds),
        "Precision": safe_metric(precision_score, y_true, preds),
        "Recall": safe_metric(recall_score, y_true, preds),
        "Accuracy": safe_metric(accuracy_score, y_true, preds),
    }

    print("\nMetrics Summary")
    for name, value in summary.items():
        print(f"{name:<18} {value:.4f}")
    save_plots(metrics_dir, y_true, scores, records, heatmaps)
    print("Evaluation complete. Results saved to results/metrics/")


if __name__ == "__main__":
    main()
