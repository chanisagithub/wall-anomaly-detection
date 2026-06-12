# setup_check.py
# Purpose: Verify the wall anomaly detection environment before training.
# How to run: python setup_check.py
# Author: Project Agent

from pathlib import Path
import sys


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_images(folder: Path) -> int:
    """Count supported image files in a folder without scanning unrelated files."""
    if not folder.exists():
        return 0
    return sum(1 for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def print_result(ok: bool, name: str, message: str) -> int:
    """Print a standard PASS/FAIL line and return 1 for passed checks."""
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {message}")
    return int(ok)


def main() -> None:
    """Run all setup checks and print a concise final summary."""
    project_root = Path.cwd()
    passed = 0
    total = 9

    # Check the Python interpreter version expected by the pinned dependency set.
    py_ok = sys.version_info.major == 3 and sys.version_info.minor == 10
    passed += print_result(
        py_ok,
        "Python 3.10",
        f"found {sys.version.split()[0]}" if py_ok else "install Python 3.10.x and recreate the environment",
    )

    # Check PyTorch and its CUDA build status before Anomalib training is attempted.
    try:
        import torch

        torch_ok = torch.__version__.startswith("2.0.")
        passed += print_result(
            torch_ok,
            "PyTorch 2.0.x",
            f"found {torch.__version__}" if torch_ok else "install torch==2.0.1 with the CUDA 11.8 command in README.md",
        )
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else ""
        passed += print_result(
            cuda_ok,
            "CUDA GPU",
            f"available: {gpu_name}" if cuda_ok else "reinstall PyTorch with CUDA 11.8 using the README.md command",
        )
    except Exception as exc:
        passed += print_result(False, "PyTorch 2.0.x", f"install torch==2.0.1 first; import error: {exc}")
        passed += print_result(False, "CUDA GPU", "PyTorch is not importable, so CUDA cannot be checked")

    # Check Anomalib version compatibility with the API used by the project scripts.
    try:
        import anomalib

        version = getattr(anomalib, "__version__", "unknown")
        anomalib_ok = str(version).startswith("1.1.")
        passed += print_result(
            anomalib_ok,
            "Anomalib 1.1.x",
            f"found {version}" if anomalib_ok else "run pip install anomalib==1.1.0",
        )
    except Exception as exc:
        passed += print_result(False, "Anomalib 1.1.x", f"run pip install anomalib==1.1.0; import error: {exc}")

    # Check OpenCV because it is needed by Anomalib visualisation and image utilities.
    try:
        import cv2  # noqa: F401

        passed += print_result(True, "OpenCV", "cv2 imported successfully")
    except Exception as exc:
        passed += print_result(False, "OpenCV", f"run pip install opencv-python==4.8.1.78; import error: {exc}")

    # Check required dataset folders and minimum image counts.
    train_good = project_root / "dataset" / "wall" / "train" / "good"
    train_folder_ok = train_good.exists()
    passed += print_result(train_folder_ok, "Training folder", f"found {train_good}" if train_folder_ok else f"create {train_good}")

    train_count = count_images(train_good)
    passed += print_result(
        train_count >= 30,
        "Training images",
        f"{train_count} normal images found" if train_count >= 30 else "add at least 30 .jpg or .png normal wall images",
    )

    defect_folder = project_root / "dataset" / "wall" / "test" / "defect"
    defect_count = count_images(defect_folder)
    defect_ok = defect_folder.exists() and defect_count >= 5
    passed += print_result(
        defect_ok,
        "Defect test images",
        f"{defect_count} defect images found" if defect_ok else f"create {defect_folder} and add at least 5 defect images",
    )

    # Create the output image folder if it is missing so visualisations can be saved later.
    images_folder = project_root / "results" / "images"
    if images_folder.exists():
        print(f"[PASS] Results image folder: found {images_folder}")
    else:
        images_folder.mkdir(parents=True, exist_ok=True)
        print(f"[CREATED] Results image folder: created {images_folder}")
    passed += 1

    if passed == total:
        print(f"SETUP COMPLETE - {passed}/{total} checks passed. Ready to train.")
    else:
        print(f"SETUP INCOMPLETE - {passed}/{total} checks passed. fix the FAIL items above before running train.py")


if __name__ == "__main__":
    main()
