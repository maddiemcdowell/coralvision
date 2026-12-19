"""
Shared utilities for the coral health classifiers (ResNet and YOLO-cls).

Holds the class mappings, dataset loading and augmentations, evaluation metrics,
confusion matrix plotting, and CSV/text/plot exporters used by `resnet_classifier.py`,
`yolo_classifier.py`, `segment.py`, and `visualize.py`.

Run this file directly to split a folder-per-class dataset into train/val/test:
    python cls_utils.py --raw_dir "BHD" --data_dir ./dataset
"""

import argparse
import os
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES = ["Bleached", "Dead", "Healthy"]
CLASS_DICT = {name: idx for idx, name in enumerate(CLASS_NAMES)}
REVERSE_CLASS_DICT = {idx: name for name, idx in CLASS_DICT.items()}

# RGB overlay colors
CLASS_COLORS = {
    "Healthy": (0, 200, 0),
    "Bleached": (230, 220, 40),
    "Dead": (220, 50, 50),
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def set_seed(seed: int = 42) -> None:
    """Seeds Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    """
    Falls back to CPU when a CUDA device is requested but unavailable.
    """
    if (device.startswith("cuda") or device.isdigit()) and not torch.cuda.is_available():
        print(f"CUDA is not available, using 'cpu' instead of '{device}'")
        return "cpu"
    return device


def ensure_dir(path) -> Path:
    """Creates a directory (and parents) if needed and returns it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_images(directory: Path) -> list[Path]:
    """Returns all image files under a directory (recursively), sorted by path."""
    return sorted(p for p in Path(directory).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def create_split(raw_dir: str, data_dir: str, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15) -> None:
    """
    Splits a folder-per-class dataset into stratified train/val/test folders.

    Args:
        raw_dir (str): Folder containing one subfolder per class (Bleached, Dead, Healthy).
        data_dir (str): Output folder; creates train/, val/, and test/ with one subfolder per class.
        seed (int, optional): Random seed for the split. Defaults to 42.
        val_frac (float, optional): Fraction of all images used for validation. Defaults to 0.15.
        test_frac (float, optional): Fraction of all images used for testing. Defaults to 0.15.
    """
    files, labels = [], []
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for path in list_images(cls_dir):
            files.append(path)
            labels.append(cls)

    train_files, test_files, train_labels, test_labels = train_test_split(
        files, labels, test_size=test_frac, stratify=labels, random_state=seed
    )
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_files, train_labels, test_size=val_frac / (1 - test_frac), stratify=train_labels, random_state=seed
    )

    splits = {
        "train": zip(train_files, train_labels),
        "val": zip(val_files, val_labels),
        "test": zip(test_files, test_labels),
    }
    for split_name, records in splits.items():
        count = 0
        for src, cls in records:
            dst_dir = os.path.join(data_dir, split_name, cls)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src, os.path.join(dst_dir, src.name))
            count += 1
        print(f"{split_name}: {count} images")


class ClassifierDataset(Dataset):
    """
    Image classification dataset built from a folder-per-class directory
    """

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths: list[str] = []
        self.labels: list[int] = []

        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames.sort()
            class_name = os.path.basename(dirpath)
            if class_name not in CLASS_DICT:
                continue
            for filename in sorted(filenames):
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    self.image_paths.append(os.path.join(dirpath, filename))
                    self.labels.append(CLASS_DICT[class_name])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return path, image, self.labels[idx]


def load_data(train_dir: str, val_dir: str, test_dir: str, supp_dir: str, resize_shape: int = 256):
    """
    Builds DataLoaders for the train, validation, test, and supplemental splits.

    Any split directory that does not exist is skipped and returned as None.

    Args:
        train_dir (str): Training split directory.
        val_dir (str): Validation split directory.
        test_dir (str): Test split directory.
        supp_dir (str): Supplemental split directory.
        resize_shape (int, optional): Images are resized to (resize_shape, resize_shape). Defaults to 256.

    Returns:
        tuple: (train_loader, val_loader, test_loader, supp_loader), each a DataLoader or None.
    """
    train_transform = transforms.Compose([
        transforms.Resize((resize_shape, resize_shape)),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((resize_shape, resize_shape)),
        transforms.ToTensor(),
    ])

    def make_loader(directory, transform, batch_size, shuffle):
        if not directory or not os.path.isdir(directory):
            return None
        dataset = ClassifierDataset(directory, transform=transform)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)

    train_loader = make_loader(train_dir, train_transform, 64, True)
    val_loader = make_loader(val_dir, eval_transform, 64, False)
    test_loader = make_loader(test_dir, eval_transform, 1, False)
    supp_loader = make_loader(supp_dir, eval_transform, 1, False)
    return train_loader, val_loader, test_loader, supp_loader



def confusion_matrices(y_true: list[int], y_pred: list[int], split_name: str, cm_filename: str) -> None:
    """
    Saves raw-count and row-normalized confusion matrix PNGs for one split.

    Args:
        y_true (list[int]): Ground-truth class indices.
        y_pred (list[int]): Predicted class indices.
        split_name (str): Split name used in the plot titles (e.g. 'Validation').
        cm_filename (str): Output path prefix, e.g. 'runs/run1/val'. Writes
            '<prefix>_confusion_matrix_counts.png' and '<prefix>_confusion_matrix_normalized.png'.
    """
    prefix = os.path.splitext(cm_filename)[0]
    labels = list(range(len(CLASS_DICT)))
    display_labels = [REVERSE_CLASS_DICT[i] for i in labels]

    for normalize, suffix, fmt in [(None, "counts", "d"), ("true", "normalized", ".3f")]:
        cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
            ax=ax, cmap="Blues", values_format=fmt, xticks_rotation=45
        )
        title_kind = "Counts" if normalize is None else "Normalized"
        ax.set_title(f"{split_name} Confusion Matrix ({title_kind})")
        fig.tight_layout()
        fig.savefig(f"{prefix}_confusion_matrix_{suffix}.png", dpi=300)
        plt.close(fig)


def class_metrics(y_true: list[int], y_pred: list[int]) -> pd.DataFrame:
    """
    Computes per-class precision, recall, and F1-score.
    Returns:
        pd.DataFrame: Columns ["Type", "Precision", "Recall", "F1-Score"], values formatted to 3 decimals.
    """
    labels = list(range(len(CLASS_DICT)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame({
        "Type": [REVERSE_CLASS_DICT[i] for i in labels],
        "Precision": [f"{p:.3f}" for p in precision],
        "Recall": [f"{r:.3f}" for r in recall],
        "F1-Score": [f"{f:.3f}" for f in f1],
    })


def save_results_best_epoch(
    run_dir: str,
    all_predictions: list[dict],
    all_metrics: dict[str, pd.DataFrame],
    all_split_acc: dict[str, float],
    used_epoch: int | None = None,
) -> None:
    """
    Writes `predictions.csv` and `metrics.txt` into `run_dir`
    Args:
        run_dir (str): Output directory for the run.
        all_predictions (list[dict]): Records with keys 'crop_path', 'gt_value', 'prediction'.
        all_metrics (dict[str, pd.DataFrame]): Per-class metric tables keyed by split name.
        all_split_acc (dict[str, float]): Overall accuracy percentage keyed by split name.
        used_epoch (int, optional): Epoch of the checkpoint used for inference.
    """
    predictions_path = os.path.join(run_dir, "predictions.csv")
    pd.DataFrame(all_predictions, columns=["crop_path", "gt_value", "prediction"]).to_csv(
        predictions_path, index=False
    )

    metrics_path = os.path.join(run_dir, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Epoch used for inference: {used_epoch if used_epoch is not None else 'N/A'}\n\n")
        for split_name, acc in all_split_acc.items():
            f.write(f"{split_name} accuracy: {acc:.2f}%\n")
        for split_name, metrics_df in all_metrics.items():
            f.write(f"\n{split_name} per-class metrics:\n")
            f.write(metrics_df.to_string(index=False))
            f.write("\n")

    print(f"Saved predictions to: {predictions_path}")
    print(f"Saved metrics to: {metrics_path}")


def save_training_plots(run_dir: str, epochs, train_loss, val_loss, train_acc, val_acc) -> None:
    """
    Saves `loss_learning_curve.png` and `accuracy_curve.png` into `run_dir`.

    A series that is entirely NaN (e.g. YOLO does not log training accuracy) is skipped.
    """
    epochs = [float(x) for x in epochs]
    plots = [
        ("loss_learning_curve.png", "Loss", "Loss", train_loss, val_loss),
        ("accuracy_curve.png", "Accuracy", "Accuracy (%)", train_acc, val_acc),
    ]
    for filename, title, ylabel, train_values, val_values in plots:
        plt.figure(figsize=(8, 5))
        for label, values in [("Train", train_values), ("Validation", val_values)]:
            values = [float(x) for x in values]
            if values and not all(np.isnan(values)):
                plt.plot(epochs, values, label=label)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{title} Learning Curve")
        plt.ylim(bottom=0)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, filename), dpi=300)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a folder-per-class coral dataset into train/val/test")
    parser.add_argument("-rd", "--raw_dir", default="BHD",
                        help="Folder with Bleached/Dead/Healthy subfolders, default = '%(default)s'")
    parser.add_argument("-dd", "--data_dir", default="./dataset",
                        help="Output folder for train/val/test, default = '%(default)s'")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed, default = %(default)s")
    args = parser.parse_args()

    create_split(args.raw_dir, args.data_dir, seed=args.seed)


if __name__ == "__main__":
    main()
