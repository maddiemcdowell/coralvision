"""
ResNet coral health classifier.

Trains and evaluates PyTorch ResNet models (resnet18/34/50/101) on folder-per-class coral images.
Supports early stopping, validation-loss tiebreaker checkpointing (only `best_model.pt` is saved),
and automated confusion matrix and metric reporting.
"""

import argparse
import copy
import os

import pandas as pd
import torch
from torch import nn, optim
from torchvision import models

from utils import (
    CLASS_DICT,
    REVERSE_CLASS_DICT,
    class_metrics,
    confusion_matrices,
    load_data,
    resolve_device,
    save_results_best_epoch,
    save_training_plots,
    set_seed,
)

RESNET_RESIZE_SHAPE = 256
RESNET_ARCHS = ["resnet18", "resnet34", "resnet50", "resnet101"]


def build_resnet(arch: str, num_classes: int, weights: str | None = "DEFAULT") -> nn.Module:
    """
    Builds a torchvision ResNet with a new classification head.

    Args:
        arch (str): One of 'resnet18', 'resnet34', 'resnet50', 'resnet101'.
        num_classes (int): Number of output classes.
        weights (str, optional): Name of the torchvision weights enum member to load for this
            architecture (e.g. 'DEFAULT', 'IMAGENET1K_V1', 'IMAGENET1K_V2'), or None / 'NONE' for
            random initialization. Defaults to 'DEFAULT'.

    Returns:
        torch.nn.Module: The ResNet model.
    """
    if arch not in RESNET_ARCHS:
        raise ValueError(f"Unsupported ResNet: {arch}")

    if weights is None or weights.upper() == "NONE":
        weight_enum = None
    else:
        weights_cls = models.get_model_weights(arch)
        try:
            weight_enum = weights_cls[weights]
        except KeyError:
            raise ValueError(f"Unknown weights '{weights}' for {arch}. Options: {[w.name for w in weights_cls]}")

    model = models.get_model(arch, weights=weight_enum)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_model(model, train_loader, val_loader, device: str, run_dir: str, num_epochs: int = 30, early_stopping: int = 5):
    """
    Trains a PyTorch model and saves the best checkpoint based on validation accuracy and loss.

    Saves `best_model.pt` only when validation accuracy improves (or ties with a lower validation
    loss), triggers early stopping if neither improves, and exports training history and plots.

    Args:
        model (torch.nn.Module): PyTorch classification model to train.
        train_loader (DataLoader): DataLoader providing training batches.
        val_loader (DataLoader): DataLoader providing validation batches.
        device (str): Compute device used for training.
        run_dir (str): Directory where the checkpoint, history, and plots will be saved.
        num_epochs (int, optional): Maximum number of training epochs. Defaults to 30.
        early_stopping (int, optional): Epochs without improvement before stopping. Defaults to 5.

    Returns:
        torch.nn.Module: Model loaded with the weights from the best-performing epoch.
    """
    if train_loader is None:
        raise ValueError("train_loader cannot be None for training")
    if val_loader is None:
        raise ValueError("val_loader cannot be None: a val/ split is needed to pick the best checkpoint")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    best_accuracy = 0.0
    best_val_loss = None
    best_model = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0

    train_loss, train_acc, val_loss, val_acc = [], [], [], []
    history = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for _, inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_epoch_loss = running_loss / len(train_loader.dataset)
        train_epoch_acc = 100.0 * (correct / total) if total > 0 else 0.0
        train_loss.append(train_epoch_loss)
        train_acc.append(train_epoch_acc)

        print(f"ResNet Epoch {epoch + 1}/{num_epochs}, Training loss: {train_epoch_loss:.4f}")

        model.eval()
        val_correct = 0
        val_total = 0
        val_running_loss = 0.0

        with torch.no_grad():
            for _, inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                batch_size = labels.size(0)
                val_running_loss += loss.item() * batch_size
                _, predicted = torch.max(outputs, 1)
                val_total += batch_size
                val_correct += (predicted == labels).sum().item()

        val_epoch_acc = 100.0 * (val_correct / val_total) if val_total > 0 else 0.0
        val_epoch_loss = val_running_loss / val_total
        val_acc.append(val_epoch_acc)
        val_loss.append(val_epoch_loss)

        print(f"Val Accuracy: {val_epoch_acc:.2f}% (Loss: {val_epoch_loss:.4f})")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_epoch_loss,
            "train_acc": train_epoch_acc,
            "val_loss": val_epoch_loss,
            "val_acc": val_epoch_acc,
        })

        is_better_acc = val_epoch_acc > best_accuracy
        is_tied_acc_lower_loss = (
            val_epoch_acc == best_accuracy and best_val_loss is not None and val_epoch_loss < best_val_loss
        )

        if is_better_acc or is_tied_acc_lower_loss or best_val_loss is None:
            if is_tied_acc_lower_loss:
                print(f"Tied accuracy ({val_epoch_acc:.2f}%), but lower val loss "
                      f"({val_epoch_loss:.4f} < {best_val_loss:.4f}) at epoch {epoch + 1}")
            else:
                print(f"New best validation accuracy ({val_epoch_acc:.2f}%) saved from epoch {epoch + 1}")

            best_accuracy = val_epoch_acc
            best_val_loss = val_epoch_loss
            best_model = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
        else:
            no_improve += 1
            print(f"No improvement for {no_improve} epochs")

        if early_stopping is not None and no_improve >= early_stopping:
            print(f"\nEarly stopping triggered: metrics didn't improve for {early_stopping} consecutive epochs")
            break

    print(f"Best model at epoch {best_epoch + 1} (Val Acc: {best_accuracy:.2f}%, Val Loss: {best_val_loss:.4f})")
    model.load_state_dict(best_model)

    history_csv = os.path.join(run_dir, "training_history.csv")
    pd.DataFrame(history).to_csv(history_csv, index=False)
    print(f"Saved training history to: {history_csv}")

    save_training_plots(run_dir, range(1, len(train_loss) + 1), train_loss, val_loss, train_acc, val_acc)

    return model


def test_resnet_model(model, loader, device: str, root_dir: str, split_name: str, cm_filename: str):
    """
    Evaluates a trained model on one dataset split and writes confusion matrices.

    Args:
        model (torch.nn.Module): Trained PyTorch model.
        loader (DataLoader): DataLoader for the split being evaluated.
        device (str): Compute device used for inference.
        root_dir (str): Dataset root used to format relative image paths.
        split_name (str): Name of the split (e.g. 'Validation', 'Test').
        cm_filename (str): Output path prefix for the confusion matrix PNGs.

    Returns:
        tuple:
            - predictions (list[dict]): Per-image records with 'crop_path', 'gt_value', 'prediction'.
            - metrics_df (pd.DataFrame): Precision, Recall, and F1-Score per class.
            - accuracy (float): Overall accuracy percentage for the split.
    """
    model.eval()
    total = 0
    correct = 0
    y_true = []
    y_pred = []
    predictions = []

    with torch.no_grad():
        for paths, inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for path, gt, pred in zip(paths, labels, predicted):
                gt_idx = gt.item()
                pred_idx = pred.item()
                y_true.append(gt_idx)
                y_pred.append(pred_idx)
                predictions.append({
                    "crop_path": os.path.relpath(path, root_dir),
                    "gt_value": REVERSE_CLASS_DICT[gt_idx],
                    "prediction": REVERSE_CLASS_DICT[pred_idx],
                })

    accuracy = 100.0 * (correct / total) if total > 0 else 0.0
    print(f"\nResNet {split_name} accuracy: {accuracy:.2f}%")

    confusion_matrices(y_true, y_pred, split_name, cm_filename)

    metrics_df = class_metrics(y_true, y_pred)
    print(metrics_df)

    return predictions, metrics_df, accuracy


def train_and_evaluate_resnet(
    data_dir: str = "./dataset",
    run_name: str = "resnet34_baseline",
    arch: str = "resnet34",
    device: str = "cuda",
    epochs: int = 30,
    patience: int = 5,
    model_path: str | None = None,
    weights: str = "DEFAULT",
):
    """
    Orchestrates data loading, model training or checkpoint loading, and multi-split evaluation.

    If `model_path` exists, training is skipped and the loaded weights are evaluated; otherwise a
    new model is trained (starting from `weights`) and evaluated on the Validation, Test, and
    Supplemental splits.

    Args:
        data_dir (str, optional): Root folder containing train/val/test/supplemental. Defaults to './dataset'.
        run_name (str, optional): Subfolder of './runs' for outputs. Defaults to 'resnet34_baseline'.
        arch (str, optional): ResNet architecture. Defaults to 'resnet34'.
        device (str, optional): Compute device. Defaults to 'cuda' (falls back to mps/cpu).
        epochs (int, optional): Maximum training epochs. Defaults to 30.
        patience (int, optional): Early stopping patience in epochs. Defaults to 5.
        model_path (str, optional): Existing `.pt` checkpoint for evaluation only. Defaults to None.
        weights (str, optional): Pretrained weights to start from when training. Defaults to 'DEFAULT'.
    """
    device = resolve_device(device)
    run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok=True)

    train_loader, val_loader, test_loader, supp_loader = load_data(
        os.path.join(data_dir, "train"),
        os.path.join(data_dir, "val"),
        os.path.join(data_dir, "test"),
        os.path.join(data_dir, "supplemental"),
        resize_shape=RESNET_RESIZE_SHAPE,
    )

    num_classes = len(CLASS_DICT)
    use_checkpoint = bool(model_path) and os.path.exists(model_path)

    if use_checkpoint:
        print(f"Loading existing model checkpoint from: {model_path}")
        model = build_resnet(arch, num_classes, weights=None).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        if model_path:
            print(f"Specified model path '{model_path}' not found. Training a new model instead...")
        print(f"Starting {arch} training from '{weights}' weights for up to {epochs} epochs...")
        model = build_resnet(arch, num_classes, weights=weights).to(device)
        model = train_model(model, train_loader, val_loader, device, run_dir,
                            num_epochs=epochs, early_stopping=patience)
        print(f"Best trained model saved to: {os.path.join(run_dir, 'best_model.pt')}")

    all_predictions = []
    all_metrics = {}
    all_split_acc = {}

    eval_splits = [
        ("Validation", val_loader, "val"),
        ("Test", test_loader, "test"),
        ("Supplemental", supp_loader, "supp"),
    ]

    for split_name, loader, prefix in eval_splits:
        if loader:
            print(f"\nEvaluating {split_name} set ({len(loader.dataset)} images)")
            preds, metrics_df, acc = test_resnet_model(
                model, loader, device, data_dir,
                split_name=split_name,
                cm_filename=os.path.join(run_dir, prefix),
            )
            all_predictions.extend(preds)
            all_metrics[split_name] = metrics_df
            all_split_acc[split_name] = acc

    used_epoch = None
    history_csv = os.path.join(run_dir, "training_history.csv")
    if os.path.exists(history_csv):
        hist = pd.read_csv(history_csv)
        if not hist.empty:
            best_row = hist.sort_values(by=["val_acc", "val_loss"], ascending=[False, True]).iloc[0]
            used_epoch = int(best_row["epoch"])

    save_results_best_epoch(
        run_dir=run_dir,
        all_predictions=all_predictions,
        all_metrics=all_metrics,
        all_split_acc=all_split_acc,
        used_epoch=used_epoch,
    )


def main():
    """Parses command-line arguments and runs the ResNet training and evaluation pipeline."""
    parser = argparse.ArgumentParser(description="Train and test a ResNet model on coral health images")

    parser.add_argument("-d", "--device", default="cuda",
                        help="Device used for training and testing (cuda, mps, or cpu), default = '%(default)s'")
    parser.add_argument("-e", "--epochs", default=30, type=int,
                        help="Number of epochs to train the model, default = %(default)s")
    parser.add_argument("-p", "--patience", default=5, type=int,
                        help="Patience in epochs for early stopping, default = %(default)s")
    parser.add_argument("-mp", "--model_path", default=None,
                        help="Path to existing model checkpoint for evaluation only, default = '%(default)s'")
    parser.add_argument("-a", "--arch", default="resnet34", choices=RESNET_ARCHS,
                        help="ResNet architecture, default = '%(default)s'")
    parser.add_argument("-w", "--weights", default="DEFAULT",
                        help="Pretrained weights to start from (e.g. DEFAULT, IMAGENET1K_V1, IMAGENET1K_V2, NONE), "
                             "default = '%(default)s'")
    parser.add_argument("-dd", "--data_dir", default="./dataset",
                        help="Root dataset directory containing split subdirs, default = '%(default)s'")
    parser.add_argument("-r", "--run_name", default="resnet34_baseline", type=str,
                        help="Custom name for run output directory, default = '%(default)s'")
    parser.add_argument("-s", "--seed", default=42, type=int, help="Random seed, default = %(default)s")

    args = parser.parse_args()
    set_seed(args.seed)

    train_and_evaluate_resnet(
        data_dir=args.data_dir,
        run_name=args.run_name,
        arch=args.arch,
        device=args.device,
        epochs=args.epochs,
        patience=args.patience,
        model_path=args.model_path,
        weights=args.weights,
    )


if __name__ == "__main__":
    main()


"""
Example Commands:

    Train a new ResNet model (default: 30 epochs):
        python resnet_classifier.py -dd ./dataset -a resnet34 -r resnet34_baseline

    Train from different pretrained weights:
        python resnet_classifier.py -dd ./dataset -a resnet50 -w IMAGENET1K_V2 -r resnet50_v2

    Evaluate an existing checkpoint:
        python resnet_classifier.py -dd ./dataset -a resnet34 -mp runs/resnet34_baseline/best_model.pt -r resnet34_eval
"""
