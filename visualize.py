"""Classify segmented coral crops with a given model and overlay health predictions on the full images"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from ultralytics import YOLO

from utils import CLASS_COLORS, CLASS_DICT, REVERSE_CLASS_DICT, ensure_dir, resolve_device, set_seed
from resnet_classifier import RESNET_ARCHS, RESNET_RESIZE_SHAPE, build_resnet


def load_predictor(model_path, resnet_arch, device, img_size):
    """
    Loads a trained ResNet (state dict .pt) or YOLO classifier (.pt) and returns
    (label, predict_fn), where predict_fn maps a crop path to (class_name, confidence).
    """
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except Exception:
        state = None

    if isinstance(state, dict) and "fc.weight" in state:
        arch = resnet_arch
        model = build_resnet(arch, num_classes=len(CLASS_DICT), weights=None)
        model.load_state_dict(state)
        model.to(device).eval()
        # Same preprocessing as the eval transform used in training (resize + ToTensor)
        tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ]
        )

        def predict(crop_path):
            x = tf(Image.open(crop_path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1).squeeze(0)
            idx = int(torch.argmax(probs).item())
            return REVERSE_CLASS_DICT[idx], float(probs[idx].item())

        return arch, predict

    model = YOLO(str(model_path))
    names = [model.names[i] for i in range(len(model.names))]
    if sorted(names) != sorted(CLASS_DICT):
        raise ValueError(f"YOLO model classes {names} do not match expected {list(CLASS_DICT)}")

    def predict(crop_path):
        pred = model.predict(source=str(crop_path), device=device, verbose=False)[0]
        return names[int(pred.probs.top1)], float(pred.probs.top1conf)

    return f"yolo ({Path(model_path).parent.parent.name})", predict


def run_inference_and_visualization(manifest_path, model_path, resnet_arch, out_dir, img_size, device):
    infer_dir = ensure_dir(out_dir / "segmented_inference")
    viz_dir = ensure_dir(out_dir / "visualizations")

    df = pd.read_csv(manifest_path)
    if df.empty:
        raise RuntimeError(f"No segmented crops in manifest: {manifest_path}")

    model_label, predict = load_predictor(model_path, resnet_arch, device, img_size)
    print(f"Loaded model: {model_label} from {model_path}")
    rows = []
    for row in tqdm(df.to_dict(orient="records"), desc="Classifying segmented crops"):
        row["predicted_class"], row["confidence"] = predict(Path(row["crop_path"]))
        rows.append(row)
    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(infer_dir / "segmented_crop_predictions.csv", index=False)

    alpha = 0.45
    for src_image, group in tqdm(pred_df.groupby("source_image"), desc="Building visualizations"):
        src_image = Path(src_image)
        img_bgr = cv2.imread(str(src_image))
        if img_bgr is None:
            continue
        overlay = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

        for _, r in group.iterrows():
            mask = cv2.imread(str(r["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            color = np.array(CLASS_COLORS[r["predicted_class"]], dtype=np.float32)
            mask_bin = mask > 0
            overlay[mask_bin] = (1 - alpha) * overlay[mask_bin] + alpha * color

        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        ax.imshow(np.clip(overlay, 0, 255).astype(np.uint8))
        ax.axis("off")
        ax.set_title(f"{src_image.name} | {model_label}")
        fig.text(0.5, 0.02, " | ".join(f"{k}: {v}" for k, v in CLASS_COLORS.items()), ha="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(viz_dir / f"{src_image.stem}_overlay.png", dpi=150)
        plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Overlay coral health predictions on segmented images")
    p.add_argument("--manifest-path", type=Path, default=Path("dataset/segmented/segments_manifest.csv"))
    p.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Trained checkpoint: a ResNet best_model.pt or a YOLO weights/best.pt (both under runs/<run_name>/)",
    )
    p.add_argument(
        "--resnet-arch",
        default="resnet34",
        choices=RESNET_ARCHS,
        help="Architecture of the ResNet checkpoint (ignored for YOLO), default = %(default)s",
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--img-size", type=int, default=RESNET_RESIZE_SHAPE, help="default = %(default)s")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device("cuda")

    run_inference_and_visualization(
        args.manifest_path, args.model_path, args.resnet_arch, args.output_dir, args.img_size, device
    )
    print(f"Overlays saved to: {args.output_dir / 'visualizations'}")


if __name__ == "__main__":
    main()

"""
Example usage:

python visualize.py --manifest-path dataset/segmented/segments_manifest.csv --model-path runs/resnet34/best_model.pt --resnet-arch resnet34 --output-dir outputs --img-size 224

"""