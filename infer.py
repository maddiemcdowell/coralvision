import argparse
from pathlib import Path
import cv2
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import models, transforms
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

from utils import CLASS_COLORS, REVERSE_CLASS_DICT, ensure_dir, list_images, resolve_device

RESNET_RESIZE_SHAPE = 256


eval_transform = transforms.Compose([
    transforms.Resize((RESNET_RESIZE_SHAPE, RESNET_RESIZE_SHAPE)),
    transforms.ToTensor(),
])


def build_sam_mask_generator(checkpoint: Path, device: torch.device):
    sam = sam_model_registry["vit_b"](checkpoint=None)
    state_dict = torch.load(checkpoint, map_location="cpu")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("mask_decoder.cate_")}
    sam.load_state_dict(state_dict)
    sam.to(device=device)
    sam.eval()

    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.72,
        stability_score_thresh=0.78,
        box_nms_thresh=0.7,
        crop_n_layers=0,
        min_mask_region_area=400,
    )

# load best performing ResNet-101 classifier
def load_resnet101(weights_path: Path, device: torch.device, num_classes: int):
    model = models.resnet101(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.to(device)
    model.eval()
    return model


def extract_crop(image_rgb: np.ndarray, seg: np.ndarray, mask_background: bool = True) -> Image.Image | None:
    y_indices, x_indices = np.where(seg > 0)
    if len(y_indices) == 0 or len(x_indices) == 0:
        return None

    y_min, y_max = int(y_indices.min()), int(y_indices.max())
    x_min, x_max = int(x_indices.min()), int(x_indices.max())
    if (y_max - y_min) < 10 or (x_max - x_min) < 10:
        return None

    crop = image_rgb[y_min : y_max + 1, x_min : x_max + 1].copy()
    if mask_background:
        seg_crop = seg[y_min : y_max + 1, x_min : x_max + 1]
        crop[seg_crop == 0] = 0

    return Image.fromarray(crop)


def process_image(
    image_path: Path,
    generator,
    classifier,
    device: torch.device,
    output_dir: Path,
    max_masks: int,
    mask_background: bool,
):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"Skipping unreadable image: {image_path}")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_h, img_w = image_rgb.shape[:2]
    total_area = img_h * img_w

    try:
        masks = generator.generate(image_rgb)
    except IndexError:
        masks = []

    # show larger masks first
    masks = sorted(masks, key=lambda m: float(m["area"]), reverse=True)
    if max_masks > 0:
        masks = masks[:max_masks]

    overlay = image_rgb.copy()
    painted = np.zeros((img_h, img_w), dtype=bool)
    counts = {name: 0 for name in REVERSE_CLASS_DICT.values()}

    with torch.no_grad():
        for m in masks:
            if m["area"] > 0.90 * total_area:
                continue

            seg = m["segmentation"].astype(np.uint8)
            mask_bool = (seg > 0) & (~painted)
            if mask_bool.sum() < 100:
                continue

            crop_pil = extract_crop(image_rgb, seg, mask_background=mask_background)
            if crop_pil is None:
                continue

            input_tensor = eval_transform(crop_pil).unsqueeze(0).to(device)
            probs = torch.softmax(classifier(input_tensor), dim=1)[0]
            pred_idx = torch.argmax(probs, dim=0).item()

            label = REVERSE_CLASS_DICT[pred_idx]
            color = np.array(CLASS_COLORS[label], dtype=np.uint8)

            overlay[mask_bool] = (0.50 * overlay[mask_bool] + 0.50 * color).astype(np.uint8)
            painted |= mask_bool
            counts[label] += 1

    final_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)


    header_bar = np.full((55, img_w, 3), 255, dtype=np.uint8)
    summary = ", ".join(f"{k}: {v}" for k, v in counts.items())
    title = f"{image_path.name} | resnet101 ({summary})"
    cv2.putText(header_bar, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 0, 0), 2, cv2.LINE_AA)

    footer_bar = np.full((45, img_w, 3), 255, dtype=np.uint8)
    legend = "Healthy: (0, 200, 0) | Bleached: (230, 220, 40) | Dead: (220, 50, 50)"
    cv2.putText(footer_bar, legend, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    canvas = np.vstack([header_bar, final_bgr, footer_bar])
    out_path = output_dir / f"{image_path.stem}_pred.png"
    cv2.imwrite(str(out_path), canvas)
    print(f"Saved {out_path} -> {summary}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, default=None, help="Path to a single image, optional")
    p.add_argument("--coralmask-dir", type=Path, default=Path("CoralMask"))
    p.add_argument("--split", type=str, default="test", choices=["train", "test"])
    p.add_argument("--checkpoint", type=Path, default=Path("vit_b_coralscop.pth"))
    p.add_argument("--classifier", type=Path, default=Path("runs/resnet101_baseline/best_model.pt"))
    p.add_argument("--output-dir", type=Path, default=Path("runs/resnet101_baseline/predictions"))
    p.add_argument("--max-images", type=int, default=3, help="Number of test images to run (0 = all)")
    p.add_argument("--max-masks", type=int, default=0, help="0 = no cap (detect all colonies)")
    p.add_argument("--no-mask-bg", action="store_true", help="Keep full bounding-box background instead of blacking out outside polygon")
    p.add_argument("--device", default="cpu", help="Device to run inference on")
    args = p.parse_args()

    device = torch.device(resolve_device(args.device))
    print(f"Using device: {device}")

    ensure_dir(args.output_dir)
    generator = build_sam_mask_generator(args.checkpoint, device)
    classifier = load_resnet101(args.classifier, device, num_classes=len(REVERSE_CLASS_DICT))

    if args.image is not None:
        images = [args.image]
    else:
        images = list_images(args.coralmask_dir / args.split / "images")
        if args.max_images > 0:
            images = images[:args.max_images]

    for img_path in images:
        process_image(
            img_path,
            generator,
            classifier,
            device,
            args.output_dir,
            args.max_masks,
            mask_background=not args.no_mask_bg,
        )


if __name__ == "__main__":
    main()