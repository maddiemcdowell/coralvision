"""
Coral Reef Segmentor

Segment coral regions from CoralMask images using the CoralSCOP pretrained checkpoint (a coral reef domain specific fine-tuned SAM vit_b model)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from tqdm import tqdm

from utils import ensure_dir, list_images, resolve_device, set_seed


def build_sam_mask_generator(checkpoint, device):
    sam = sam_model_registry["vit_b"](checkpoint=None)
    state_dict = torch.load(checkpoint, map_location="cpu")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("mask_decoder.cate_")}
    sam.load_state_dict(state_dict)
    sam.to(device=device)
    return SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=24,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=500,
    )


def run_segmentation(coralmask_dir, checkpoint, segmented_dir, split, max_images, max_masks_per_image, device, resume=False):
    image_dir = coralmask_dir / split / "images"
    if not image_dir.exists():
        raise FileNotFoundError(f"CoralMask images directory not found: {image_dir}")

    images = list_images(image_dir)
    if not images:
        raise RuntimeError(f"No images found for segmentation in {image_dir}")
    if max_images > 0:
        images = images[:max_images]

    ensure_dir(segmented_dir)
    masks_dir = ensure_dir(segmented_dir / "masks")
    crops_dir = ensure_dir(segmented_dir / "crops")
    metadata_dir = ensure_dir(segmented_dir / "metadata")

    generator = build_sam_mask_generator(checkpoint=checkpoint, device=device)

    all_records = []
    for image_path in tqdm(images, desc="Segmenting CoralMask"):
        existing_meta = metadata_dir / f"{image_path.stem}.json"
        if resume and existing_meta.exists():
            with existing_meta.open("r", encoding="utf-8") as f:
                all_records.extend(json.load(f))
            continue
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        try:
            masks = generator.generate(image_rgb)
        except IndexError:
            masks = []
        masks = sorted(masks, key=lambda m: float(m["area"]), reverse=True)
        if max_masks_per_image > 0:
            masks = masks[:max_masks_per_image]

        img_stem = image_path.stem
        img_mask_dir = ensure_dir(masks_dir / img_stem)
        img_crop_dir = ensure_dir(crops_dir / img_stem)
        img_meta_records = []

        for i, m in enumerate(masks):
            seg = m["segmentation"].astype(np.uint8)
            y_indices, x_indices = np.where(seg > 0)
            if len(y_indices) == 0 or len(x_indices) == 0:
                continue
            y_min, y_max = int(y_indices.min()), int(y_indices.max())
            x_min, x_max = int(x_indices.min()), int(x_indices.max())
            if (y_max - y_min) < 10 or (x_max - x_min) < 10:
                continue

            full_mask_path = img_mask_dir / f"mask_{i:04d}.png"
            cv2.imwrite(str(full_mask_path), (seg * 255).astype(np.uint8))

            crop = image_rgb[y_min : y_max + 1, x_min : x_max + 1].copy()
            seg_crop = seg[y_min : y_max + 1, x_min : x_max + 1]
            crop[seg_crop == 0] = 0
            crop_path = img_crop_dir / f"crop_{i:04d}.png"
            cv2.imwrite(str(crop_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            record = {
                "source_image": str(image_path),
                "image_stem": img_stem,
                "segment_id": i,
                "mask_path": str(full_mask_path),
                "crop_path": str(crop_path),
                "bbox_xyxy": [x_min, y_min, x_max, y_max],
                "area": float(m["area"]),
            }
            img_meta_records.append(record)
            all_records.append(record)

        with (metadata_dir / f"{img_stem}.json").open("w", encoding="utf-8") as f:
            json.dump(img_meta_records, f, indent=2)

    manifest_path = segmented_dir / "segments_manifest.csv"
    pd.DataFrame(all_records).to_csv(manifest_path, index=False)
    return manifest_path


def parse_args():
    p = argparse.ArgumentParser(description="Segment coral regions from CoralMask with CoralSCOP")
    p.add_argument("--coralmask-dir", type=Path, default=Path("CoralMask"))
    p.add_argument("--checkpoint", type=Path, default=Path("vit_b_coralscop.pth"))
    p.add_argument("--segmented-dir", type=Path, default=Path("dataset/segmented"))
    p.add_argument("--split", type=str, default="test", choices=["train", "test"])
    p.add_argument("--max-images", type=int, default=0, help="0 means all images in the split")
    p.add_argument("--max-masks-per-image", type=int, default=30)
    p.add_argument("--device", default="cuda", help="cuda, mps, or cpu (falls back automatically), default = %(default)s")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="skip images that already have metadata in the segmented dir")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    manifest = run_segmentation(
        coralmask_dir=args.coralmask_dir,
        checkpoint=args.checkpoint,
        segmented_dir=args.segmented_dir,
        split=args.split,
        max_images=args.max_images,
        max_masks_per_image=args.max_masks_per_image,
        device=device,
        resume=args.resume,
    )
    print(f"Segmentation manifest: {manifest}")


if __name__ == "__main__":
    main()
