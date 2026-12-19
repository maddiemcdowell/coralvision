# CoralVision Pipeline

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 1) Segment coral regions with CoralSCOP

```bash
python segment.py \
  --coralmask-dir "CoralMask" \
  --checkpoint "vit_b_coralscop.pth" \
  --segmented-dir "dataset/segmented" \
  --split test \
```

### 2) Split the BHD dataset into train/val/test

```bash
python cls_utils.py --raw_dir "BHD" --data_dir ./dataset
```

### 3) ResNet classification

```bash
python resnet_classifier.py -dd ./dataset -a resnet34 -r resnet34_baseline
```

### 4) YOLO classification

```bash
python yolo_classifier.py -dd ./dataset -m yolo11n-cls.pt -r yolo11n_baseline

# evaluate a trained checkpoint only
python yolo_classifier.py -dd ./dataset -m runs/yolo11n_baseline/weights/best.pt --eval_only -r yolo11n_eval
```

### 5) Overlay health predictions on the segmented images

Pass the checkpoint of whichever model had the best accuracy in `metrics.txt`. ResNet vs YOLO is detected automatically; for a ResNet checkpoint set `--resnet-arch` to the architecture that was trained.

```bash
python visualize.py \
  --manifest-path "dataset/segmented/segments_manifest.csv" \
  --model-path "runs/resnet34_baseline/best_model.pt" \
  --resnet-arch resnet34 \
  --output-dir "outputs"
```

## Class-color mapping for final overlays

- Healthy → Green
- Bleached → Yellow
- Dead → Red
