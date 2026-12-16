# CatMac: Cat Breed Detection with YOLOv8

A real-time object detector that finds cats in a photo and identifies their
breed across **12 classes**. Trained from scratch with YOLOv8n and exported to
TensorFlow Lite for on-device inference.

![Example detections](assets/examples.jpg)

## Results

YOLOv8n (3.0M parameters) trained from random initialization for 50 epochs at
640×640 on ~1,700 labelled images.

| Split | Images | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | --- | --- | --- | --- | --- |
| Validation | 476 | 0.72 | 0.73 | 0.79 | 0.59 |
| **Test (held out)** | 238 | 0.69 | 0.76 | **0.80** | 0.60 |

The strongest classes are Birman, Persian, Bombay and Siamese (~0.8 recall).
The visually similar spotted/ticked breeds (Abyssinian, Bengal, Egyptian Mau)
are the main source of confusion, as the confusion matrix shows. Metrics were
still climbing at epoch 50, so longer training or starting from COCO-pretrained
weights (`yolov8n.pt`) is the obvious next step.

<p>
  <img src="assets/results.png" width="62%" alt="Training curves">
  <img src="assets/confusion_matrix_normalized.png" width="36%" alt="Normalized confusion matrix">
</p>

Full per-epoch metrics: [`assets/results.csv`](assets/results.csv).

## Quick start

```bash
pip install -r requirements.txt

python predict.py samples/                 # every image in a folder
python predict.py my_cat.jpg --show        # open the annotated result
#   samples/maine_coon.jpg: Maine_Coon (92%)
#   samples/sphynx.jpg: Sphynx (97%)
```

Annotated images are written to `runs/detect/predict*/`.

## Training

1. Download the [Roboflow Cat Breeds dataset](https://universe.roboflow.com/cat-breed/cat-breeds-2n7zk)
   (v3, YOLOv8 format) and unzip it into `datasets/cat-breeds/`.
2. Train (use `--device mps` on Apple Silicon or `--device cpu` without a GPU):

```bash
python train.py --epochs 50 --device 0
```

The original run took ~13 minutes on a single NVIDIA GPU.

## Export for mobile

```bash
python export.py --format tflite --half    # weights/best_float16.tflite (included)
python export.py --format onnx
python export.py --format coreml           # iOS / macOS
```

## Project layout

| Path | Purpose |
| --- | --- |
| `train.py` | Train YOLOv8n from scratch on the dataset in `data.yaml` |
| `predict.py` | Run detection on images or folders |
| `export.py` | Export to TFLite / ONNX / Core ML / SavedModel |
| `data.yaml` | Dataset paths and the 12 class names |
| `weights/best.pt` | Trained PyTorch weights (6 MB) |
| `weights/best_float16.tflite` | Mobile-ready TFLite model (6 MB) |
| `samples/` | Test images |

## Classes

Abyssinian · Bengal · Birman · Bombay · British Shorthair · Egyptian Mau ·
Maine Coon · Persian · Ragdoll · Russian Blue · Siamese · Sphynx

## Credits

- Dataset: [Cat Breeds](https://universe.roboflow.com/cat-breed/cat-breeds-2n7zk)
  by a Roboflow Universe user, licensed CC BY 4.0.
- Model and training framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
