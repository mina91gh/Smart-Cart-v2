# 🛒 Smart Cart

Smart shopping cart using custom YOLOv8 training, object tracking, and basket-zone detection.

The system detects products placed inside a basket zone on camera and updates the shopping cart and total price in real time — no barcode scanning required.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

## Demo

![Smart Cart demo](Smart-Cart.gif)

## How It Works

1. The webcam (or an RTSP camera) captures live video frames.
2. YOLOv8 detects objects in real time.
3. ByteTrack assigns tracking IDs to detected objects.
4. A lightweight re-ID pass reduces ID switching between frames.
5. The system checks whether an object overlaps the basket zone.
6. If the object stays inside the zone for several frames, it is added to the cart.
7. If the object leaves the zone for several frames, it is removed from the cart.
8. The total price is updated automatically.

## Features

- Real-time detection with a custom-trained YOLOv8 model
- ByteTrack multi-object tracking + re-ID to reduce double counting
- Debounced basket-zone logic (configurable frame thresholds)
- Live cart and total-price overlay with real FPS
- Webcam **or** RTSP camera support
- Everything tunable from a single `config.yaml`
- Unit tests for the core logic

## Project Structure

```
Smart-Cart-v2/
├── main.py               # detection + tracking + cart pipeline
├── train_model.py        # training script (CLI options)
├── cart.py               # cart state machine (debounced add/remove, total)
├── zone.py               # basket-zone overlap geometry
├── tracking.py           # re-ID helpers
├── config.py             # config.yaml loader
├── config.yaml           # all tunable settings
├── data.yaml             # dataset config for training
├── prices.json           # sample product prices
├── tests/                # pytest tests for the core logic
├── requirements.txt      # runtime dependencies
└── requirements-dev.txt  # + test dependencies
```

## Setup

Requires Python 3.10+ (64-bit).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

### Model weights

The trained weights (`best.pt`) are **not** stored in this repository. Either:

- train your own model (see [Training](#training)), or
- download `best.pt` from the GitHub Releases page and place it in the project root.

### Dataset

The dataset is **not** stored in this repository either. Download the Roboflow export
([Smart Cart dataset](https://universe.roboflow.com/minas-workspace-7ul6p/smart-cart-hbyec/dataset/2),
CC BY 4.0) and place its `train/`, `valid/` and `test/` folders under `dataset/`:

```
dataset/
├── train/
├── valid/
└── test/
```

`data.yaml` already points at these paths.

## Configuration

All tunable values live in `config.yaml`:

| Key | Description |
|---|---|
| `camera.source` | Webcam index (`0`, `1`, ...) or an RTSP URL |
| `camera.width` / `height` | Capture resolution |
| `camera.flip` | Mirror the frame (handy for a facing webcam) |
| `model.weights` | Trained weights file |
| `model.conf` / `iou` | Detection confidence and NMS IoU thresholds |
| `model.tracker` | Ultralytics tracker config (`bytetrack.yaml`) |
| `zone` | Basket-zone rectangle `[x1, y1, x2, y2]` in pixels — recalibrate for your camera layout |
| `allowed_items` | Classes the cart cares about |
| `cart.min_inside_frames` | Frames inside the zone before an item is added |
| `cart.min_outside_frames` | Frames outside the zone before an item is removed |
| `cart.max_distance` | Re-ID match radius in pixels |
| `cart.inside_overlap_ratio` | Fraction of the box that must overlap the zone |
| `prices_file` | JSON file mapping class names to prices |

## Running

```bash
python main.py                # uses config.yaml in the current directory
python main.py --config path/to/config.yaml
```

Press **ESC** or close the window to quit cleanly.

## Training

```bash
python train_model.py                          # defaults: 70 epochs, imgsz 640, batch 8
python train_model.py --epochs 100 --batch 16  # override anything
```

The best weights are saved under `runs/detect/train/weights/best.pt` — copy them
next to `main.py` (or update `model.weights` in `config.yaml`).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Roadmap

- [ ] FastAPI dashboard + database-backed cart and product catalog
- [ ] Receipt generation and transaction history
- [ ] Camera abstraction with automatic RTSP reconnection
- [ ] Multi-camera / multi-basket support
- [ ] TensorRT quantization for edge deployment (Jetson / Raspberry Pi)
- [ ] Docker + CI

## Author

**Mina Gh.** · [GitHub](https://github.com/mina91gh)
