"""Smart Cart — real-time object detection and basket-zone tracking.

Combines YOLOv8 detection, ByteTrack multi-object tracking, a light
re-identification pass and a debounced basket-zone state machine to keep a
shopping cart and total price up to date in real time.

Usage:
    python main.py                              # uses config.yaml
    python main.py --config path/to/config.yaml
"""

import argparse
import json
import logging
import os
import time

import cv2

from cart import Cart
from config import load_config
from tracking import find_similar_track
from ultralytics import YOLO
from zone import overlap_ratio

log = logging.getLogger("smart-cart")


# ============================================
# SETUP HELPERS
# ============================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (default: config.yaml next to this script)",
    )
    return parser.parse_args()


def setup_logging(level="INFO"):
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def resolve_path(base_dir, path):
    """Resolve a path from the config relative to the config file's directory."""
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir, path)


def open_camera(camera_cfg):
    """Open the configured camera source (webcam index or RTSP URL)."""
    source = camera_cfg.get("source", 0)

    if isinstance(source, str) and not source.isdigit():
        log.info("Opening RTSP camera: %s", source)
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        log.info("Opening webcam index: %s", source)
        cap = cv2.VideoCapture(int(source))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source: {source!r}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_cfg.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_cfg.get("height", 720))
    return cap


# ============================================
# DRAWING
# ============================================

def draw_overlay(frame, detections, zone, cart, fps):
    """Draw bounding boxes, the basket zone and the cart panel."""
    for x1, y1, x2, y2, track_id, label, ratio, now_inside in detections:
        color = (0, 255, 0) if now_inside else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 5, (0, 0, 255), -1)

        cv2.putText(
            frame,
            f"{label} | ID:{track_id}",
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"{int(ratio * 100)}%",
            (x1, y2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
        )

    # basket zone
    zx1, zy1, zx2, zy2 = zone
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 255, 255), 3)
    cv2.putText(
        frame,
        "BASKET ZONE",
        (zx1, max(zy1 - 10, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    # cart panel
    y = 30
    cv2.putText(
        frame,
        "SHOPPING CART",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
    )
    y += 40

    for label, count in cart.items.items():
        if count > 0:
            price = cart.prices.get(label, 0)
            cv2.putText(
                frame,
                f"{label}: {count} x ${price}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            y += 35

    cv2.putText(
        frame,
        f"TOTAL: ${cart.total()}",
        (20, y + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (1050, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return frame


# ============================================
# MAIN PIPELINE
# ============================================

def run(cfg):
    base_dir = cfg.pop("_config_dir", os.getcwd())
    setup_logging(cfg.get("logging", {}).get("level", "INFO"))

    # prices
    prices_path = resolve_path(base_dir, cfg.get("prices_file", "prices.json"))
    with open(prices_path, "r", encoding="utf-8") as f:
        prices = json.load(f)
    log.info("Loaded %d prices from %s", len(prices), prices_path)

    # model
    model_cfg = cfg.get("model", {})
    weights = resolve_path(base_dir, model_cfg.get("weights", "best.pt"))
    log.info("Loading model: %s", weights)
    model = YOLO(weights)

    # camera
    camera_cfg = cfg.get("camera", {})
    cap = open_camera(camera_cfg)
    flip = camera_cfg.get("flip", True)

    # cart logic
    zone = tuple(cfg.get("zone", (180, 150, 650, 700)))
    allowed_items = set(cfg.get("allowed_items", []))
    cart_cfg = cfg.get("cart", {})
    cart = Cart(
        prices,
        min_inside_frames=cart_cfg.get("min_inside_frames", 5),
        min_outside_frames=cart_cfg.get("min_outside_frames", 12),
    )
    max_distance = cart_cfg.get("max_distance", 80)
    inside_ratio = cart_cfg.get("inside_overlap_ratio", 0.20)

    last_positions = {}
    fps = 0.0

    log.info("Starting main loop (ESC or close the window to quit)")

    try:
        while True:
            t0 = time.time()

            ret, frame = cap.read()
            if not ret:
                log.error("Failed to read frame - camera disconnected?")
                break

            if flip:
                frame = cv2.flip(frame, 1)

            # ====================================
            # YOLO TRACKING
            # ====================================

            results = model.track(
                frame,
                persist=True,
                tracker=model_cfg.get("tracker", "bytetrack.yaml"),
                conf=model_cfg.get("conf", 0.85),
                iou=model_cfg.get("iou", 0.5),
                verbose=False,
            )

            detections = []

            for r in results:
                boxes = r.boxes
                if boxes.id is None:
                    continue

                for box, track_id, cls in zip(boxes.xyxy, boxes.id, boxes.cls):
                    x1, y1, x2, y2 = map(int, box)
                    track_id = int(track_id)
                    label = model.names[int(cls)]

                    if label not in allowed_items:
                        continue

                    center = ((x1 + x2) // 2, (y1 + y2) // 2)

                    # ============================
                    # SIMPLE RE-ID
                    # ============================

                    similar_id = find_similar_track(
                        center, label, last_positions, max_distance
                    )
                    if similar_id is not None:
                        track_id = similar_id

                    last_positions[track_id] = {
                        "center": center,
                        "label": label,
                    }

                    # ============================
                    # OVERLAP CHECK + CART UPDATE
                    # ============================

                    ratio = overlap_ratio((x1, y1, x2, y2), zone)
                    now_inside = ratio > inside_ratio

                    action = cart.update(track_id, label, now_inside)
                    if action:
                        kind, item = action
                        log.info("%s %s", item, kind)

                    detections.append(
                        (x1, y1, x2, y2, track_id, label, ratio, now_inside)
                    )

            # ====================================
            # DISPLAY
            # ====================================

            frame = draw_overlay(frame, detections, zone, cart, fps)
            cv2.imshow("Smart Cart", frame)

            key = cv2.waitKey(1)
            if key == 27:  # ESC
                log.info("ESC pressed - shutting down")
                break
            if cv2.getWindowProperty("Smart Cart", cv2.WND_PROP_VISIBLE) < 1:
                log.info("Window closed - shutting down")
                break

            # real (smoothed) FPS, not the camera's nominal frame rate
            fps = 0.9 * fps + 0.1 * (1.0 / max(time.time() - t0, 1e-6))

    finally:
        cap.release()
        cv2.destroyAllWindows()
        log.info("Camera released - bye!")


def main():
    args = parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
