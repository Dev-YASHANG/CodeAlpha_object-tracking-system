"""
core_vision.py
Independent vision pipeline module: OpenCV capture, YOLO inference, SORT tracking.
All heavy computation is isolated here, keeping main.py clean and async-friendly.
"""

import os
import time
import asyncio
import logging
from typing import Generator, Optional
from dataclasses import dataclass, field
from collections import defaultdict

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger("core_vision")


# ---------------------------------------------------------------------------
# Environment-driven configuration  (all tuneable without touching code)
# ---------------------------------------------------------------------------
DEVICE         = os.getenv("DEVICE", "cpu")          # "cuda" | "cpu"
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.40"))
IOU_THRESHOLD  = float(os.getenv("IOU_THRESHOLD",  "0.45"))
MODEL_PATH     = os.getenv("MODEL_PATH", "models/yolov8n.pt")
INPUT_WIDTH    = int(os.getenv("INPUT_WIDTH", "640"))
INPUT_HEIGHT   = int(os.getenv("INPUT_HEIGHT", "480"))
JPEG_QUALITY   = int(os.getenv("JPEG_QUALITY", "80"))

# ---------------------------------------------------------------------------
# Colour palette – one vivid colour per COCO class index
# ---------------------------------------------------------------------------
_RNG = np.random.default_rng(42)
CLASS_COLORS: dict[int, tuple[int, int, int]] = {}
for i in range(80):
    r, g, b = _RNG.integers(80, 255, size=3)
    CLASS_COLORS[i] = (int(r), int(g), int(b))

def _class_color(cls_id: int) -> tuple[int, int, int]:
    seed = cls_id * 2654435761 & 0xFFFFFFFF
    r = (seed & 0xFF0000) >> 16
    g = (seed & 0x00FF00) >> 8
    b =  seed & 0x0000FF
    return (max(80, r), max(80, g), max(80, b))


# ===========================================================================
# Minimal SORT tracker (Kalman filter + Hungarian algorithm)
# No external dependency – pure numpy implementation.
# ===========================================================================

def _iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Vectorised IoU between two sets of [x1,y1,x2,y2] boxes."""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt   = (bb_gt[..., 2]   - bb_gt[..., 0])   * (bb_gt[..., 3]   - bb_gt[..., 1])
    return inter / (area_test + area_gt - inter + 1e-6)


def _convert_bbox_to_z(bbox):
    w = bbox[2] - bbox[0];  h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0;  y = bbox[1] + h / 2.0
    s = w * h;               r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))


def _convert_x_to_bbox(x, score=None):
    w = np.sqrt(abs(x[2] * x[3]));  h = x[2] / (w + 1e-6)
    if score is None:
        return np.array([x[0] - w / 2.0, x[1] - h / 2.0,
                         x[0] + w / 2.0, x[1] + h / 2.0]).reshape((1, 4))
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0,
                     x[0] + w / 2.0, x[1] + h / 2.0, score]).reshape((1, 5))


class _KalmanBoxTracker:
    count = 0

    def __init__(self, bbox, cls_id: int, cls_name: str):
        from cv2 import KalmanFilter
        self.kf = KalmanFilter(8, 4)
        self.kf.measurementMatrix = np.array(
            [[1,0,0,0,0,0,0,0],[0,1,0,0,0,0,0,0],
             [0,0,1,0,0,0,0,0],[0,0,0,1,0,0,0,0]], np.float32)
        self.kf.transitionMatrix = np.array(
            [[1,0,0,0,1,0,0,0],[0,1,0,0,0,1,0,0],[0,0,1,0,0,0,1,0],
             [0,0,0,1,0,0,0,1],[0,0,0,0,1,0,0,0],[0,0,0,0,0,1,0,0],
             [0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1]], np.float32)
        self.kf.measurementNoiseCov[2:,2:] *= 10.0
        self.kf.measurementNoiseCov *= 1.0
        self.kf.errorCovPost[4:,4:] *= 1000.0
        self.kf.errorCovPost *= 10.0
        self.kf.processNoiseCov[-1,-1] *= 0.01
        self.kf.processNoiseCov[4:,4:] *= 0.01
        z = _convert_bbox_to_z(bbox)
        self.kf.statePost = np.array(
            [z[0,0], z[1,0], z[2,0], z[3,0], 0, 0, 0, 0], np.float32).reshape(-1,1)
        _KalmanBoxTracker.count += 1
        self.id        = _KalmanBoxTracker.count
        self.cls_id    = cls_id
        self.cls_name  = cls_name
        self.hits      = 1
        self.no_losses = 0
        self.history   = []

    def update(self, bbox):
        self.no_losses = 0
        self.hits += 1
        self.history = []
        z = _convert_bbox_to_z(bbox).astype(np.float32)
        self.kf.correct(z)

    def predict(self):
        if self.kf.statePost[6] + self.kf.statePost[2] <= 0:
            self.kf.statePost[6] = 0
        self.kf.predict()
        self.no_losses += 1
        pred = _convert_x_to_bbox(self.kf.statePost)
        self.history.append(pred)
        return self.history[-1]

    def get_state(self):
        return _convert_x_to_bbox(self.kf.statePost)


def _linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """Hungarian algorithm via scipy (falls back to greedy if unavailable)."""
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(r, c)))
    except ImportError:
        # Greedy fallback
        matched = []
        used_rows, used_cols = set(), set()
        indices = np.dstack(np.unravel_index(np.argsort(cost_matrix.ravel()),
                                              cost_matrix.shape))[0]
        for r, c in indices:
            if r not in used_rows and c not in used_cols:
                matched.append([r, c])
                used_rows.add(r); used_cols.add(c)
        return np.array(matched) if matched else np.empty((0, 2), dtype=int)


class SORTTracker:
    """Simple Online and Realtime Tracking (Bewley et al. 2016)."""

    def __init__(self, max_age: int = 15, min_hits: int = 2, iou_threshold: float = 0.3):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: list[_KalmanBoxTracker] = []
        self.frame_count   = 0

    def update(self, detections: list[dict]) -> list[dict]:
        """
        detections: list of {"bbox": [x1,y1,x2,y2], "cls_id": int,
                              "cls_name": str, "conf": float}
        Returns:    list of {"bbox", "track_id", "cls_id", "cls_name", "conf"}
        """
        self.frame_count += 1
        det_boxes = np.array([d["bbox"] for d in detections], dtype=float) \
                    if detections else np.empty((0, 4))

        # --- predict ---
        trks = []
        for t in self.trackers:
            p = t.predict()[0]
            trks.append(p)
        trks = np.array(trks) if trks else np.empty((0, 4))

        # --- associate ---
        matched_idx = np.empty((0, 2), dtype=int)
        unmatched_dets = list(range(len(det_boxes)))
        unmatched_trks = list(range(len(trks)))

        if len(trks) > 0 and len(det_boxes) > 0:
            iou_mat = _iou_batch(det_boxes, trks)
            cost    = 1 - iou_mat
            matched_idx = _linear_assignment(cost)
            if len(matched_idx):
                matched_idx = matched_idx[
                    iou_mat[matched_idx[:,0], matched_idx[:,1]] >= self.iou_threshold]
            unmatched_dets = [d for d in range(len(det_boxes))
                              if d not in matched_idx[:,0]] if len(matched_idx) else list(range(len(det_boxes)))
            unmatched_trks = [t for t in range(len(trks))
                              if t not in matched_idx[:,1]] if len(matched_idx) else list(range(len(trks)))

        # update matched
        for m in matched_idx:
            self.trackers[m[1]].update(det_boxes[m[0]])
            self.trackers[m[1]].cls_id   = detections[m[0]]["cls_id"]
            self.trackers[m[1]].cls_name = detections[m[0]]["cls_name"]

        # create new trackers
        for i in unmatched_dets:
            self.trackers.append(_KalmanBoxTracker(
                det_boxes[i],
                detections[i]["cls_id"],
                detections[i]["cls_name"],
            ))

        # collect outputs and prune dead trackers
        results, survivors = [], []
        for t in self.trackers:
            if t.no_losses > self.max_age:
                continue
            survivors.append(t)
            if t.hits >= self.min_hits or self.frame_count <= self.min_hits:
                bb = t.get_state()[0]
                conf = detections[matched_idx[matched_idx[:,1]==self.trackers.index(t), 0][0]]["conf"] \
                       if len(matched_idx) and t in [self.trackers[m[1]] for m in matched_idx] else 0.0
                results.append({
                    "bbox":     [int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])],
                    "track_id": t.id,
                    "cls_id":   t.cls_id,
                    "cls_name": t.cls_name,
                    "conf":     conf,
                })
        self.trackers = survivors
        return results


# ===========================================================================
# VisionPipeline – wraps capture + detector + tracker
# ===========================================================================

@dataclass
class FrameResult:
    frame_num:   int
    fps:         float
    latency_ms:  float
    track_count: int
    class_counts: dict
    jpeg_bytes:  bytes


class VisionPipeline:
    """
    Thread-safe (GIL-bounded) vision pipeline.
    Call `start()` once, then iterate `frame_generator()`.
    """

    def __init__(self):
        self.cap        = None
        self.model      = None
        self.tracker    = SORTTracker(max_age=15, min_hits=2,
                                      iou_threshold=IOU_THRESHOLD)
        self.source     = 0          # 0 = webcam; str = file path
        self.running    = False
        self.paused     = False
        self.conf_thr   = CONF_THRESHOLD
        self.frame_num  = 0
        self._fps_ts    = time.perf_counter()
        self._fps_val   = 0.0
        self._class_names: list[str] = []

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self):
        try:
            from ultralytics import YOLO
            logger.info("Loading YOLO from %s on device=%s", MODEL_PATH, DEVICE)
            self.model = YOLO(MODEL_PATH)
            self.model.to(DEVICE)
            self._class_names = list(self.model.names.values())
            logger.info("Model loaded – %d classes", len(self._class_names))
        except Exception as exc:
            logger.warning("YOLO load failed (%s). Using mock detector.", exc)
            self.model = None
            self._class_names = ["person", "car", "dog", "cat", "bicycle",
                                  "truck", "bus", "motorcycle", "bird", "horse"]

    # ------------------------------------------------------------------
    # Capture management
    # ------------------------------------------------------------------

    def open_capture(self, source=None):
        if source is not None:
            self.source = source
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  INPUT_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, INPUT_HEIGHT)
        logger.info("Capture opened: source=%s", self.source)

    def close_capture(self):
        if self.cap:
            self.cap.release()
            self.cap = None

    # ------------------------------------------------------------------
    # Inference (real YOLO or mock)
    # ------------------------------------------------------------------

    def _detect(self, frame: np.ndarray) -> list[dict]:
        if self.model is not None:
            results = self.model.predict(
                frame, conf=self.conf_thr, iou=IOU_THRESHOLD,
                device=DEVICE, verbose=False,
            )[0]
            dets = []
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id   = int(box.cls[0])
                cls_name = self._class_names[cls_id] if cls_id < len(self._class_names) else "unknown"
                conf     = float(box.conf[0])
                dets.append({"bbox": [x1, y1, x2, y2],
                             "cls_id": cls_id, "cls_name": cls_name, "conf": conf})
            return dets
        else:
            return self._mock_detect(frame)

    def _mock_detect(self, frame: np.ndarray) -> list[dict]:
        """Deterministic fake detections so the UI works without a GPU/weights."""
        h, w = frame.shape[:2]
        t = time.perf_counter()
        objects = [
            {"cls_id": 0, "cls_name": "person",  "conf": 0.91,
             "bbox": [int(w*0.1 + 30*np.sin(t*0.7)), int(h*0.1),
                      int(w*0.1 + 30*np.sin(t*0.7)) + 80, int(h*0.6)]},
            {"cls_id": 2, "cls_name": "car",     "conf": 0.85,
             "bbox": [int(w*0.5 + 40*np.cos(t*0.5)), int(h*0.5),
                      int(w*0.5 + 40*np.cos(t*0.5)) + 120, int(h*0.85)]},
            {"cls_id": 15, "cls_name": "cat",    "conf": 0.78,
             "bbox": [int(w*0.7), int(h*0.2 + 20*np.sin(t*1.1)),
                      int(w*0.85), int(h*0.2 + 20*np.sin(t*1.1)) + 60]},
        ]
        # filter by conf threshold
        return [o for o in objects if o["conf"] >= self.conf_thr]

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _draw(self, frame: np.ndarray, tracks: list[dict]) -> np.ndarray:
        overlay = frame.copy()
        for tr in tracks:
            x1, y1, x2, y2 = tr["bbox"]
            tid   = tr["track_id"]
            name  = tr["cls_name"]
            conf  = tr["conf"]
            color = _class_color(tr["cls_id"])

            # filled semi-transparent rectangle
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)

        for tr in tracks:
            x1, y1, x2, y2 = tr["bbox"]
            tid   = tr["track_id"]
            name  = tr["cls_name"]
            conf  = tr["conf"]
            color = _class_color(tr["cls_id"])

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"[{tid}] {name} {conf*100:.0f}%"
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ly = max(y1 - 6, th + 4)
            cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 6, ly + bl), color, -1)
            cv2.putText(frame, label, (x1 + 3, ly - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 1, cv2.LINE_AA)

        # FPS watermark
        cv2.putText(frame, f"{self._fps_val:.1f} FPS", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2, cv2.LINE_AA)
        return frame

    # ------------------------------------------------------------------
    # Main generator
    # ------------------------------------------------------------------

    def frame_generator(self) -> Generator[FrameResult, None, None]:
        if self.cap is None or not self.cap.isOpened():
            self.open_capture()

        self.running = True
        self.frame_num = 0

        while self.running:
            if self.paused:
                time.sleep(0.03)
                continue

            t0 = time.perf_counter()
            ret, frame = self.cap.read()
            if not ret:
                # loop video files
                if isinstance(self.source, str):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            self.frame_num += 1
            frame = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))

            # --- inference ---
            t1 = time.perf_counter()
            dets = self._detect(frame)
            latency_ms = (time.perf_counter() - t1) * 1000

            # --- tracking ---
            tracks = self.tracker.update(dets)

            # --- draw ---
            annotated = self._draw(frame, tracks)

            # --- FPS ---
            elapsed = time.perf_counter() - self._fps_ts
            if elapsed > 0:
                self._fps_val = 0.9 * self._fps_val + 0.1 * (1.0 / elapsed)
            self._fps_ts = time.perf_counter()

            # --- class counts ---
            class_counts: dict[str, int] = defaultdict(int)
            for tr in tracks:
                class_counts[tr["cls_name"]] += 1

            # --- encode ---
            _, buf = cv2.imencode(".jpg", annotated,
                                  [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            jpeg_bytes = buf.tobytes()

            # --- diagnostics ---
            logger.info(
                "Frame %5d | latency %6.1f ms | trackers %2d | FPS %5.1f",
                self.frame_num, latency_ms, len(tracks), self._fps_val,
            )

            yield FrameResult(
                frame_num    = self.frame_num,
                fps          = round(self._fps_val, 1),
                latency_ms   = round(latency_ms, 1),
                track_count  = len(tracks),
                class_counts = dict(class_counts),
                jpeg_bytes   = jpeg_bytes,
            )

        self.close_capture()

    def stop(self):
        self.running = False
