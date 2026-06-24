"""
ivf_system/ai/detector.py
==========================
YOLOv8 sperm detection wrapper.

RESPONSIBILITY:
  Wrap the validated ultralytics.YOLO model with the exact parameters
  confirmed in pipeline.py:

      detection_model.track(
          source=...,
          tracker="bytetrack.yaml",
          conf=0.6,
          imgsz=256,
          persist=True,
          verbose=False,
          vid_stride=2
      )

  In the live-frame production path the model is called frame-by-frame
  via predict() (not the file-based .track() generator used in the
  research notebook).  ByteTrack persistence is maintained across calls
  because ultralytics keeps internal tracker state when persist=True and
  the same model instance is reused.

RULES:
  - Zero IVF business logic.  Detection only — no scoring, no filtering.
  - Returns List[RawDetection] typed dicts.  No ultralytics types leak
    upward — the tracker receives only plain Python dicts.
  - ROI margin filtering is intentionally NOT applied here.  The
    TrajectoryTracker owns all spatial filtering decisions so the
    detector remains a pure "what does YOLO see right now?" component.
  - TensorRT export is handled lazily: if the .engine file does not
    exist when the model is requested on Jetson, it is exported once
    from the .pt file.  On laptop (dry_run or non-Jetson), the .pt file
    is used directly.
  - Not thread-safe internally — one instance per AIThread.

VALIDATED PARAMETERS (from pipeline.py — DO NOT change without
re-running the research validation notebook):
    conf_threshold : 0.6
    imgsz          : 256
    tracker        : "bytetrack.yaml"
    persist        : True
    vid_stride     : 2   ← reproduced by the caller skipping every 2nd frame

DATA CONTRACT:
    RawDetection = {
        "track_id" : int,           # ByteTrack persistent ID
        "bbox_xyxy": [x1,y1,x2,y2],# absolute pixel coordinates
        "cx"       : float,         # centroid x
        "cy"       : float,         # centroid y
        "w"        : float,         # box width  (x2-x1)
        "h"        : float,         # box height (y2-y1)
        "conf"     : float,         # detection confidence [0,1]
    }
    A detection with no track_id (id not yet assigned by ByteTrack) is
    silently dropped — we only care about tracked objects.

USAGE:
    detector = YOLOv8Detector(config=settings.detection, logger=get_logger("detection"))
    detector.load()   # must be called once before detect()

    raw: list[dict] = detector.detect(frame)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from ivf_system.config.schema import DetectionConfig


# ─────────────────────────────────────────────────────────────────────────────
# TYPE ALIAS  (structural, not enforced at runtime)
# ─────────────────────────────────────────────────────────────────────────────

# Each element of the list returned by detect():
#   track_id  : int
#   bbox_xyxy : list[float]   [x1, y1, x2, y2]
#   cx, cy    : float
#   w, h      : float
#   conf      : float
RawDetection = dict


class YOLOv8Detector:
    """YOLOv8 + ByteTrack detection wrapper for the IVF pipeline.

    Wraps ultralytics.YOLO in a clean interface that:
      - Accepts a single BGR numpy frame from CameraThread.
      - Returns a list of RawDetection dicts with no ultralytics types.
      - Maintains ByteTrack state across calls via persist=True on the
        same model instance (this is how ultralytics tracks across
        individual predict() calls rather than a file-based generator).

    Args:
        config:  DetectionConfig from AppSettings.
        logger:  Optional logging.Logger.
    """

    def __init__(self, config: DetectionConfig, logger: Optional[Any] = None) -> None:
        self._config = config
        self._log    = logger
        self._model  = None       # Loaded lazily in load()
        self._loaded = False

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load (or export + load) the YOLO model.

        On Jetson: if a TensorRT .engine file exists at the same path with
        the .engine extension, it is used directly.  Otherwise the .pt file
        is exported to TensorRT FP16 once and the resulting .engine is used.

        On laptop (no GPU / no TensorRT): the .pt file is used as-is via
        ultralytics' CPU/CUDA path.

        Raises:
            FileNotFoundError: Neither .pt nor .engine model file exists.
            RuntimeError:      TensorRT export fails.
        """
        # Import here so the rest of the system can import this module
        # even if ultralytics is not installed (e.g. in config-layer tests).
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics package is required for YOLOv8Detector. "
                "Install it with: pip install ultralytics"
            ) from exc

        pt_path     = self._config.model_path
        engine_path = pt_path.with_suffix(".engine")

        if engine_path.exists():
            model_to_load = engine_path
            backend = "tensorrt"
        elif pt_path.exists():
            # Check whether TensorRT is available (Jetson production path).
            if self._tensorrt_available():
                if self._log:
                    self._log.info(
                        "Exporting YOLOv8 to TensorRT FP16 — this runs once only",
                        extra={"pt": str(pt_path), "engine": str(engine_path)},
                    )
                try:
                    tmp = YOLO(str(pt_path))
                    tmp.export(
                        format="engine",
                        device=0,
                        imgsz=self._config.imgsz,
                        half=True,
                    )
                    if not engine_path.exists():
                        raise RuntimeError(
                            f"TensorRT export completed but {engine_path} was not created. "
                            "Check ultralytics export output."
                        )
                    model_to_load = engine_path
                    backend = "tensorrt"
                except Exception as exc:
                    if self._log:
                        self._log.warning(
                            "TensorRT export failed — falling back to .pt",
                            extra={"error": str(exc)},
                        )
                    model_to_load = pt_path
                    backend = "pytorch"
            else:
                model_to_load = pt_path
                backend = "pytorch"
        else:
            raise FileNotFoundError(
                f"YOLOv8Detector: no model file found at {pt_path} or {engine_path}. "
                "Ensure the model weights are present before starting."
            )

        self._model  = YOLO(str(model_to_load))
        self._loaded = True

        if self._log:
            self._log.info(
                "YOLOv8Detector loaded",
                extra={
                    "model": str(model_to_load),
                    "backend": backend,
                    "conf_threshold": self._config.conf_threshold,
                    "imgsz": self._config.imgsz,
                },
            )

    def unload(self) -> None:
        """Release the model.  Safe to call even if load() was not called."""
        self._model  = None
        self._loaded = False
        if self._log:
            self._log.info("YOLOv8Detector unloaded")

    # ── Inference ─────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[RawDetection]:
        """Run detection + tracking on one BGR frame.

        Uses ultralytics .track() in single-frame mode with persist=True
        so ByteTrack IDs are maintained across successive calls on the same
        model instance — exactly as the research pipeline achieved via the
        file-based .track(stream=True) generator.

        Args:
            frame:  uint8 BGR numpy array (height, width, 3).

        Returns:
            List of RawDetection dicts.  Empty list if no tracked sperm
            found (no boxes, or ByteTrack has not yet assigned IDs).

        Raises:
            RuntimeError: load() was not called first.
        """
        if not self._loaded or self._model is None:
            raise RuntimeError(
                "YOLOv8Detector.detect() called before load(). "
                "Call detector.load() once during AIThread.on_setup()."
            )

        # ultralytics .track() with persist=True on a single frame maintains
        # ByteTrack state across calls, reproducing the research pipeline's
        # file-generator behavior for live frames.
        results = self._model.track(
            source=frame,
            conf=self._config.conf_threshold,
            imgsz=self._config.imgsz,
            tracker=self._config.tracker,
            persist=True,
            verbose=False,
        )

        if not results or results[0].boxes is None or results[0].boxes.id is None:
            return []

        boxes = results[0].boxes.xyxy.cpu().numpy()   # shape (N, 4)
        ids   = results[0].boxes.id.cpu().numpy()     # shape (N,)
        confs = results[0].boxes.conf.cpu().numpy()   # shape (N,)

        detections: List[RawDetection] = []
        for box, tid, conf in zip(boxes, ids, confs):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            w  = x2 - x1
            h  = y2 - y1
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            detections.append({
                "track_id":  int(tid),
                "bbox_xyxy": [x1, y1, x2, y2],
                "cx":        cx,
                "cy":        cy,
                "w":         w,
                "h":         h,
                "conf":      float(conf),
            })

        return detections

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ── Internal ─────────────────────────────────────────────────────────

    @staticmethod
    def _tensorrt_available() -> bool:
        """Return True if TensorRT is importable (Jetson production path)."""
        try:
            import tensorrt  # noqa: F401
            return True
        except ImportError:
            return False

    def __repr__(self) -> str:
        return (
            f"YOLOv8Detector("
            f"model={self._config.model_path.name}, "
            f"loaded={self._loaded}, "
            f"conf={self._config.conf_threshold}, "
            f"imgsz={self._config.imgsz})"
        )