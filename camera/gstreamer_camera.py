"""
ivf_system/camera/gstreamer_camera.py
=======================================
GStreamer-backed camera implementation for Jetson CSI production capture.

RESPONSIBILITY:
  Implement AbstractCamera using cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
  for:
    - CSI cameras  (nvarguscamerasrc — Jetson hardware-accelerated path)
    - RTSP streams (rtspsrc — robust network jitter/reconnect handling)

  This is the PRODUCTION backend. The CSI pipeline below is mandatory per
  the system architecture:

      nvarguscamerasrc ! NVMM ! nvvidconv ! videoconvert ! appsink

RULES:
  - Zero ivf_system imports except HAL exceptions and CameraConfig.
  - Every cv2/GStreamer failure is caught and re-raised as a HAL exception.
    No raw cv2 exception or GStreamer error ever crosses this boundary.
  - read_frame() returns uint8 BGR (height, width, 3), matching
    OpenCVCamera's contract exactly — the AI layer sees one frame format
    regardless of backend.
  - Does NOT fall back to another backend on failure. If the GStreamer
    pipeline cannot be opened, this raises CameraNotFoundError and stops.
    Cross-backend fallback (e.g. CSI → USB) is an application-level policy
    decision, not a HAL driver's responsibility — see ARCHITECTURE
    DECISIONS in the Phase 7 completion notes.
  - Not thread-safe internally. Exactly one CameraThread owns one
    GStreamerCamera instance — never share across threads.

USAGE:
    camera = GStreamerCamera(settings.camera, get_logger("camera"))
    with camera:
        frame = camera.read_frame()
"""

from __future__ import annotations

from typing import Any, Tuple, Union

import cv2
import numpy as np

from ivf_system.config.schema import CameraConfig, CameraSource
from ivf_system.hal.base import AbstractCamera
from ivf_system.hal.exceptions import (
    CameraConfigError,
    CameraFrameError,
    CameraNotFoundError,
)


class GStreamerCamera(AbstractCamera):
    """cv2.VideoCapture(..., cv2.CAP_GSTREAMER)-backed camera.

    Source routing (config.source):
        CSI  → nvarguscamerasrc pipeline (Jetson hardware path)
        RTSP → rtspsrc pipeline (network stream, GStreamer's reconnect
               handling is more robust here than cv2's native RTSP path)
        USB / FILE → rejected at connect() time; use OpenCVCamera instead.

    Requires:
        - OpenCV built with GStreamer support (true for NVIDIA's JetPack
          OpenCV builds; NOT true for a default `pip install opencv-python`
          on a laptop — this is exactly why OpenCVCamera exists for dev).
    """

    def __init__(self, config: CameraConfig, logger: Any) -> None:
        super().__init__(config, logger)
        self._cap: Union["cv2.VideoCapture", None] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def connect(self) -> None:
        if self._config.source not in (CameraSource.CSI, CameraSource.RTSP):
            raise CameraConfigError(
                f"GStreamerCamera does not support source={self._config.source}. "
                "Use OpenCVCamera (backend=opencv) for USB/FILE sources.",
                device=str(self._config.source),
            )

        pipeline = self._build_pipeline()

        try:
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        except cv2.error as exc:
            raise CameraNotFoundError(
                "cv2.VideoCapture raised while opening GStreamer pipeline",
                device=pipeline,
                cause=exc,
            ) from exc

        if not cap.isOpened():
            raise CameraNotFoundError(
                "GStreamer pipeline could not be opened. "
                "Check nvarguscamerasrc availability (CSI) or OpenCV's "
                "GStreamer build support.",
                device=pipeline,
            )

        self._cap = cap
        self._connected = True
        if self._log:
            self._log.info(
                "GStreamerCamera connected",
                extra={
                    "pipeline": pipeline,
                    "resolution": self.resolution,
                    "fps": self.fps,
                },
            )

    def disconnect(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001 — disconnect must never raise
                pass
            self._cap = None
        self._connected = False
        if self._log:
            self._log.info("GStreamerCamera disconnected")

    # ── Frame acquisition ────────────────────────────────────────────────

    def read_frame(self) -> np.ndarray:
        if self._cap is None or not self._connected:
            raise CameraNotFoundError(
                "read_frame() called before connect()",
                device=self.backend_name,
            )

        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraFrameError(
                "GStreamer appsink returned no frame (pipeline stalled "
                "or sensor disconnected)",
                device=self.backend_name,
            )
        return frame

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def fps(self) -> float:
        if self._cap is None:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS))

    @property
    def resolution(self) -> Tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)

    @property
    def backend_name(self) -> str:
        return "gstreamer"

    # ── Internal ─────────────────────────────────────────────────────────

    def _build_pipeline(self) -> str:
        """Build the GStreamer pipeline string for the active source.

        Raises:
            CameraConfigError: source is not CSI or RTSP (guarded in
                connect(), but re-checked here for safety against direct
                unit-test calls to this method).
        """
        if self._config.source == CameraSource.CSI:
            return (
                f"nvarguscamerasrc sensor-id={self._config.sensor_id} "
                f"! video/x-raw(memory:NVMM), "
                f"width={self._config.width}, height={self._config.height}, "
                f"framerate={self._config.fps}/1 "
                f"! nvvidconv flip-method={int(self._config.flip_method)} "
                f"! video/x-raw, format=BGRx "
                f"! videoconvert "
                f"! video/x-raw, format=BGR "
                f"! appsink drop=1 max-buffers={self._config.buffer_size}"
            )

        if self._config.source == CameraSource.RTSP:
            return (
                f"rtspsrc location={self._config.rtsp_url} latency=0 "
                f"! decodebin "
                f"! videoconvert "
                f"! video/x-raw, format=BGR "
                f"! appsink drop=1 max-buffers={self._config.buffer_size}"
            )

        raise CameraConfigError(
            f"_build_pipeline: unsupported source={self._config.source}"
        )