"""
ivf_system/camera/opencv_camera.py
====================================
OpenCV-backed camera implementation for laptop/development use.

RESPONSIBILITY:
  Implement AbstractCamera using cv2.VideoCapture for:
    - USB cameras       (V4L2 device index)
    - Pre-recorded video files (.mp4 / .avi) — dataset replay / demo
    - RTSP network streams

  This backend is for DEVELOPMENT ONLY. Production CSI capture on Jetson
  uses GStreamerCamera (nvarguscamerasrc), never this class.

RULES:
  - Zero ivf_system imports except HAL exceptions and CameraConfig
    (config values are read, never mutated).
  - Every cv2 exception or failure return is caught here and re-raised as
    a HAL exception. No raw cv2 exception ever crosses this boundary.
  - read_frame() returns uint8 BGR (height, width, 3) — cv2's native
    format, so no color conversion is needed here.
  - Not thread-safe internally. Exactly one CameraThread owns one
    OpenCVCamera instance — never share across threads.

USAGE:
    camera = OpenCVCamera(settings.camera, get_logger("camera"))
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


class OpenCVCamera(AbstractCamera):
    """cv2.VideoCapture-backed camera for USB / file / RTSP sources.

    Source routing (config.source):
        USB  → cv2.VideoCapture(config.usb_index)
        FILE → cv2.VideoCapture(config.file_path)
        RTSP → cv2.VideoCapture(config.rtsp_url)
        CSI  → rejected at connect() time; CSI requires GStreamerCamera.

    Resolution/FPS requests (width/height/fps) are best-effort hints —
    many V4L2/RTSP sources ignore them silently. Always verify actual
    values via `.resolution` / `.fps` after connect(), never assume the
    config values were honored.
    """

    def __init__(self, config: CameraConfig, logger: Any) -> None:
        super().__init__(config, logger)
        self._cap: Union["cv2.VideoCapture", None] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def connect(self) -> None:
        if self._config.source == CameraSource.CSI:
            raise CameraConfigError(
                "OpenCVCamera does not support CSI source. "
                "Use GStreamerCamera (backend=gstreamer) for CSI capture.",
                device=f"sensor_id={self._config.sensor_id}",
            )

        source = self._resolve_source()

        try:
            cap = cv2.VideoCapture(source)
        except cv2.error as exc:
            raise CameraNotFoundError(
                "cv2.VideoCapture raised while opening source",
                device=str(source),
                cause=exc,
            ) from exc

        if not cap.isOpened():
            raise CameraNotFoundError(
                "cv2.VideoCapture could not open source",
                device=str(source),
            )

        # Best-effort hints — not guaranteed by every backend/driver.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
        cap.set(cv2.CAP_PROP_FPS, self._config.fps)

        self._cap = cap
        self._connected = True
        if self._log:
            self._log.info(
                "OpenCVCamera connected",
                extra={
                    "source": str(source),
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
            self._log.info("OpenCVCamera disconnected")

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
                "cv2.VideoCapture.read() failed (stalled pipeline or EOF)",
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
        return "opencv"

    # ── Internal ─────────────────────────────────────────────────────────

    def _resolve_source(self) -> Union[int, str]:
        """Map CameraConfig.source to the value cv2.VideoCapture expects.

        Raises:
            CameraConfigError: source is not one OpenCVCamera supports.
        """
        if self._config.source == CameraSource.USB:
            return self._config.usb_index
        if self._config.source == CameraSource.FILE:
            return self._config.file_path
        if self._config.source == CameraSource.RTSP:
            return self._config.rtsp_url
        raise CameraConfigError(
            f"Unsupported source for OpenCVCamera: {self._config.source}"
        )