"""
ivf_system/camera/camera_factory.py
=====================================
Single construction point for camera backends.

RESPONSIBILITY:
  Decide which concrete AbstractCamera implementation to build, based on
  the dry_run flag and the configured backend. This is the ONLY place in
  the codebase permitted to instantiate NullCamera, OpenCVCamera, or
  GStreamerCamera directly.

RULES:
  - dry_run ALWAYS wins. If dry_run=True, NullCamera is returned regardless
    of config.backend. This is a deliberate safety invariant — no config
    combination may bypass dry-run mode and reach real hardware.
  - No other module may import OpenCVCamera / GStreamerCamera / NullCamera
    and construct one directly. CameraThread, tests, and the
    ApplicationManager all go through build_camera().
  - Pure function — no state, no side effects beyond constructing the
    object (connect() is NOT called here; lifecycle remains the caller's
    responsibility, per AbstractCamera's documented contract).
  - Takes CameraConfig + dry_run directly (not the full AppSettings) to
    avoid coupling the camera package to the root config model. The
    caller (ApplicationManager) is responsible for unpacking
    settings.camera and settings.dry_run.

USAGE:
    from ivf_system.camera import build_camera

    camera = build_camera(
        config=settings.camera,
        dry_run=settings.dry_run,
        logger=get_logger("camera"),
    )
    with camera:
        frame = camera.read_frame()
"""

from __future__ import annotations

from typing import Any

from ivf_system.camera.gstreamer_camera import GStreamerCamera
from ivf_system.camera.null_camera import NullCamera
from ivf_system.camera.opencv_camera import OpenCVCamera
from ivf_system.config.schema import CameraBackend, CameraConfig
from ivf_system.hal.base import AbstractCamera
from ivf_system.hal.exceptions import CameraConfigError


def build_camera(
    config: CameraConfig,
    dry_run: bool,
    logger: Any,
) -> AbstractCamera:
    """Construct the correct AbstractCamera implementation.

    Selection order:
        1. dry_run=True              → NullCamera   (always, unconditionally)
        2. config.backend=OPENCV     → OpenCVCamera
        3. config.backend=GSTREAMER  → GStreamerCamera

    Args:
        config:   The camera section of AppSettings.
        dry_run:  The global AppSettings.dry_run flag. When True, no
                  hardware backend is ever constructed.
        logger:   A logging.Logger (typically get_logger("camera")),
                  passed through to the concrete backend unchanged.

    Returns:
        An unconnected AbstractCamera instance. Caller must still call
        connect() (or use it as a context manager) before reading frames.

    Raises:
        CameraConfigError: config.backend is not a recognized CameraBackend.
                            (Should be unreachable — Pydantic validates this
                            enum at config-load time — but handled here
                            defensively rather than falling through silently.)
    """
    if dry_run:
        if logger:
            logger.info(
                "build_camera: dry_run=True — constructing NullCamera "
                "(no hardware backend will be touched)",
                extra={"configured_backend": config.backend.value},
            )
        return NullCamera(config, logger)

    if config.backend == CameraBackend.OPENCV:
        return OpenCVCamera(config, logger)

    if config.backend == CameraBackend.GSTREAMER:
        return GStreamerCamera(config, logger)

    raise CameraConfigError(
        f"build_camera: unrecognized backend={config.backend!r}"
    )