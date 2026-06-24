"""
ivf_system/camera
==================
Concrete camera backends for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import the concrete backend modules directly — always go through
build_camera(), except in unit tests that need to construct a specific
backend deliberately (e.g. testing GStreamerCamera's pipeline string).

    from ivf_system.camera import build_camera

Boot sequence (application_manager.py only):
    camera = build_camera(
        config=settings.camera,
        dry_run=settings.dry_run,
        logger=get_logger("camera"),
    )

Thread injection pattern:
    camera_thread = CameraThread(camera=camera, frame_queue=registry.frame_queue)

Backend map:
    dry_run=True                       → NullCamera      (no hardware, ever)
    backend=opencv,    source=usb/file/rtsp → OpenCVCamera
    backend=gstreamer, source=csi/rtsp      → GStreamerCamera

Frame contract (enforced identically by every backend):
    read_frame() returns a uint8 BGR numpy array of shape
    (height, width, 3). The AI layer (Phase 8) never knows which backend
    produced the frame.

Concrete classes are re-exported for type hints and targeted unit tests
ONLY — production code should call build_camera(), not these directly.
"""

from ivf_system.camera.camera_factory import build_camera
from ivf_system.camera.gstreamer_camera import GStreamerCamera
from ivf_system.camera.null_camera import NullCamera
from ivf_system.camera.opencv_camera import OpenCVCamera

__all__ = [
    # Factory — use this in production code
    "build_camera",
    # Concrete backends — type hints / targeted tests only
    "NullCamera",
    "OpenCVCamera",
    "GStreamerCamera",
]