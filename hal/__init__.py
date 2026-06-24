"""
ivf_system/hal
===============
Hardware Abstraction Layer for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from base.py or exceptions.py submodules.

    from ivf_system.hal import AbstractCamera, AbstractStage, AbstractLaser
    from ivf_system.hal import HardwareError, CameraNotFoundError, ...

Purpose:
    Defines the hardware-independent contracts (ABCs) that every concrete
    driver — camera, stage, laser — must implement, plus the exception
    vocabulary used to report hardware failures.  No subsystem above the
    HAL boundary (AI, robotics, GUI) may import a hardware library
    (pyserial, cv2, gi.repository) directly; everything flows through
    these abstractions.

Concrete implementations:
    Cameras  → ivf_system.camera     (OpenCVCamera, GStreamerCamera, NullCamera)   [Phase 7]
    Stage    → ivf_system.robotics   (SerialStage, DryRunStage)                    [Phase 14]
    Laser    → ivf_system.robotics   (SerialLaser, DryRunLaser)                    [Phase 14]

Usage (application layer):
    camera: AbstractCamera = OpenCVCamera(settings.camera, get_logger("camera"))
    with camera:
        frame = camera.read_frame()

Exception handling:
    try:
        camera.connect()
    except CameraNotFoundError as exc:
        log.error("Camera unavailable", extra={"device": exc.device})
"""

from ivf_system.hal.base import (
    AbstractCamera,
    AbstractStage,
    AbstractLaser,
)
from ivf_system.hal.exceptions import (
    HardwareError,
    CameraError,
    CameraNotFoundError,
    CameraFrameError,
    CameraConfigError,
    StageError,
    StageNotConnectedError,
    StageOutOfBoundsError,
    StageACKTimeoutError,
    StageHomingError,
    LaserError,
    LaserNotConnectedError,
    LaserNotReadyError,
    LaserACKTimeoutError,
)

__all__ = [
    # Abstract contracts
    "AbstractCamera",
    "AbstractStage",
    "AbstractLaser",
    # Base exception
    "HardwareError",
    # Camera exceptions
    "CameraError",
    "CameraNotFoundError",
    "CameraFrameError",
    "CameraConfigError",
    # Stage exceptions
    "StageError",
    "StageNotConnectedError",
    "StageOutOfBoundsError",
    "StageACKTimeoutError",
    "StageHomingError",
    # Laser exceptions
    "LaserError",
    "LaserNotConnectedError",
    "LaserNotReadyError",
    "LaserACKTimeoutError",
]