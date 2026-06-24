"""
ivf_system/hal/exceptions.py
=============================
Hardware Abstraction Layer exception hierarchy.

RESPONSIBILITY:
  Define a stable, implementation-independent exception vocabulary for all
  hardware interactions in the IVF system.

RULES:
  - All concrete hardware implementations (camera, stage, laser) MUST catch
    low-level library exceptions (SerialException, cv2.error, OSError, etc.)
    and re-raise as one of the exceptions defined here.
  - All code above the HAL (AI, robotics, GUI) MUST catch only HAL exceptions.
    Never let pyserial or cv2 exceptions leak above this boundary.
  - Zero imports from any other ivf_system package (no circular deps).
  - Zero imports from hardware libraries (pyserial, cv2, etc.).

HIERARCHY:
    HardwareError                   ← base for all HAL errors
    ├── CameraError                 ← camera acquisition failures
    │   ├── CameraNotFoundError     ← device not present / not openable
    │   ├── CameraFrameError        ← frame read failed
    │   └── CameraConfigError       ← invalid resolution, fps, backend
    ├── StageError                  ← XY robotic stage failures
    │   ├── StageNotConnectedError  ← serial port not open
    │   ├── StageOutOfBoundsError   ← requested position exceeds travel limits
    │   ├── StageACKTimeoutError    ← STM32 did not acknowledge command
    │   └── StageHomingError        ← homing sequence failed
    └── LaserError                  ← laser/micromanipulation tool failures
        ├── LaserNotConnectedError  ← serial port not open
        ├── LaserNotReadyError      ← warm-up not complete
        └── LaserACKTimeoutError    ← STM32 did not acknowledge fire command
"""

from __future__ import annotations

from typing import Optional


# ─────────────────────────────────────────────
# BASE
# ─────────────────────────────────────────────

class HardwareError(RuntimeError):
    """Base class for all HAL hardware errors.

    All hardware exceptions inherit from this so callers can catch the
    entire HAL error family with a single ``except HardwareError`` clause.

    Args:
        message:   Human-readable description of what failed.
        device:    Optional device identifier (port name, sensor id, etc.)
                   for structured logging.
        cause:     Original low-level exception (pyserial, cv2, OSError, etc.)
                   preserved as ``__cause__`` via ``raise X from cause``.
    """

    def __init__(
        self,
        message: str,
        *,
        device: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.device = device
        self.cause  = cause

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.device:
            parts.append(f"device={self.device!r}")
        if self.cause:
            parts.append(f"cause={type(self.cause).__name__}: {self.cause}")
        return "  ".join(parts)


# ─────────────────────────────────────────────
# CAMERA EXCEPTIONS
# ─────────────────────────────────────────────

class CameraError(HardwareError):
    """Base for all camera acquisition errors."""


class CameraNotFoundError(CameraError):
    """Camera device not present or not openable.

    Raised when:
    - CSI sensor_id does not exist on this Jetson unit.
    - USB device index not found (V4L2 device missing).
    - Video file path does not exist.
    - RTSP stream refused connection.
    """


class CameraFrameError(CameraError):
    """Frame read failed during active capture.

    Raised when:
    - cv2.VideoCapture.read() returns (False, None).
    - GStreamer appsink pull_sample() returns None (pipeline stalled).
    - Decoded frame has wrong shape or dtype.
    """


class CameraConfigError(CameraError):
    """Camera configuration is invalid or unsupported by the backend.

    Raised when:
    - Requested resolution is rejected by the driver.
    - GStreamer backend requested but nvarguscamerasrc is not available.
    - Backend/source combination is invalid (e.g., FILE + GStreamer).
    """


# ─────────────────────────────────────────────
# STAGE EXCEPTIONS
# ─────────────────────────────────────────────

class StageError(HardwareError):
    """Base for all XY robotic stage errors."""


class StageNotConnectedError(StageError):
    """Operation attempted before serial port is open.

    Raised when a move or home command is issued before ``connect()``
    has been called successfully.
    """


class StageOutOfBoundsError(StageError):
    """Requested position exceeds machine travel limits.

    Args:
        x_mm:      Requested X position in millimetres.
        y_mm:      Requested Y position in millimetres.
        limit_x:   Maximum allowed X travel.
        limit_y:   Maximum allowed Y travel.
    """

    def __init__(
        self,
        message: str,
        *,
        x_mm: float,
        y_mm: float,
        limit_x: float,
        limit_y: float,
        device: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message, device=device, cause=cause)
        self.x_mm    = x_mm
        self.y_mm    = y_mm
        self.limit_x = limit_x
        self.limit_y = limit_y

    def __str__(self) -> str:
        return (
            f"{super().__str__()}  "
            f"requested=({self.x_mm:.3f}, {self.y_mm:.3f}) mm  "
            f"limits=({self.limit_x:.1f}, {self.limit_y:.1f}) mm"
        )


class StageACKTimeoutError(StageError):
    """STM32 did not acknowledge a move command within the configured timeout.

    This indicates a UART communication failure or STM32 firmware lockup.
    The ApplicationManager should trigger STAGE_EMERGENCY_STOP on this error.
    """


class StageHomingError(StageError):
    """Homing sequence failed to complete.

    Raised when:
    - End-stop switch not triggered within expected travel distance.
    - STM32 returned an error code during homing.
    - ACK timeout during homing sequence.
    """


# ─────────────────────────────────────────────
# LASER EXCEPTIONS
# ─────────────────────────────────────────────

class LaserError(HardwareError):
    """Base for all laser/micromanipulation tool errors."""


class LaserNotConnectedError(LaserError):
    """Fire command issued before serial port is open."""


class LaserNotReadyError(LaserError):
    """Fire command issued before warm-up is complete.

    Check ``AbstractLaser.is_ready`` before calling ``fire()``.
    """


class LaserACKTimeoutError(LaserError):
    """STM32 did not acknowledge the laser fire command.

    This is a critical error in a clinical context.
    The session should be paused and the operator notified.
    """