"""
ivf_system/hal/base.py
========================
Abstract base classes for all hardware interfaces in the IVF system.

RESPONSIBILITY:
  Define the contracts that every concrete hardware implementation must fulfil.
  Zero I/O.  Zero library imports (pyserial, cv2, gi.repository, etc.).
  Pure interface definitions with documented method contracts.

RULES:
  - Every concrete hardware class (OpenCVCamera, GStreamerCamera, SerialStage,
    DryRunStage, SerialLaser, DryRunLaser) MUST inherit from exactly one of
    these ABCs.
  - ABCs enforce context manager protocol (__enter__/__exit__) so hardware
    is always released deterministically, even on exception.
  - ABCs enforce connect()/disconnect() lifecycle methods so the
    ApplicationManager can orchestrate hardware startup/shutdown in order.
  - No ivf_system imports except HAL exceptions (no circular deps).

CLASSES:
  AbstractCamera   — Frame acquisition interface
  AbstractStage    — XY robotic stage interface
  AbstractLaser    — Laser/micromanipulation tool interface

USAGE (concrete implementation):
    class OpenCVCamera(AbstractCamera):
        def connect(self) -> None:
            self._cap = cv2.VideoCapture(self._source)
            if not self._cap.isOpened():
                raise CameraNotFoundError("Could not open video source", device=str(self._source))

        def read_frame(self) -> np.ndarray:
            ok, frame = self._cap.read()
            if not ok:
                raise CameraFrameError("Frame read failed", device=str(self._source))
            return frame

        # ... etc.

USAGE (application layer):
    camera: AbstractCamera = OpenCVCamera(settings.camera, logger)
    with camera:                    # calls connect() / disconnect()
        frame = camera.read_frame()

USAGE (dry run / testing):
    camera: AbstractCamera = NullCamera(settings.camera, logger)
    stage:  AbstractStage  = DryRunStage(settings.stage,  logger)
    laser:  AbstractLaser  = DryRunLaser(settings.laser,  logger)
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, Optional, Tuple

import numpy as np

from ivf_system.hal.exceptions import (
    CameraError,
    HardwareError,
    LaserError,
    StageError,
)

if TYPE_CHECKING:
    # Avoid importing config at module level — no circular deps.
    # Type hints only; erased at runtime.
    from ivf_system.config.schema import CameraConfig, LaserConfig, StageConfig


# ─────────────────────────────────────────────
# ABSTRACT CAMERA
# ─────────────────────────────────────────────

class AbstractCamera(abc.ABC):
    """Contract for all camera backends.

    Implementations:
        OpenCVCamera    — Laptop/USB/file development (Phase 7)
        GStreamerCamera — Jetson CSI production pipeline (Phase 7)
        NullCamera      — Silent no-op for dry_run / unit tests (Phase 7)

    Lifecycle (enforced by ApplicationManager):
        camera.connect()               # or:  with camera:
        frame = camera.read_frame()    #          frame = camera.read_frame()
        camera.disconnect()            #      (auto-disconnect on exit)

    Frame contract:
        read_frame() always returns a uint8 BGR numpy array of shape
        (height, width, 3).  Backends are responsible for converting their
        native format to this contract.  The AI layer never knows about
        NVMM buffers, GStreamer samples, or VideoCapture internals.
    """

    def __init__(self, config: "CameraConfig", logger: Any) -> None:
        self._config    = config
        self._log       = logger
        self._connected = False

    # ── Lifecycle ─────────────────────────────────────────────────────────

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the camera device and prepare for frame acquisition.

        Raises:
            CameraNotFoundError: Device not present or not openable.
            CameraConfigError:   Configuration rejected by the driver.
        """

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Release the camera device and all associated resources.

        Must be idempotent — safe to call even if connect() was never called
        or already failed.  Never raises.
        """

    # ── Frame acquisition ─────────────────────────────────────────────────

    @abc.abstractmethod
    def read_frame(self) -> np.ndarray:
        """Read the next frame from the camera.

        Blocks until a frame is available.

        Returns:
            uint8 BGR numpy array of shape (height, width, 3).

        Raises:
            CameraFrameError:      Frame read failed (stalled pipeline, EOF).
            CameraNotFoundError:   Device disconnected during acquisition.
        """

    # ── Properties ────────────────────────────────────────────────────────

    @property
    @abc.abstractmethod
    def fps(self) -> float:
        """Actual frames-per-second of the active capture stream."""

    @property
    @abc.abstractmethod
    def resolution(self) -> Tuple[int, int]:
        """Active resolution as (width, height) in pixels."""

    @property
    def is_connected(self) -> bool:
        """True if connect() succeeded and disconnect() has not been called."""
        return self._connected

    @property
    def backend_name(self) -> str:
        """Human-readable backend identifier for logging.

        Override in subclasses to return e.g. 'opencv', 'gstreamer', 'null'.
        """
        return self.__class__.__name__

    # ── Context manager ───────────────────────────────────────────────────

    def __enter__(self) -> "AbstractCamera":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"backend={self.backend_name!r}, "
            f"connected={self._connected})"
        )


# ─────────────────────────────────────────────
# ABSTRACT STAGE
# ─────────────────────────────────────────────

class AbstractStage(abc.ABC):
    """Contract for the XY C-Beam robotic stage.

    Implementations:
        SerialStage  — Live STM32 UART control via pyserial (Phase 14)
        DryRunStage  — Silent no-op; logs commands without moving (Phase 14)

    Coordinate system:
        All positions are in millimetres from the home position.
        X = horizontal axis, Y = vertical axis.
        Origin (0.0, 0.0) = home (end-stop switches).
        Positive X = right, Positive Y = away from operator.

    Lifecycle:
        stage.connect()                      # open serial port, optionally home
        stage.move_to(x_mm=12.3, y_mm=8.7)  # absolute move
        stage.disconnect()                   # close serial port

    Thread safety:
        move_to() and home() are blocking calls — they return only after
        the STM32 ACK is received (or timeout raises StageACKTimeoutError).
        They must only be called from the dedicated Stage thread.
        Never call from the AI thread or GUI thread.
    """

    def __init__(self, config: "StageConfig", logger: Any) -> None:
        self._config    = config
        self._log       = logger
        self._connected = False
        self._position  = (0.0, 0.0)   # (x_mm, y_mm), updated after each move

    # ── Lifecycle ─────────────────────────────────────────────────────────

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the serial port and optionally run homing.

        Raises:
            StageNotConnectedError: Serial port not found or not openable.
            StageHomingError:       Homing sequence failed (if home_on_startup=True).
        """

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close the serial port.  Idempotent.  Never raises."""

    # ── Motion ────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def move_to(self, x_mm: float, y_mm: float) -> None:
        """Move stage to an absolute position and wait for completion.

        Args:
            x_mm: Target X position in millimetres from home.
            y_mm: Target Y position in millimetres from home.

        Raises:
            StageNotConnectedError:  connect() not called.
            StageOutOfBoundsError:   Position exceeds max_travel_x/y_mm.
            StageACKTimeoutError:    STM32 did not ACK within ack_timeout_ms.
        """

    @abc.abstractmethod
    def home(self) -> None:
        """Run the homing sequence and wait for completion.

        Moves stage to the end-stop switches and resets position to (0.0, 0.0).

        Raises:
            StageNotConnectedError: connect() not called.
            StageHomingError:       Homing failed (end-stop not reached, timeout).
        """

    @abc.abstractmethod
    def emergency_stop(self) -> None:
        """Send an immediate hard stop command.

        Best-effort: does not raise even if the serial port is broken.
        Called by the watchdog and STAGE_EMERGENCY_STOP event handler.
        """

    # ── Coordinate conversion helpers ─────────────────────────────────────

    def pixel_to_stage(self, px: float, py: float) -> Tuple[float, float]:
        """Convert image pixel coordinates to stage millimetre coordinates.

        Uses the calibration values from StageConfig.
        This is a pure calculation — does not move the stage.

        Args:
            px: Pixel X coordinate (from detection centroid).
            py: Pixel Y coordinate (from detection centroid).

        Returns:
            (x_mm, y_mm) stage coordinates.
        """
        x_mm = px * self._config.mm_per_pixel_x
        y_mm = py * self._config.mm_per_pixel_y
        return x_mm, y_mm

    def is_within_bounds(self, x_mm: float, y_mm: float) -> bool:
        """Return True if (x_mm, y_mm) is within machine travel limits."""
        return (
            0.0 <= x_mm <= self._config.max_travel_x_mm
            and 0.0 <= y_mm <= self._config.max_travel_y_mm
        )

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def position(self) -> Tuple[float, float]:
        """Last known stage position (x_mm, y_mm).

        Updated after every successful move_to() or home() call.
        Not queried from hardware in real-time (no polling).
        """
        return self._position

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ── Context manager ───────────────────────────────────────────────────

    def __enter__(self) -> "AbstractStage":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        x, y = self._position
        return (
            f"{self.__class__.__name__}("
            f"connected={self._connected}, "
            f"position=({x:.3f}, {y:.3f}) mm)"
        )


# ─────────────────────────────────────────────
# ABSTRACT LASER
# ─────────────────────────────────────────────

class AbstractLaser(abc.ABC):
    """Contract for the laser/micromanipulation selection tool.

    Implementations:
        SerialLaser  — Live STM32 UART control via pyserial (Phase 14)
        DryRunLaser  — Silent no-op; logs fire commands without firing (Phase 14)

    Safety model:
        - fire() MUST raise LaserNotReadyError if warm-up is incomplete.
        - fire() MUST raise LaserNotConnectedError if connect() not called.
        - The ApplicationManager checks laser.is_ready before allowing
          any fire command from the AI or operator.

    Lifecycle:
        laser.connect()    # open serial port, begin warm-up
        laser.fire()       # send pulse (blocks until ACK)
        laser.disconnect() # close serial port
    """

    def __init__(self, config: "LaserConfig", logger: Any) -> None:
        self._config    = config
        self._log       = logger
        self._connected = False
        self._ready     = False
        self._fire_count = 0

    # ── Lifecycle ─────────────────────────────────────────────────────────

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the serial port and begin warm-up sequence.

        Raises:
            LaserNotConnectedError: Serial port not found or not openable.
        """

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close the serial port.  Idempotent.  Never raises."""

    # ── Control ───────────────────────────────────────────────────────────

    @abc.abstractmethod
    def fire(self) -> None:
        """Send a laser pulse of ``pulse_duration_ms`` milliseconds.

        Blocks until the STM32 ACK is received.

        Raises:
            LaserNotConnectedError: connect() not called.
            LaserNotReadyError:     Warm-up not complete (check is_ready first).
            LaserACKTimeoutError:   STM32 did not acknowledge the fire command.
        """

    @abc.abstractmethod
    def wait_until_ready(self, timeout_s: float = 10.0) -> None:
        """Block until the laser warm-up is complete or timeout expires.

        Args:
            timeout_s: Maximum seconds to wait.

        Raises:
            LaserNotConnectedError: connect() not called.
            LaserNotReadyError:     Timeout expired before warm-up completed.
        """

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_ready(self) -> bool:
        """True if warm-up is complete and laser can safely fire."""
        return self._ready

    @property
    def fire_count(self) -> int:
        """Total number of times fire() has been called this session."""
        return self._fire_count

    @property
    def enabled(self) -> bool:
        """Whether the laser is enabled in configuration."""
        return self._config.enabled

    # ── Context manager ───────────────────────────────────────────────────

    def __enter__(self) -> "AbstractLaser":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"connected={self._connected}, "
            f"ready={self._ready}, "
            f"fires={self._fire_count})"
        )