"""
ivf_system/robotics/stage_controller.py
=========================================
Concrete implementation of AbstractStage for the C-Beam XY robotic stage
controlled via an STM32 over UART.

RESPONSIBILITY:
  Own ALL motion control for the XY stage.  Nothing else in this codebase
  may command the stage to move — not LaserController, not the AI layer,
  not the GUI.  All movement goes through this class.

ARCHITECTURE:
  Layer: Robotics Layer
  Depends on:
    AbstractUART     (hal/abstract_uart.py)   — injected; never constructed here
    AbstractStage    (hal/base.py)            — implemented here
    StageConfig      (config/schema.py)       — injected at construction
    EventBus         (events/event_bus.py)    — optional; injected at construction
    HAL exceptions   (hal/exceptions.py)      — propagated upward unchanged

  StageController does NOT own coordinate conversion.  Callers must
  pass millimetre values that are already converted and bounds-checked
  using CoordinateTransform.  move_to() enforces a final bounds check
  as a safety net but is not the primary enforcement point.

UART PROTOCOL (from abstract_uart.py):
  MOVE {x:.3f} {y:.3f}\n  → OK\n (command accepted)
                           → REACHED\n (position reached, movement complete)
                           → ERROR\n  (command rejected by STM32)
  HOME\n                   → OK\n
                           → REACHED\n
  STOP\n                   → OK\n  (best-effort; may arrive late or not at all)

TWO-PHASE ACKNOWLEDGEMENT:
  Every motion command (MOVE, HOME) requires TWO reads from the UART:
    Phase 1: OK    — command syntax accepted; motor is starting to move
    Phase 2: REACHED — motor has stopped at the target position

  Each phase has its own timeout:
    ACK timeout   : settings.stage.ack_timeout_ms  (default 200 ms)
                    Time to receive OK after sending the command.
    REACHED timeout: derived from worst-case travel time
                    = (max_travel_x_mm + max_travel_y_mm) / max_speed_mm_s * 2
                    Applied only after OK is received.

  If either read times out, the corresponding exception is raised.
  If the STM32 sends ERROR instead of OK, StageACKTimeoutError is raised
  (protocol violation — the STM32 rejected a bounds-valid command).

EMERGENCY STOP CONTRACT:
  emergency_stop() is BEST-EFFORT and MUST NEVER RAISE.
  It is called by the watchdog from a different thread, possibly while
  the stage lock is held by a concurrent move_to().  The lock is NOT
  acquired in emergency_stop() — STOP must reach the wire immediately
  even if another thread is mid-protocol.

THREAD SAFETY:
  _lock (threading.Lock) protects _position, _connected, and any
  multi-step UART exchange in move_to() and home().
  emergency_stop() deliberately bypasses _lock — see contract above.
  position (read-only property) acquires _lock for a safe snapshot.

EVENTS PUBLISHED (all defined in event_types.py):
  STAGE_MOVE_STARTED     — payload: x_mm, y_mm, from_x, from_y
  STAGE_MOVE_COMPLETED   — payload: x_mm, y_mm, duration_ms
  STAGE_MOVE_FAILED      — payload: x_mm, y_mm, error
  STAGE_HOMED            — payload: (empty)
  STAGE_EMERGENCY_STOP   — payload: reason

USAGE:
    uart  = SerialUART(port=settings.stage.port, ...)
    stage = StageController(
        config=settings.stage,
        uart=uart,
        event_bus=bus,
        logger=get_logger("stage"),
    )
    stage.connect()

    # From the robotics/task layer only (never from GUI or AI threads):
    stage.move_to(x_mm=12.345, y_mm=8.700)
    stage.home()
    stage.emergency_stop()   # called by watchdog on fault

    stage.disconnect()
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any, Optional, Tuple

from ivf_system.hal.base import AbstractStage
from ivf_system.hal.exceptions import (
    HardwareError,
    StageACKTimeoutError,
    StageHomingError,
    StageNotConnectedError,
    StageOutOfBoundsError,
)

if TYPE_CHECKING:
    from ivf_system.config.schema import StageConfig
    from ivf_system.events.event_bus import EventBus
    from ivf_system.events.event_types import EventType
    from ivf_system.hal.abstract_uart import AbstractUART


class StageController(AbstractStage):
    """Concrete XY stage driver: AbstractStage over AbstractUART.

    One instance per application.  Lives for the duration of the process.
    connect() / disconnect() called by ApplicationManager at boot/shutdown.
    move_to() / home() called exclusively from the Stage thread.
    emergency_stop() called by the watchdog from any thread.

    Args:
        config:     StageConfig from AppSettings.
        uart:       An already-constructed AbstractUART implementation
                    (SerialUART in production, MockUART in tests).
                    connect() has NOT been called on it yet —
                    StageController.connect() calls uart.connect() itself.
        event_bus:  Optional EventBus.  If None, events are silently dropped.
                    Pass None only in unit tests.
        logger:     Optional logging.Logger from the logging factory.
    """

    def __init__(
        self,
        config: "StageConfig",
        uart: "AbstractUART",
        event_bus: Optional["EventBus"] = None,
        logger: Optional[Any] = None,
    ) -> None:
        super().__init__(config=config, logger=logger)
        self._uart      = uart
        self._bus       = event_bus
        self._lock      = threading.Lock()

        # Derived timeouts — computed once from config
        self._ack_timeout_s: float = config.ack_timeout_ms / 1000.0

        # Worst-case travel in seconds (full diagonal) × 2 safety margin
        # Used as REACHED timeout after OK is received.
        max_travel_s = (
            (config.max_travel_x_mm + config.max_travel_y_mm) / config.max_speed_mm_s
        )
        self._reached_timeout_s: float = max_travel_s * 2.0

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open the UART port and optionally run homing.

        Calls uart.connect() first, then homes if
        settings.stage.home_on_startup is True.

        Raises:
            StageNotConnectedError: UART port cannot be opened.
            StageHomingError:       Homing failed (if home_on_startup=True).
        """
        with self._lock:
            if self._connected:
                return   # idempotent

            try:
                self._uart.connect()
            except HardwareError:
                raise
            except Exception as exc:
                raise StageNotConnectedError(
                    f"Stage UART connect failed: {exc}",
                    device=self._config.port,
                    cause=exc,
                ) from exc

            self._connected = True

        if self._log:
            self._log.info(
                "StageController connected",
                extra={"port": self._config.port},
            )

        if self._config.home_on_startup:
            self.home()

    def disconnect(self) -> None:
        """Close the UART port.  Idempotent.  Never raises."""
        with self._lock:
            if not self._connected:
                return
            try:
                self._uart.disconnect()
            except Exception:
                pass   # best-effort
            self._connected = False

        if self._log:
            self._log.info("StageController disconnected")

    # ── Motion — the ONLY place in the codebase that sends MOVE/HOME ──────

    def move_to(self, x_mm: float, y_mm: float) -> None:
        """Move the stage to an absolute position and block until REACHED.

        Protocol:
            send MOVE x y  →  read OK (ack_timeout)  →  read REACHED (reached_timeout)

        Args:
            x_mm: Target X in millimetres from home (0 ≤ x ≤ max_travel_x_mm).
            y_mm: Target Y in millimetres from home (0 ≤ y ≤ max_travel_y_mm).

        Raises:
            StageNotConnectedError: connect() not called.
            StageOutOfBoundsError:  Position outside travel limits.
            StageACKTimeoutError:   OK not received within ack_timeout_ms,
                                    or STM32 returned ERROR, or REACHED not
                                    received within the derived travel timeout.
        """
        with self._lock:
            self._require_connected("move_to")
            self._check_bounds(x_mm, y_mm)

            from_x, from_y = self._position
            t_start = time.monotonic()

        self._publish(
            "STAGE_MOVE_STARTED",
            {"x_mm": x_mm, "y_mm": y_mm, "from_x": from_x, "from_y": from_y},
        )

        if self._log:
            self._log.info(
                "Stage move started",
                extra={"x_mm": x_mm, "y_mm": y_mm},
            )

        try:
            with self._lock:
                # ── Phase 1: Send MOVE, wait for OK ───────────────────────
                self._uart.cmd_move(x_mm, y_mm)
                self._expect_ok(command=f"MOVE {x_mm:.3f} {y_mm:.3f}")

                # ── Phase 2: Wait for REACHED ──────────────────────────────
                self._expect_reached(command="MOVE")

                # ── Update position on success ─────────────────────────────
                self._position = (x_mm, y_mm)

        except (StageACKTimeoutError, StageOutOfBoundsError, StageNotConnectedError):
            duration_ms = (time.monotonic() - t_start) * 1000.0
            self._publish(
                "STAGE_MOVE_FAILED",
                {"x_mm": x_mm, "y_mm": y_mm, "duration_ms": round(duration_ms, 1)},
            )
            raise

        except HardwareError as exc:
            duration_ms = (time.monotonic() - t_start) * 1000.0
            self._publish(
                "STAGE_MOVE_FAILED",
                {"x_mm": x_mm, "y_mm": y_mm, "error": str(exc),
                 "duration_ms": round(duration_ms, 1)},
            )
            raise

        duration_ms = (time.monotonic() - t_start) * 1000.0

        if self._log:
            self._log.info(
                "Stage move completed",
                extra={
                    "x_mm": x_mm,
                    "y_mm": y_mm,
                    "duration_ms": round(duration_ms, 1),
                },
            )

        self._publish(
            "STAGE_MOVE_COMPLETED",
            {"x_mm": x_mm, "y_mm": y_mm, "duration_ms": round(duration_ms, 1)},
        )

    def home(self) -> None:
        """Run the homing sequence and block until REACHED.

        Resets the known position to (0.0, 0.0) after success.

        Raises:
            StageNotConnectedError: connect() not called.
            StageHomingError:       OK not received, STM32 returned ERROR,
                                    or REACHED not received within timeout.
        """
        with self._lock:
            self._require_connected("home")

        if self._log:
            self._log.info("Stage homing started")

        try:
            with self._lock:
                self._uart.cmd_home()

                # Phase 1: OK
                ok = self._uart.read_line(timeout_s=self._ack_timeout_s)
                if ok is None:
                    raise StageHomingError(
                        "HOME command timed out waiting for OK",
                        device=self._config.port,
                    )
                if ok.upper() == "ERROR":
                    raise StageHomingError(
                        "STM32 returned ERROR for HOME command",
                        device=self._config.port,
                    )
                if ok.upper() != "OK":
                    raise StageHomingError(
                        f"Unexpected response to HOME: {ok!r}",
                        device=self._config.port,
                    )

                # Phase 2: REACHED
                reached = self._uart.read_line(timeout_s=self._reached_timeout_s)
                if reached is None:
                    raise StageHomingError(
                        "HOME timed out waiting for REACHED",
                        device=self._config.port,
                    )
                if reached.upper() != "REACHED":
                    raise StageHomingError(
                        f"Unexpected homing completion response: {reached!r}",
                        device=self._config.port,
                    )

                self._position = (0.0, 0.0)

        except StageHomingError:
            raise
        except HardwareError as exc:
            raise StageHomingError(
                f"Homing failed due to hardware error: {exc}",
                device=self._config.port,
                cause=exc,
            ) from exc

        if self._log:
            self._log.info("Stage homing complete — position reset to (0.0, 0.0)")

        self._publish("STAGE_HOMED", {})

    def emergency_stop(self) -> None:
        """Send STOP immediately.  Best-effort — NEVER raises.

        Deliberately does NOT acquire _lock.  This method is called by the
        watchdog from an arbitrary thread, possibly while move_to() is
        blocking on a read_line() inside the lock.  Acquiring the lock here
        would deadlock.  The UART driver's own internal lock ensures the
        STOP bytes reach the wire without racing with an in-flight MOVE.
        """
        try:
            self._uart.cmd_stop()
        except Exception:
            # Even if the UART is broken, we must not raise here.
            pass

        if self._log:
            try:
                self._log.error("Stage EMERGENCY STOP sent")
            except Exception:
                pass

        self._publish("STAGE_EMERGENCY_STOP", {"reason": "emergency_stop() called"})

    # ── Read-only position property (GUI-safe) ────────────────────────────

    @property
    def position(self) -> Tuple[float, float]:
        """Last known stage position (x_mm, y_mm). Thread-safe read."""
        with self._lock:
            return self._position

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    # ── Internal helpers ──────────────────────────────────────────────────

    def _require_connected(self, operation: str) -> None:
        """Raise StageNotConnectedError if not connected.  Call under lock."""
        if not self._connected:
            raise StageNotConnectedError(
                f"StageController.{operation}() called before connect()",
                device=self._config.port,
            )

    def _check_bounds(self, x_mm: float, y_mm: float) -> None:
        """Raise StageOutOfBoundsError if outside travel envelope.  Call under lock."""
        if not self.is_within_bounds(x_mm, y_mm):
            raise StageOutOfBoundsError(
                f"Position ({x_mm:.3f}, {y_mm:.3f}) mm exceeds stage travel limits",
                x_mm=x_mm,
                y_mm=y_mm,
                limit_x=self._config.max_travel_x_mm,
                limit_y=self._config.max_travel_y_mm,
                device=self._config.port,
            )

    def _expect_ok(self, command: str) -> None:
        """Read one line and verify it is 'OK'.  Raise on timeout or ERROR.

        Must be called while _lock is held (inside move_to / home).

        Args:
            command: Human-readable command name for error messages.

        Raises:
            StageACKTimeoutError: Timeout or ERROR response.
        """
        response = self._uart.read_line(timeout_s=self._ack_timeout_s)
        if response is None:
            raise StageACKTimeoutError(
                f"Timed out waiting for OK after {command!r}",
                device=self._config.port,
            )
        if response.upper() == "ERROR":
            raise StageACKTimeoutError(
                f"STM32 returned ERROR for command {command!r}",
                device=self._config.port,
            )
        if response.upper() != "OK":
            raise StageACKTimeoutError(
                f"Unexpected ACK response {response!r} for command {command!r}",
                device=self._config.port,
            )

    def _expect_reached(self, command: str) -> None:
        """Wait for 'REACHED', discarding unsolicited 'POS ...' lines.

        The STM32 may emit unsolicited POS {x} {y} lines during motion.
        This method discards them and keeps reading until REACHED or timeout.

        Must be called while _lock is held (inside move_to / home).

        Args:
            command: Human-readable command name for error messages.

        Raises:
            StageACKTimeoutError: REACHED not received within reached_timeout_s.
        """
        deadline = time.monotonic() + self._reached_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StageACKTimeoutError(
                    f"Timed out waiting for REACHED after {command!r}",
                    device=self._config.port,
                )
            line = self._uart.read_line(timeout_s=min(remaining, self._ack_timeout_s))
            if line is None:
                # Timeout on this read — check whether we still have overall budget
                continue
            if line.upper() == "REACHED":
                return
            if line.upper() == "ERROR":
                raise StageACKTimeoutError(
                    f"STM32 returned ERROR while waiting for REACHED after {command!r}",
                    device=self._config.port,
                )
            if line.upper().startswith("POS "):
                # Unsolicited position report — log at debug and keep waiting
                if self._log:
                    self._log.debug(
                        "Unsolicited POS during motion",
                        extra={"line": line},
                    )
                continue
            # Any other unexpected line — log and keep waiting
            if self._log:
                self._log.warning(
                    "Unexpected line while waiting for REACHED",
                    extra={"line": line, "command": command},
                )

    def _publish(self, event_name: str, data: dict) -> None:
        """Publish a stage event if an EventBus is available.  Never raises."""
        if self._bus is None:
            return
        try:
            # Lazy import to avoid circular deps at module level
            from ivf_system.events.event_types import EventType
            event_type = EventType[event_name]
            self._bus.publish(event_type, data=data, source="stage")
        except Exception:
            # Event publishing must never crash the stage control path
            pass

    def __repr__(self) -> str:
        x, y = self._position
        return (
            f"StageController("
            f"connected={self._connected}, "
            f"position=({x:.3f}, {y:.3f}) mm, "
            f"port={self._config.port!r})"
        )