"""
ivf_system/robotics/laser_controller.py
=========================================
Concrete implementation of AbstractLaser for the STM32-controlled
laser / micromanipulation tool.

RESPONSIBILITY:
  Control laser state ONLY.
    - laser_on()     → send LASER ON, wait for OK
    - laser_off()    → send LASER OFF, wait for OK
    - fire()         → laser_on → sleep(pulse_duration_ms) → laser_off
    - wait_until_ready() → warmup delay after connect()

  ZERO MOVEMENT LOGIC.  ZERO COORDINATE LOGIC.
  The laser is physically attached to the stage carriage, but that is a
  mechanical fact, not a software responsibility of this class.
  All stage motion belongs exclusively to StageController.

ARCHITECTURE:
  Layer: Robotics Layer
  Depends on:
    AbstractUART   (hal/abstract_uart.py)  — injected at construction
    AbstractLaser  (hal/base.py)           — implemented here
    LaserConfig    (config/schema.py)      — injected at construction
    EventBus       (events/event_bus.py)   — optional; injected at construction
    HAL exceptions (hal/exceptions.py)     — propagated upward unchanged

UART PROTOCOL (from abstract_uart.py):
  LASER ON\n   → OK\n
  LASER OFF\n  → OK\n
  On failure:  ERROR\n

PULSE TIMING:
  The STM32 protocol does NOT have a LASER PULSE {ms} command.
  Pulse timing is therefore controlled by the Jetson:
    1. Send LASER ON  → receive OK
    2. Sleep pulse_duration_ms milliseconds (time.sleep)
    3. Send LASER OFF → receive OK
  This means network jitter in the UART round-trip adds a small timing
  error to the actual pulse length.  For IVF laser zona pellucida
  drilling, the ±few-ms error from serial latency is clinically acceptable.
  If sub-millisecond pulse precision is ever required, the firmware must
  be updated to accept a LASER PULSE {ms} command.

WARM-UP:
  The STM32 does not send a READY signal.  Warm-up is purely time-based:
  wait_until_ready() sleeps for LaserConfig.warmup_ms and then sets
  self._ready = True.  connect() calls wait_until_ready() automatically.
  The caller (ApplicationManager) may call wait_until_ready() again with
  a custom timeout if it wants to block separately from connect().

SAFETY MODEL:
  fire() checks:
    1. self._connected   → raises LaserNotConnectedError if False
    2. self._ready       → raises LaserNotReadyError if False
    3. self._config.enabled → raises LaserNotReadyError if disabled in config

  fire() does NOT acquire _lock across the entire pulse — it releases
  between laser_on() and laser_off() so that emergency_stop() could be
  called from another thread.  _lock is acquired inside laser_on() and
  laser_off() individually for UART safety.

EVENTS PUBLISHED (all defined in event_types.py):
  LASER_READY          — after warm-up completes
  LASER_FIRED          — after successful pulse (both ON and OFF acked)
  LASER_ERROR          — on ACK timeout or ERROR from STM32

THREAD SAFETY:
  _lock (threading.Lock) protects _connected and _ready.
  Each individual UART exchange (send + read_ack) is performed under
  a short lock acquisition.  The sleep between ON and OFF is performed
  WITHOUT the lock so the object remains inspectable during the pulse.

USAGE:
    uart  = SerialUART(port=settings.laser.port, ...)
    laser = LaserController(
        config=settings.laser,
        uart=uart,
        event_bus=bus,
        logger=get_logger("laser"),
    )
    laser.connect()              # opens port, waits warmup_ms
    laser.wait_until_ready()     # no-op if already ready

    # From the robotics task layer ONLY (never GUI or AI threads):
    laser.fire()                 # ON → sleep → OFF

    laser.disconnect()
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any, Optional

from ivf_system.hal.base import AbstractLaser
from ivf_system.hal.exceptions import (
    HardwareError,
    LaserACKTimeoutError,
    LaserNotConnectedError,
    LaserNotReadyError,
    StageNotConnectedError,
)

if TYPE_CHECKING:
    from ivf_system.config.schema import LaserConfig
    from ivf_system.events.event_bus import EventBus
    from ivf_system.hal.abstract_uart import AbstractUART


class LaserController(AbstractLaser):
    """Concrete laser driver: AbstractLaser over AbstractUART.

    One instance per application.  Lives for the duration of the process.
    connect() / disconnect() called by ApplicationManager at boot/shutdown.
    fire() called exclusively from the robotics task layer.

    Args:
        config:     LaserConfig from AppSettings.
        uart:       An already-constructed AbstractUART implementation.
                    connect() has NOT been called on it yet —
                    LaserController.connect() calls uart.connect() itself.
        event_bus:  Optional EventBus.  Events silently dropped if None.
        logger:     Optional logging.Logger from the logging factory.
    """

    def __init__(
        self,
        config: "LaserConfig",
        uart: "AbstractUART",
        event_bus: Optional["EventBus"] = None,
        logger: Optional[Any] = None,
    ) -> None:
        super().__init__(config=config, logger=logger)
        self._uart  = uart
        self._bus   = event_bus
        self._lock  = threading.Lock()

        # Derived from config — computed once
        self._ack_timeout_s: float = 1.0   # laser ACK must arrive within 1 s
        self._pulse_s:       float = config.pulse_duration_ms / 1000.0
        self._warmup_s:      float = config.warmup_ms / 1000.0

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open the UART port and wait for laser warm-up.

        Raises:
            LaserNotConnectedError: UART port cannot be opened.
        """
        with self._lock:
            if self._connected:
                return   # idempotent

            try:
                self._uart.connect()
            except HardwareError as exc:
                raise LaserNotConnectedError(
                    f"Laser UART connect failed: {exc}",
                    device=self._config.port,
                    cause=exc,
                ) from exc
            except Exception as exc:
                raise LaserNotConnectedError(
                    f"Laser UART connect failed (unexpected): {exc}",
                    device=self._config.port,
                    cause=exc,
                ) from exc

            self._connected = True

        if self._log:
            self._log.info(
                "LaserController UART connected",
                extra={"port": self._config.port},
            )

        # Warm-up is a time-based wait — done outside the lock
        self.wait_until_ready()

    def disconnect(self) -> None:
        """Close the UART port.  Idempotent.  Never raises."""
        with self._lock:
            if not self._connected:
                return
            self._ready = False
            try:
                self._uart.disconnect()
            except Exception:
                pass
            self._connected = False

        if self._log:
            self._log.info("LaserController disconnected")

    # ── Warm-up ───────────────────────────────────────────────────────────

    def wait_until_ready(self, timeout_s: float = 10.0) -> None:
        """Block until laser warm-up is complete.

        The STM32 does not signal readiness — warm-up is time-based.
        Sleeps for ``warmup_ms`` from config (capped to timeout_s).

        Args:
            timeout_s: Maximum seconds to wait.  If warmup_ms > timeout_s,
                       the wait is capped and LaserNotReadyError is raised.

        Raises:
            LaserNotConnectedError: connect() not called.
            LaserNotReadyError:     warmup_ms exceeds timeout_s.
        """
        with self._lock:
            if not self._connected:
                raise LaserNotConnectedError(
                    "wait_until_ready() called before connect()",
                    device=self._config.port,
                )
            if self._ready:
                return   # already warmed up

        if self._warmup_s > timeout_s:
            raise LaserNotReadyError(
                f"Laser warmup ({self._config.warmup_ms} ms) exceeds "
                f"timeout ({timeout_s * 1000:.0f} ms)",
                device=self._config.port,
            )

        if self._log:
            self._log.info(
                "Laser warming up",
                extra={"warmup_ms": self._config.warmup_ms},
            )

        time.sleep(self._warmup_s)

        with self._lock:
            self._ready = True

        if self._log:
            self._log.info("Laser ready")

        self._publish("LASER_READY", {})

    # ── Laser state control ───────────────────────────────────────────────

    def laser_on(self) -> None:
        """Send LASER ON and wait for OK.

        Raises:
            LaserNotConnectedError: connect() not called.
            LaserNotReadyError:     Warm-up not complete or laser disabled.
            LaserACKTimeoutError:   OK not received or STM32 returned ERROR.
        """
        self._require_ready("laser_on")
        with self._lock:
            self._uart.cmd_laser_on()
            self._expect_ok(command="LASER ON")

        if self._log:
            self._log.debug("Laser ON")

    def laser_off(self) -> None:
        """Send LASER OFF and wait for OK.

        Raises:
            LaserNotConnectedError: connect() not called.
            LaserACKTimeoutError:   OK not received or STM32 returned ERROR.
        """
        with self._lock:
            if not self._connected:
                raise LaserNotConnectedError(
                    "laser_off() called before connect()",
                    device=self._config.port,
                )
            self._uart.cmd_laser_off()
            self._expect_ok(command="LASER OFF")

        if self._log:
            self._log.debug("Laser OFF")

    # ── fire() — full timed pulse ─────────────────────────────────────────

    def fire(self) -> None:
        """Deliver one laser pulse of pulse_duration_ms milliseconds.

        Sequence:
          1. Safety checks (connected + ready + enabled)
          2. LASER ON → wait OK
          3. Sleep pulse_duration_ms
          4. LASER OFF → wait OK
          5. Increment fire_count, publish LASER_FIRED

        IMPORTANT: The sleep in step 3 is NOT under _lock.
        This is intentional — holding the lock during a sleep would
        prevent any concurrent emergency_stop from inspecting state.
        laser_on() and laser_off() each acquire the lock internally
        for their own UART exchanges.

        Raises:
            LaserNotConnectedError: connect() not called.
            LaserNotReadyError:     Warm-up not complete or laser disabled.
            LaserACKTimeoutError:   OK not received for ON or OFF.
        """
        self._require_ready("fire")

        if self._log:
            self._log.info(
                "Laser firing",
                extra={"pulse_ms": self._config.pulse_duration_ms},
            )

        try:
            # Step 1: ON
            self.laser_on()

            # Step 2: Timed pulse (NOT under lock — see docstring)
            time.sleep(self._pulse_s)

            # Step 3: OFF
            self.laser_off()

        except (LaserACKTimeoutError, LaserNotConnectedError) as exc:
            self._publish("LASER_ERROR", {"error": str(exc)})
            # Best-effort OFF on failure — ignore any secondary error
            try:
                self.laser_off()
            except Exception:
                pass
            raise

        # Increment counter under lock
        with self._lock:
            self._fire_count += 1

        if self._log:
            self._log.info(
                "Laser pulse complete",
                extra={
                    "pulse_ms":   self._config.pulse_duration_ms,
                    "fire_count": self._fire_count,
                },
            )

        self._publish("LASER_FIRED", {"pulse_ms": self._config.pulse_duration_ms})

    # ── AbstractLaser compliance (required abstract methods) ──────────────

    # wait_until_ready() is already implemented above.
    # fire() is already implemented above.
    # connect() / disconnect() are already implemented above.

    # ── Properties (thread-safe reads for GUI / watchdog) ─────────────────

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    @property
    def fire_count(self) -> int:
        with self._lock:
            return self._fire_count

    # ── Internal helpers ──────────────────────────────────────────────────

    def _require_ready(self, operation: str) -> None:
        """Check connected + ready + enabled before a laser command.

        Raises:
            LaserNotConnectedError: not connected.
            LaserNotReadyError:     not ready, or disabled in config.
        """
        with self._lock:
            if not self._connected:
                raise LaserNotConnectedError(
                    f"LaserController.{operation}() called before connect()",
                    device=self._config.port,
                )
            if not self._config.enabled:
                raise LaserNotReadyError(
                    f"Laser is disabled in configuration "
                    f"(LaserConfig.enabled=False). Cannot call {operation}().",
                    device=self._config.port,
                )
            if not self._ready:
                raise LaserNotReadyError(
                    f"Laser is not ready — warm-up not complete. "
                    f"Call wait_until_ready() before {operation}().",
                    device=self._config.port,
                )

    def _expect_ok(self, command: str) -> None:
        """Read one line from UART and verify it is 'OK'.

        Must be called while _lock is held.

        Args:
            command: Human-readable command for error messages.

        Raises:
            LaserACKTimeoutError: Timeout or ERROR response.
        """
        response = self._uart.read_line(timeout_s=self._ack_timeout_s)
        if response is None:
            raise LaserACKTimeoutError(
                f"Timed out waiting for OK after {command!r}",
                device=self._config.port,
            )
        if response.upper() == "ERROR":
            raise LaserACKTimeoutError(
                f"STM32 returned ERROR for laser command {command!r}",
                device=self._config.port,
            )
        if response.upper() != "OK":
            raise LaserACKTimeoutError(
                f"Unexpected ACK {response!r} for laser command {command!r}",
                device=self._config.port,
            )

    def _publish(self, event_name: str, data: dict) -> None:
        """Publish a laser event if an EventBus is available.  Never raises."""
        if self._bus is None:
            return
        try:
            from ivf_system.events.event_types import EventType
            event_type = EventType[event_name]
            self._bus.publish(event_type, data=data, source="laser")
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"LaserController("
            f"connected={self._connected}, "
            f"ready={self._ready}, "
            f"fire_count={self._fire_count}, "
            f"port={self._config.port!r})"
        )