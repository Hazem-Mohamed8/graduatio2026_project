"""
ivf_system/hal/abstract_uart.py
=================================
Abstract interface for all UART/serial communication in the IVF system.

RESPONSIBILITY:
  Define the HAL contract that every concrete UART driver must satisfy.
  The rest of the system (StageThread, LaserController, UARTThread) depends
  ONLY on this interface — never on pyserial directly.

ARCHITECTURE:
  This is the boundary between the hardware layer and everything above it.
  Concrete implementations:
    - SerialUART    (pyserial — production + laptop dev)
    - MockUART      (in-memory — unit tests and dry_run mode)

  The ApplicationManager selects the implementation at boot based on
  settings.dry_run and hardware availability.

RULES:
  - Zero pyserial imports here.
  - All concrete drivers MUST raise HAL exceptions (from hal/exceptions.py),
    never raw serial.SerialException or OSError.
  - connect() is idempotent — safe to call twice.
  - All methods are thread-safe at the driver level (internal lock).
    UARTThread is the only caller above the HAL; this lock is a safety net.

UART PROTOCOL (Jetson → STM32):
  Every command is a UTF-8 line terminated with \\n.
  Every response from STM32 is a UTF-8 line terminated with \\n.

  Commands:
    MOVE {x_mm:.3f} {y_mm:.3f}\\n
    LASER ON\\n
    LASER OFF\\n
    HOME\\n
    STOP\\n

  Responses:
    OK\\n        — command accepted
    REACHED\\n   — move completed (position reached)
    ERROR\\n     — STM32 rejected the command
    POS {x} {y}\\n — current position report
"""

from __future__ import annotations

import abc
from typing import Optional


class AbstractUART(abc.ABC):
    """HAL contract for UART communication with the STM32 motor controller.

    All methods that send commands should raise StageError or LaserError
    (from hal.exceptions) on unrecoverable failures, not raw serial errors.
    """

    # ── Lifecycle ──────────────────────────────────────────────────────────

    @abc.abstractmethod
    def connect(self) -> None:
        """Open the serial port and verify connectivity.

        Raises:
            HardwareError: Port not found, permission denied, or device
                           did not respond to an initial handshake.
        """

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close the serial port cleanly. Safe to call even if not connected."""

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool:
        """True if the port is currently open and usable."""

    # ── Raw I/O ────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def send_line(self, line: str) -> None:
        """Send a single UTF-8 line (\\n appended if absent).

        Args:
            line: Command string without trailing newline.

        Raises:
            HardwareError: Port not open or write failed.
        """

    @abc.abstractmethod
    def read_line(self, timeout_s: Optional[float] = None) -> Optional[str]:
        """Block until a \\n-terminated line arrives, or timeout expires.

        Args:
            timeout_s: Seconds to wait. None uses the driver's default.

        Returns:
            Stripped response string, or None on timeout.

        Raises:
            HardwareError: Port not open or read error.
        """

    # ── Convenience command helpers ─────────────────────────────────────────
    # Implemented here using send_line() so every concrete driver gets them
    # for free; override only if the hardware protocol differs.

    def cmd_move(self, x_mm: float, y_mm: float) -> None:
        self.send_line(f"MOVE {x_mm:.3f} {y_mm:.3f}")

    def cmd_laser_on(self) -> None:
        self.send_line("LASER ON")

    def cmd_laser_off(self) -> None:
        self.send_line("LASER OFF")

    def cmd_home(self) -> None:
        self.send_line("HOME")

    def cmd_stop(self) -> None:
        self.send_line("STOP")
        