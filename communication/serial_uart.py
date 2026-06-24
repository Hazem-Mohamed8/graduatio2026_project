"""
ivf_system/communication/serial_uart.py
=========================================
Production UART driver — concrete implementation of AbstractUART.

RESPONSIBILITY:
  Wrap pyserial to provide a thread-safe, exception-translating UART
  connection to the STM32 motor controller.

  This is the ONLY file in the entire codebase that imports pyserial.
  All other code depends only on AbstractUART.

ARCHITECTURE:
  Layer position: HAL → MCAL (Microcontroller Abstraction Layer)

  AbstractUART (abstract_uart.py)
      ↑ implements
  SerialUART          ← this file
  MockUART            ← mock_uart.py (test / dry_run)

  The ApplicationManager selects the implementation at boot:
      if settings.dry_run or not hardware_present:
          uart = MockUART(...)
      else:
          uart = SerialUART(...)

THREAD SAFETY:
  A single threading.Lock protects every pyserial call.
  UARTThread is the sole caller above this layer; the lock is a
  safety net for any future direct caller (e.g. a watchdog).

PROTOCOL (Jetson → STM32, from abstract_uart.py docstring):
  Commands  : UTF-8 lines terminated with \\n
  Responses : UTF-8 lines terminated with \\n

  MOVE {x_mm:.3f} {y_mm:.3f}\\n   → OK\\n  then  REACHED\\n
  LASER ON\\n                       → OK\\n
  LASER OFF\\n                      → OK\\n
  HOME\\n                           → OK\\n  then  REACHED\\n
  STOP\\n                           → OK\\n

  ERROR\\n is returned by the STM32 when it rejects a command.
  POS {x} {y}\\n can arrive unsolicited as a position report.

EXCEPTION TRANSLATION:
  pyserial.SerialException  → HardwareError (or a specific subclass)
  OSError                   → HardwareError
  No raw pyserial or OS exceptions leak above this layer.

USAGE:
    uart = SerialUART(
        port="/dev/ttyUSB0",
        baud_rate=115200,
        timeout_s=0.1,
        logger=get_logger("uart"),
    )
    uart.connect()
    uart.cmd_move(12.5, 8.3)
    response = uart.read_line(timeout_s=0.2)
    uart.disconnect()
"""

from __future__ import annotations

import threading
from typing import Optional, Any

from ivf_system.hal.abstract_uart import AbstractUART
from ivf_system.hal.exceptions import (
    HardwareError,
    StageNotConnectedError,
)


class SerialUART(AbstractUART):
    """Thread-safe pyserial implementation of AbstractUART.

    Args:
        port:       Serial port path  (e.g. "/dev/ttyUSB0", "COM3").
        baud_rate:  UART baud rate    (from StageConfig / LaserConfig).
        timeout_s:  Read timeout in seconds (from StageConfig.timeout_s).
        logger:     Optional logging.Logger.
    """

    def __init__(
        self,
        port: str,
        baud_rate: int = 115200,
        timeout_s: float = 0.1,
        logger: Optional[Any] = None,
    ) -> None:
        self._port      = port
        self._baud_rate = baud_rate
        self._timeout_s = timeout_s
        self._log       = logger

        self._serial: Optional[Any] = None   # serial.Serial instance
        self._lock  = threading.Lock()

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open the serial port.

        Idempotent: if the port is already open, this is a no-op.

        Raises:
            HardwareError: Port not found, permission denied, or any
                           other serial-level failure on open.
        """
        with self._lock:
            if self._serial is not None and self._serial.is_open:
                return   # already connected

            try:
                import serial  # imported here so the rest of the system never needs it
            except ImportError as exc:
                raise HardwareError(
                    "pyserial is not installed. "
                    "Run: pip install pyserial==3.5",
                    device=self._port,
                    cause=exc,
                ) from exc

            try:
                self._serial = serial.Serial(
                    port=self._port,
                    baudrate=self._baud_rate,
                    timeout=self._timeout_s,
                    write_timeout=self._timeout_s,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                )
                # Flush any stale bytes from a previous session
                self._serial.reset_input_buffer()
                self._serial.reset_output_buffer()
            except serial.SerialException as exc:
                self._serial = None
                raise HardwareError(
                    f"Cannot open serial port {self._port!r}: {exc}",
                    device=self._port,
                    cause=exc,
                ) from exc
            except OSError as exc:
                self._serial = None
                raise HardwareError(
                    f"OS error opening {self._port!r}: {exc}",
                    device=self._port,
                    cause=exc,
                ) from exc

        if self._log:
            self._log.info(
                "SerialUART connected",
                extra={"port": self._port, "baud": self._baud_rate},
            )

    def disconnect(self) -> None:
        """Close the serial port. Safe to call even if not connected."""
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:  # noqa: BLE001
                    pass   # best-effort
                self._serial = None

        if self._log:
            self._log.info("SerialUART disconnected", extra={"port": self._port})

    @property
    def is_connected(self) -> bool:
        """True if the port is currently open."""
        with self._lock:
            return self._serial is not None and self._serial.is_open

    # ── Raw I/O ────────────────────────────────────────────────────────────

    def send_line(self, line: str) -> None:
        """Send a UTF-8 line, appending \\n if absent.

        Args:
            line: Command string (e.g. "MOVE 12.500 8.300").

        Raises:
            StageNotConnectedError: Port not open.
            HardwareError:          Write failed at the serial level.
        """
        if not line.endswith("\n"):
            line = line + "\n"
        data = line.encode("utf-8")

        with self._lock:
            if self._serial is None or not self._serial.is_open:
                raise StageNotConnectedError(
                    "send_line() called before connect()",
                    device=self._port,
                )
            try:
                self._serial.write(data)
                self._serial.flush()
            except Exception as exc:
                raise HardwareError(
                    f"Serial write failed on {self._port!r}: {exc}",
                    device=self._port,
                    cause=exc,
                ) from exc

        if self._log:
            self._log.debug(
                "UART TX",
                extra={"port": self._port, "line": line.rstrip()},
            )

    def read_line(self, timeout_s: Optional[float] = None) -> Optional[str]:
        """Block until a \\n-terminated line arrives, or timeout expires.

        Temporarily overrides the port timeout for this call when
        ``timeout_s`` is explicitly provided.

        Args:
            timeout_s: Seconds to wait. None uses the port default.

        Returns:
            Stripped UTF-8 string, or None on timeout.

        Raises:
            StageNotConnectedError: Port not open.
            HardwareError:          Read error at the serial level.
        """
        with self._lock:
            if self._serial is None or not self._serial.is_open:
                raise StageNotConnectedError(
                    "read_line() called before connect()",
                    device=self._port,
                )

            # Temporarily override timeout if requested
            original_timeout: Optional[float] = None
            if timeout_s is not None and timeout_s != self._timeout_s:
                original_timeout = self._serial.timeout
                self._serial.timeout = timeout_s

            try:
                raw = self._serial.readline()
            except Exception as exc:
                raise HardwareError(
                    f"Serial read failed on {self._port!r}: {exc}",
                    device=self._port,
                    cause=exc,
                ) from exc
            finally:
                if original_timeout is not None:
                    self._serial.timeout = original_timeout

        if not raw:
            return None   # timeout

        try:
            line = raw.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise HardwareError(
                f"Non-UTF-8 data received on {self._port!r}: {raw!r}",
                device=self._port,
                cause=exc,
            ) from exc

        if self._log:
            self._log.debug(
                "UART RX",
                extra={"port": self._port, "line": line},
            )

        return line if line else None

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def port(self) -> str:
        return self._port

    @property
    def baud_rate(self) -> int:
        return self._baud_rate

    def __repr__(self) -> str:
        return (
            f"SerialUART("
            f"port={self._port!r}, "
            f"baud={self._baud_rate}, "
            f"connected={self.is_connected})"
        )