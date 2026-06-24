"""
ivf_system/communication/mock_uart.py
=======================================
In-memory mock implementation of AbstractUART for unit tests and dry-run mode.

RESPONSIBILITY:
  Simulate the STM32 UART interface without any physical serial port.
  Every command sent via send_line() is queued for inspection; responses
  are fed from a configurable response queue so tests can control exactly
  what the STM32 "says back".

ARCHITECTURE:
  AbstractUART (abstract_uart.py)
      ↑ implements
  SerialUART     ← production (serial_uart.py)
  MockUART       ← this file

  The ApplicationManager selects MockUART when:
      settings.dry_run == True
      OR hardware is absent (port not found at boot)

BEHAVIOUR:
  Default mode (auto_ack=True):
    Every send_line() automatically enqueues an "OK\\n" response.
    This simulates a well-behaved STM32 for normal test paths.

  Controlled mode (auto_ack=False):
    Caller pre-loads responses via enqueue_response() before each command.
    Use this for timeout tests, ERROR responses, POS reports, etc.

INSPECTION API (test use only):
  mock.sent_lines           → list of every line sent, in order
  mock.last_sent            → the most recent line sent
  mock.clear_sent()         → reset the sent log

USAGE — happy-path test:
    uart = MockUART(auto_ack=True)
    uart.connect()
    uart.cmd_move(10.0, 5.0)
    assert uart.last_sent == "MOVE 10.000 5.000"
    resp = uart.read_line()
    assert resp == "OK"

USAGE — controlled-response test:
    uart = MockUART(auto_ack=False)
    uart.connect()
    uart.enqueue_response("ERROR")
    uart.cmd_home()
    resp = uart.read_line()
    assert resp == "ERROR"

USAGE — timeout test:
    uart = MockUART(auto_ack=False)   # no response queued
    uart.connect()
    uart.cmd_stop()
    resp = uart.read_line(timeout_s=0.01)
    assert resp is None
"""

from __future__ import annotations

import queue
import threading
from typing import Any, List, Optional

from ivf_system.hal.abstract_uart import AbstractUART
from ivf_system.hal.exceptions import StageNotConnectedError


class MockUART(AbstractUART):
    """In-memory UART mock for unit tests and dry_run mode.

    Args:
        auto_ack:   If True (default), every send_line() automatically
                    enqueues an "OK" response.  Set False to control
                    responses manually via enqueue_response().
        logger:     Optional logging.Logger.
    """

    def __init__(
        self,
        auto_ack: bool = True,
        logger: Optional[Any] = None,
    ) -> None:
        self._auto_ack    = auto_ack
        self._log         = logger
        self._connected   = False
        self._lock        = threading.Lock()

        # FIFO of responses the mock will return from read_line()
        self._response_queue: queue.Queue[str] = queue.Queue()

        # Ordered log of every line sent — for test assertions
        self._sent: List[str] = []

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Mark the mock as connected. Always succeeds."""
        with self._lock:
            self._connected = True
        if self._log:
            self._log.debug("MockUART connected")

    def disconnect(self) -> None:
        """Mark the mock as disconnected."""
        with self._lock:
            self._connected = False
        if self._log:
            self._log.debug("MockUART disconnected")

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    # ── Raw I/O ────────────────────────────────────────────────────────────

    def send_line(self, line: str) -> None:
        """Record the sent line; optionally auto-enqueue an OK response.

        Args:
            line: Command string (\\n appended if absent).

        Raises:
            StageNotConnectedError: connect() was not called first.
        """
        if not line.endswith("\n"):
            line = line + "\n"

        with self._lock:
            if not self._connected:
                raise StageNotConnectedError(
                    "MockUART.send_line() called before connect()",
                    device="mock",
                )
            stripped = line.rstrip()
            self._sent.append(stripped)

            if self._auto_ack:
                self._response_queue.put("OK")

        if self._log:
            self._log.debug("MockUART TX", extra={"line": line.rstrip()})

    def read_line(self, timeout_s: Optional[float] = None) -> Optional[str]:
        """Return the next queued response, or None on timeout.

        Args:
            timeout_s: Seconds to wait. None → block up to 1 s (test default).

        Raises:
            StageNotConnectedError: connect() was not called first.
        """
        with self._lock:
            if not self._connected:
                raise StageNotConnectedError(
                    "MockUART.read_line() called before connect()",
                    device="mock",
                )

        wait = timeout_s if timeout_s is not None else 1.0
        try:
            line = self._response_queue.get(timeout=wait)
        except queue.Empty:
            return None

        if self._log:
            self._log.debug("MockUART RX", extra={"line": line})

        return line

    # ── Test / Inspection API ─────────────────────────────────────────────

    def enqueue_response(self, response: str) -> None:
        """Pre-load a response that read_line() will return.

        Call this BEFORE the command that triggers the response.
        Multiple calls queue multiple responses in FIFO order.

        Args:
            response: Response string WITHOUT trailing \\n.
                      (read_line() strips the newline anyway.)
        """
        self._response_queue.put(response)

    def enqueue_responses(self, responses: List[str]) -> None:
        """Pre-load multiple responses in one call."""
        for r in responses:
            self._response_queue.put(r)

    @property
    def sent_lines(self) -> List[str]:
        """Ordered list of every line sent (newlines stripped).

        Returns a snapshot copy — safe to assert against in tests
        even if the background thread is still running.
        """
        with self._lock:
            return list(self._sent)

    @property
    def last_sent(self) -> Optional[str]:
        """The most recently sent line, or None if nothing sent yet."""
        with self._lock:
            return self._sent[-1] if self._sent else None

    def clear_sent(self) -> None:
        """Reset the sent-line log. Useful between test cases."""
        with self._lock:
            self._sent.clear()

    def pending_response_count(self) -> int:
        """Number of responses still waiting in the queue."""
        return self._response_queue.qsize()

    def reset(self) -> None:
        """Full reset: clear sent log, drain response queue, disconnect."""
        with self._lock:
            self._sent.clear()
            self._connected = False
        # Drain the queue without holding the lock (queue is thread-safe)
        while not self._response_queue.empty():
            try:
                self._response_queue.get_nowait()
            except queue.Empty:
                break

    def __repr__(self) -> str:
        return (
            f"MockUART("
            f"connected={self.is_connected}, "
            f"auto_ack={self._auto_ack}, "
            f"sent={len(self._sent)}, "
            f"pending={self.pending_response_count()})"
        )