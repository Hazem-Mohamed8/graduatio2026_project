"""
ivf_system/threads/base_thread.py
===================================
Abstract base class for every managed thread in the IVF system.

RESPONSIBILITY:
  1. Provide one disciplined run-loop shape — setup → (iterate until
     stop-requested) → teardown — that every concrete thread (Camera, AI,
     Database, UART) implements by filling in three hooks, never by
     overriding run() itself.
  2. Guarantee an exception inside a subclass's loop body can NEVER
     silently kill the thread without a trace. Python's default behavior
     — an uncaught exception in a thread prints to stderr and the thread
     simply vanishes — is unacceptable here: a dead UARTThread means
     commands silently stop reaching a robot holding a laser over a
     biological sample.
  3. Maintain a thread-safe ThreadState + ThreadHealth that ThreadManager
     (running on a different thread) can read safely at any time.

RULES:
  - Concrete subclasses NEVER override run(). They implement on_setup(),
    on_iteration(), and on_teardown() only.
  - on_iteration() must return within a bounded time (use timeouts on any
    blocking call — queue.get(timeout=...), a serial read with a
    configured timeout) so request_stop() is observed promptly. A loop
    that blocks forever makes graceful shutdown impossible.
  - GUIThread is the one exception to "every managed thread is a
    BaseThread": Tkinter's mainloop must own the OS main thread, so
    GUIThread does NOT subclass this class. It will expose the same
    state/health surface via a small adapter (Phase 15) so ThreadManager
    can still track it uniformly.
  - No ivf_system imports beyond thread_state and the events package.
    Zero camera/AI/database/serial knowledge — pure infrastructure.

USAGE (illustrative — concrete subclasses are built once their
dependencies, e.g. AbstractCamera + a real queue, exist):

    class CameraThread(BaseThread):
        def __init__(self, camera, frame_queue, logger, event_bus=None):
            super().__init__(name="CameraThread", logger=logger, event_bus=event_bus)
            self._camera = camera
            self._frame_queue = frame_queue

        def on_setup(self) -> None:
            self._camera.connect()

        def on_iteration(self) -> None:
            frame = self._camera.read_frame()
            self._frame_queue.put_nowait_or_drop(frame)

        def on_teardown(self) -> None:
            self._camera.disconnect()

    thread = CameraThread(camera, registry.frame_queue, get_logger("camera"))
    thread.start()
    ...
    thread.request_stop()
    thread.join(timeout=2.0)
"""

from __future__ import annotations

import abc
import threading
import time
from typing import Any, Optional

from ivf_system.threads.thread_state import (
    ALLOWED_TRANSITIONS,
    ThreadHealth,
    ThreadState,
    ThreadStateError,
)

try:
    from ivf_system.events import EventBus, EventType
except ImportError:  # pragma: no cover — events package is always present
    # in production; this guard only helps fully isolated unit tests of
    # this module that don't want the events package on the path at all.
    EventBus = None      # type: ignore[assignment, misc]
    EventType = None     # type: ignore[assignment, misc]


class BaseThread(threading.Thread, abc.ABC):
    """Disciplined lifecycle wrapper around threading.Thread.

    Subclasses implement on_setup() / on_iteration() / on_teardown() only.
    Everything else — state tracking, heartbeats, error containment,
    graceful stop — is handled once, here, for every thread in the system.

    Args:
        name:                   Thread name. Also the ThreadHealth key and
                                used in all log/event output.
        logger:                 A logging.Logger (get_logger(subsystem)).
                                May be None in unit tests.
        event_bus:              Optional EventBus. If provided, a CRASHED
                                transition publishes EventType.WATCHDOG_ALERT
                                so any subscriber (GUI, session manager, a
                                future hardware watchdog) learns about a
                                dead thread without polling for it.
        max_consecutive_errors: How many on_iteration() failures in a row
                                are tolerated before escalating to CRASHED
                                and exiting the loop. Default 5 — enough to
                                absorb a transient hiccup (one dropped UART
                                ACK, one bad frame) without spinning forever
                                on a fundamentally broken dependency.
    """

    def __init__(
        self,
        name: str,
        logger: Any = None,
        event_bus: Optional["EventBus"] = None,
        max_consecutive_errors: int = 5,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self._log = logger
        self._event_bus = event_bus
        self._max_consecutive_errors = max_consecutive_errors

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()

        self._state: ThreadState = ThreadState.CREATED
        self._started_at: Optional[float] = None
        self._last_heartbeat: Optional[float] = None
        self._iteration_count = 0
        self._error_count = 0
        self._consecutive_errors = 0
        self._last_error_message: Optional[str] = None
        self._last_error_at: Optional[float] = None

    # ── Hooks subclasses MUST implement ─────────────────────────────────

    @abc.abstractmethod
    def on_setup(self) -> None:
        """One-time setup before the loop starts (open hardware, load models).

        Raising here moves the thread straight to CRASHED — the loop never
        runs, and on_teardown() is never called (nothing was set up to
        tear down).
        """

    @abc.abstractmethod
    def on_iteration(self) -> None:
        """One unit of work. Called repeatedly until stop is requested.

        Must return within a bounded time. Raising here is caught and
        counted; it does NOT necessarily kill the thread — see
        max_consecutive_errors.
        """

    @abc.abstractmethod
    def on_teardown(self) -> None:
        """One-time cleanup after the loop exits, on the success OR the
        CRASHED path (but only if on_setup() succeeded).

        Exceptions raised here are logged but never re-raised — teardown
        must not prevent the thread from finishing.
        """

    # ── The one run() every subclass shares ─────────────────────────────

    def run(self) -> None:
        self._transition(ThreadState.STARTING)
        self._started_at = time.monotonic()

        try:
            self.on_setup()
        except Exception as exc:  # noqa: BLE001
            self._record_error(exc, fatal=True)
            self._transition(ThreadState.CRASHED)
            self._publish_crash(exc)
            return  # on_setup failed — nothing to tear down

        self._transition(ThreadState.RUNNING)

        while not self._stop_event.is_set():
            try:
                self.on_iteration()
            except Exception as exc:  # noqa: BLE001
                self._record_error(exc, fatal=False)
                if self._consecutive_errors >= self._max_consecutive_errors:
                    self._transition(ThreadState.CRASHED)
                    self._publish_crash(exc)
                    self._safe_teardown()
                    return
                if self._state != ThreadState.ERROR:
                    self._transition(ThreadState.ERROR)
                continue
            else:
                self._on_iteration_success()

        self._transition(ThreadState.STOPPING)
        self._safe_teardown()
        self._transition(ThreadState.STOPPED)

    # ── Public control surface ──────────────────────────────────────────

    def request_stop(self) -> None:
        """Signal the loop to exit after its current iteration.

        Non-blocking. Call join(timeout=...) afterward to wait for actual
        termination.
        """
        self._stop_event.set()

    @property
    def state(self) -> ThreadState:
        with self._state_lock:
            return self._state

    @property
    def health(self) -> ThreadHealth:
        """Thread-safe snapshot for ThreadManager / watchdog consumption."""
        with self._state_lock:
            return ThreadHealth(
                name=self.name,
                state=self._state,
                started_at=self._started_at,
                last_heartbeat=self._last_heartbeat,
                iteration_count=self._iteration_count,
                error_count=self._error_count,
                last_error_message=self._last_error_message,
                last_error_at=self._last_error_at,
            )

    # ── Internal ─────────────────────────────────────────────────────────

    def _transition(self, new_state: ThreadState) -> None:
        with self._state_lock:
            allowed = ALLOWED_TRANSITIONS.get(self._state, frozenset())
            if new_state not in allowed:
                raise ThreadStateError(
                    f"{self.name}: illegal transition "
                    f"{self._state.name} → {new_state.name}"
                )
            old_state = self._state
            self._state = new_state

        if self._log:
            self._log.debug(
                "Thread state changed",
                extra={"thread": self.name, "from": old_state.name, "to": new_state.name},
            )

    def _on_iteration_success(self) -> None:
        with self._state_lock:
            self._iteration_count += 1
            self._last_heartbeat = time.monotonic()
            self._consecutive_errors = 0
            returning_from_error = self._state == ThreadState.ERROR
        if returning_from_error:
            self._transition(ThreadState.RUNNING)

    def _record_error(self, exc: Exception, *, fatal: bool) -> None:
        with self._state_lock:
            self._error_count += 1
            self._consecutive_errors += 1
            self._last_error_message = str(exc)
            self._last_error_at = time.monotonic()

        if self._log:
            self._log.error(
                "Thread setup failed (fatal)" if fatal else "Thread iteration failed",
                extra={
                    "thread": self.name,
                    "consecutive_errors": self._consecutive_errors,
                    "max_consecutive_errors": self._max_consecutive_errors,
                },
                exc_info=True,
            )

    def _safe_teardown(self) -> None:
        try:
            self.on_teardown()
        except Exception:  # noqa: BLE001 — teardown must never propagate
            if self._log:
                self._log.error(
                    "Thread teardown raised — continuing shutdown anyway",
                    extra={"thread": self.name},
                    exc_info=True,
                )

    def _publish_crash(self, exc: Exception) -> None:
        if self._event_bus and EventType is not None:
            self._event_bus.publish(
                EventType.WATCHDOG_ALERT,
                data={"thread": self.name, "reason": "crashed", "error": str(exc)},
                source=self.name,
            )