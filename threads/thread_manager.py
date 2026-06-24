"""
ivf_system/threads/thread_manager.py
======================================
Central registry and orchestrator for every managed thread.

RESPONSIBILITY:
  1. Own the start order and stop order of every BaseThread in the system
     (CameraThread, AIThread, DatabaseThread, UARTThread, ...).
  2. Start them in a deterministic, dependency-respecting order, and stop
     them sequentially with a bounded per-thread join timeout, so a single
     hung thread cannot hang the entire shutdown.
  3. Expose health_snapshot() / check_for_stalled() so something already
     running on a cycle (GUIThread's refresh tick, in Phase 15) can pull a
     point-in-time liveness view of every thread, without ThreadManager
     needing to run its own background polling thread.

RULES:
  - ThreadManager is constructed ONCE by the ApplicationManager.
  - register() must be called for every thread BEFORE start_all(). No
    thread may be registered afterward — start order would become
    ambiguous and untested.
  - ThreadManager does not catch exceptions raised inside a thread's loop;
    that is BaseThread's job. ThreadManager only orchestrates start/stop
    and reads the health each thread reports.
  - Deliberately has NO internal monitoring thread — see module docstring
    on "who watches the watcher".

USAGE:
    manager = ThreadManager(logger=get_logger("app"), event_bus=bus)

    manager.register(camera_thread,   start_priority=10)
    manager.register(ai_thread,       start_priority=20)
    manager.register(uart_thread,     start_priority=30)
    manager.register(database_thread, start_priority=40)

    manager.start_all()
    ...
    stuck = manager.stop_all(timeout_per_thread_s=2.0)
    if stuck:
        log.error("Threads failed to stop cleanly", extra={"threads": stuck})

    # Periodically (e.g. from GUIThread's refresh tick, Phase 15):
    stalled = manager.check_for_stalled()
    if stalled:
        log.warning("Stalled threads detected", extra={"threads": stalled})
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ivf_system.threads.base_thread import BaseThread
from ivf_system.threads.thread_state import ThreadHealth


# ─────────────────────────────────────────────
# EXCEPTION
# ─────────────────────────────────────────────

class ThreadManagerError(RuntimeError):
    """Raised when ThreadManager itself is misused.

    Kept separate from ThreadStateError (thread_state.py) — this is about
    registry-level mistakes (duplicate names, double-start, registering
    after startup), not an individual thread's internal state machine.
    """


# ─────────────────────────────────────────────
# REGISTRATION RECORD
# ─────────────────────────────────────────────

@dataclass
class _Registration:
    """Internal bookkeeping for one registered thread."""
    thread:              BaseThread
    start_priority:      int
    stop_priority:       int
    max_heartbeat_age_s: float


# ─────────────────────────────────────────────
# THREAD MANAGER
# ─────────────────────────────────────────────

class ThreadManager:
    """Registry + start/stop orchestrator for all managed threads.

    Start order: ascending start_priority (lower starts first).
    Stop order:   ascending stop_priority (lower stops first); defaults to
                  the REVERSE of start_priority unless explicitly given —
                  i.e. by default, "last started, first stopped". This is
                  almost always the safe choice: e.g. stop AIThread (which
                  PRODUCES stage commands) before UARTThread (which
                  CONSUMES them) — never the reverse, or a command could
                  be enqueued after its only consumer has already exited.
    """

    def __init__(self, logger: Any = None, event_bus: Optional[Any] = None) -> None:
        self._log = logger
        self._event_bus = event_bus
        self._lock = threading.Lock()
        self._registrations: Dict[str, _Registration] = {}
        self._started = False

    # ── Registration ─────────────────────────────────────────────────────

    def register(
        self,
        thread: BaseThread,
        *,
        start_priority: int,
        stop_priority: Optional[int] = None,
        max_heartbeat_age_s: float = 5.0,
    ) -> None:
        """Register a thread for lifecycle management.

        Args:
            thread:               A BaseThread instance, not yet started.
            start_priority:       Lower values start first.
            stop_priority:        Lower values stop first. Defaults to
                                  ``-start_priority`` (reverse of start
                                  order) when omitted.
            max_heartbeat_age_s:  Used by check_for_stalled() to decide
                                  whether THIS thread has gone quiet too
                                  long. Bursty threads (DatabaseThread,
                                  waiting on a queue that fills
                                  irregularly) should register a larger
                                  value than tight loops (CameraThread at
                                  60 FPS).

        Raises:
            ThreadManagerError: start_all() already ran, or a thread with
                                this name is already registered.
        """
        with self._lock:
            if self._started:
                raise ThreadManagerError(
                    f"Cannot register '{thread.name}': start_all() has "
                    "already been called. All threads must be registered "
                    "before startup."
                )
            if thread.name in self._registrations:
                raise ThreadManagerError(
                    f"A thread named '{thread.name}' is already registered."
                )
            resolved_stop_priority = (
                stop_priority if stop_priority is not None else -start_priority
            )
            self._registrations[thread.name] = _Registration(
                thread=thread,
                start_priority=start_priority,
                stop_priority=resolved_stop_priority,
                max_heartbeat_age_s=max_heartbeat_age_s,
            )

        if self._log:
            self._log.info(
                "Thread registered",
                extra={
                    "thread": thread.name,
                    "start_priority": start_priority,
                    "stop_priority": resolved_stop_priority,
                },
            )

    def get(self, name: str) -> BaseThread:
        """Return a registered thread by name.

        Raises:
            ThreadManagerError: no thread with this name is registered.
        """
        with self._lock:
            registration = self._registrations.get(name)
        if registration is None:
            raise ThreadManagerError(f"No thread registered under '{name}'")
        return registration.thread

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start_all(self) -> None:
        """Start every registered thread in ascending start_priority order.

        Raises:
            ThreadManagerError: called more than once.
        """
        with self._lock:
            if self._started:
                raise ThreadManagerError("start_all() has already been called.")
            self._started = True
            ordered = sorted(self._registrations.values(), key=lambda r: r.start_priority)

        for registration in ordered:
            if self._log:
                self._log.info("Starting thread", extra={"thread": registration.thread.name})
            registration.thread.start()

    def stop_all(self, timeout_per_thread_s: float = 2.0) -> List[str]:
        """Request stop on every thread, in ascending stop_priority order,
        joining each with a bounded timeout before moving to the next.

        Stopping is sequential (not parallel) by design: each thread is
        asked to stop and given up to ``timeout_per_thread_s`` to finish
        before the next is even asked. This preserves the producer/
        consumer ordering guarantee described in the class docstring,
        which parallel stopping would not.

        Returns:
            Names of threads that did NOT terminate within their timeout
            (still alive after join()). An empty list means clean
            shutdown. A non-empty list should be treated by the caller
            (ApplicationManager) as a serious condition — it means an
            on_iteration() or on_teardown() is blocking indefinitely.
        """
        with self._lock:
            ordered = sorted(self._registrations.values(), key=lambda r: r.stop_priority)

        stuck: List[str] = []
        for registration in ordered:
            thread = registration.thread
            if self._log:
                self._log.info("Stopping thread", extra={"thread": thread.name})
            thread.request_stop()
            thread.join(timeout=timeout_per_thread_s)
            if thread.is_alive():
                stuck.append(thread.name)
                if self._log:
                    self._log.error(
                        "Thread did not stop within timeout",
                        extra={"thread": thread.name, "timeout_s": timeout_per_thread_s},
                    )
        return stuck

    # ── Health / monitoring ───────────────────────────────────────────────

    def health_snapshot(self) -> Dict[str, ThreadHealth]:
        """Return every registered thread's current ThreadHealth, by name."""
        with self._lock:
            registrations = list(self._registrations.values())
        return {r.thread.name: r.thread.health for r in registrations}

    def check_for_stalled(self, *, max_age_s: Optional[float] = None) -> List[str]:
        """Return names of threads that are RUNNING/ERROR but heartbeat-stale.

        Args:
            max_age_s:  If given, overrides every thread's individually
                        registered max_heartbeat_age_s for this one check.
                        If omitted, each thread is checked against the
                        threshold it was registered with.

        Intended to be polled periodically by something already on a
        cycle — see module docstring.
        """
        with self._lock:
            registrations = list(self._registrations.values())

        stalled = []
        for registration in registrations:
            threshold = (
                max_age_s if max_age_s is not None else registration.max_heartbeat_age_s
            )
            if registration.thread.health.is_stale(threshold):
                stalled.append(registration.thread.name)
        return stalled

    def __repr__(self) -> str:
        with self._lock:
            names = list(self._registrations.keys())
        return f"ThreadManager(threads={names}, started={self._started})"