"""
ivf_system/threads/thread_state.py
====================================
Lifecycle states and health snapshot for every managed thread.

RESPONSIBILITY:
  1. Define the single, enforced state machine every managed thread moves
     through (CREATED → STARTING → RUNNING → STOPPING → STOPPED), plus the
     two failure states (ERROR, CRASHED).
  2. Define ThreadHealth — an immutable-in-spirit snapshot used by
     ThreadManager (and later a watchdog tick / GUI status panel) to
     answer "is this thread alive and making progress?" without touching
     the live thread object.

RULES:
  - Zero threading.Thread import here. Pure data + a transition-validity
    table. No opinion on HOW a thread runs — only on which states/
    transitions are legal.
  - An invalid transition raises ThreadStateError rather than silently
    happening. In a medical device, "this should never happen" must be
    loud, not silently tolerated.
  - ThreadHealth is a plain (non-frozen) dataclass. BaseThread mutates its
    OWN private fields under a lock and hands out a freshly constructed
    ThreadHealth per call to `.health` — callers never receive a
    reference to anything BaseThread keeps mutating.

USAGE:
    from ivf_system.threads.thread_state import ThreadState, ThreadHealth

    if new_state not in ALLOWED_TRANSITIONS[old_state]:
        raise ThreadStateError(...)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


# ─────────────────────────────────────────────
# EXCEPTION
# ─────────────────────────────────────────────

class ThreadStateError(RuntimeError):
    """Raised when an illegal state transition is attempted.

    Kept separate from ThreadManagerError (thread_manager.py) so the
    application layer can distinguish "a thread's own state machine was
    violated" (a bug inside BaseThread or a subclass) from "the registry
    was misused" (a bug in boot/shutdown sequencing).
    """


# ─────────────────────────────────────────────
# STATE ENUM
# ─────────────────────────────────────────────

class ThreadState(Enum):
    """Lifecycle states for every BaseThread subclass.

    Normal path:
        CREATED → STARTING → RUNNING → STOPPING → STOPPED

    Failure paths:
        STARTING → CRASHED   (on_setup() raised — the loop never ran)
        RUNNING  → ERROR     (one on_iteration() raised — recoverable;
                               the thread logs it and keeps looping)
        ERROR    → RUNNING   (next iteration succeeded — self-healing)
        RUNNING/ERROR → CRASHED
                              (consecutive failures exceeded the configured
                               threshold — unrecoverable; the loop exits)

    CRASHED and STOPPED are terminal. A crashed thread is never resumed —
    recovery means the ApplicationManager constructs a fresh instance and
    registers it with ThreadManager again.
    """
    CREATED  = auto()
    STARTING = auto()
    RUNNING  = auto()
    ERROR    = auto()
    STOPPING = auto()
    STOPPED  = auto()
    CRASHED  = auto()


#: Legal next-states for each current state. Enforced by BaseThread on
#: every transition.
ALLOWED_TRANSITIONS: dict[ThreadState, frozenset[ThreadState]] = {
    ThreadState.CREATED:  frozenset({ThreadState.STARTING}),
    ThreadState.STARTING: frozenset({ThreadState.RUNNING, ThreadState.CRASHED}),
    ThreadState.RUNNING:  frozenset({ThreadState.ERROR, ThreadState.STOPPING, ThreadState.CRASHED}),
    ThreadState.ERROR:    frozenset({ThreadState.RUNNING, ThreadState.STOPPING, ThreadState.CRASHED}),
    ThreadState.STOPPING: frozenset({ThreadState.STOPPED, ThreadState.CRASHED}),
    ThreadState.STOPPED:  frozenset(),   # terminal
    ThreadState.CRASHED:  frozenset(),   # terminal
}

#: States in which the thread is considered "alive" for watchdog purposes.
ACTIVE_STATES: frozenset[ThreadState] = frozenset({
    ThreadState.STARTING,
    ThreadState.RUNNING,
    ThreadState.ERROR,
})

#: Terminal states — once reached, the thread object is done forever.
TERMINAL_STATES: frozenset[ThreadState] = frozenset({
    ThreadState.STOPPED,
    ThreadState.CRASHED,
})


# ─────────────────────────────────────────────
# HEALTH SNAPSHOT
# ─────────────────────────────────────────────

@dataclass
class ThreadHealth:
    """Point-in-time snapshot of one managed thread's health.

    Produced by BaseThread.health (a property that copies its internal,
    lock-protected state) and consumed by ThreadManager.health_snapshot()
    / check_for_stalled(), and — in a later phase — a GUI status panel.

    Fields:
        name:               Thread name (matches threading.Thread.name).
        state:              Current ThreadState.
        started_at:         Monotonic time when STARTING began, or None.
        last_heartbeat:     Monotonic time of the most recent successful
                            on_iteration() call. This is what staleness
                            is measured against.
        iteration_count:    Total successful on_iteration() calls.
        error_count:        Total on_iteration() calls that raised
                            (lifetime total, not just the current streak).
        last_error_message: str(exception) from the most recent error,
                            or None if no error has occurred yet.
        last_error_at:      Monotonic time of the most recent error,
                            or None.
    """
    name:               str
    state:              ThreadState
    started_at:         Optional[float] = None
    last_heartbeat:     Optional[float] = None
    iteration_count:    int = 0
    error_count:        int = 0
    last_error_message: Optional[str] = None
    last_error_at:      Optional[float] = None

    def heartbeat_age_s(self, *, now: Optional[float] = None) -> Optional[float]:
        """Seconds since the last successful loop iteration.

        Returns None if the thread has never completed a single iteration
        (e.g. still STARTING, or on_setup() is slow). Callers should treat
        None as "not yet measurable", not as "stalled".
        """
        if self.last_heartbeat is None:
            return None
        return (now if now is not None else time.monotonic()) - self.last_heartbeat

    def is_stale(self, max_age_s: float, *, now: Optional[float] = None) -> bool:
        """True if this thread claims to be alive but has gone silent too long.

        A thread in STARTING, STOPPING, STOPPED, or CRASHED is never
        "stale" by this definition — staleness only describes a thread
        that is supposed to be looping (RUNNING/ERROR) but isn't heard
        from recently.
        """
        if self.state not in ACTIVE_STATES:
            return False
        age = self.heartbeat_age_s(now=now)
        return age is not None and age > max_age_s