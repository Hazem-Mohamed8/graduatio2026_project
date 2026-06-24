"""
ivf_system/session
==================
Session lifecycle management for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from session_state or session_manager submodules.

    from ivf_system.session import (
        SessionManager,
        SessionState,
        SessionData,
        SpermSelectionRecord,
        SessionError,
        ALLOWED_SESSION_TRANSITIONS,
        SELECTION_ACCEPTING_STATES,
        TERMINAL_SESSION_STATES,
    )

Package responsibilities
------------------------
This package tracks the lifecycle of one IVF sperm selection procedure.

ONE session at a time.  No persistence.  No factory.  No repository.

SessionManager is the only class external code ever constructs.
Everything else in this package is data and state-machine vocabulary
that SessionManager uses internally and that the database layer reads
from event payloads.

Boot sequence (ApplicationManager only):
    session_mgr = SessionManager(
        event_bus=bus,
        logger=get_logger("session"),
    )
    session_mgr.subscribe_to_bus()   # must be called before threads start

GUI integration:
    session_mgr.start(patient_id="P-00142", operator_id="Dr. Smith")
    session_mgr.pause()
    session_mgr.resume()
    session_mgr.complete(operator_notes="Excellent sample")
    info = session_mgr.current_info()   # dict for overlay display

System fault integration (ApplicationManager / watchdog):
    session_mgr.fail(reason="UARTThread crashed")

AI thread integration (counter increments only):
    session_mgr.increment_frames()
    session_mgr.increment_detections(n)

Events published by SessionManager:
    SESSION_STARTED     — session begins
    SESSION_PAUSED      — operator paused
    SESSION_RESUMED     — operator resumed
    SESSION_COMPLETED   — session ended successfully
    SESSION_CANCELLED   — operator aborted
    SESSION_FAILED      — system fault ended the session

Events consumed by SessionManager:
    BEST_SPERM_SELECTED — AI layer notifies of a new best candidate;
                          SessionManager logs a SpermSelectionRecord

Session identity:
    Every session carries a UUID4 session_id generated at start().
    This ID is stable for the entire lifetime of the session and is
    embedded in all event payloads, log entries, and (in Phase 12)
    database rows.

State machine:
    IDLE → ACTIVE → COMPLETED   (normal path)
    ACTIVE → PAUSED → ACTIVE    (pause/resume)
    ACTIVE / PAUSED → CANCELLED (operator abort)
    ACTIVE / PAUSED → FAILED    (system fault)
    COMPLETED / CANCELLED / FAILED are terminal.
    SessionManager resets to IDLE after any terminal state so a
    new session can begin without constructing a new instance.
"""

from ivf_system.session.session_manager import SessionManager
from ivf_system.session.session_state import (
    ALLOWED_SESSION_TRANSITIONS,
    SELECTION_ACCEPTING_STATES,
    TERMINAL_SESSION_STATES,
    SessionData,
    SessionError,
    SessionState,
    SpermSelectionRecord,
)

__all__ = [
    # Primary entry point — the only class external code constructs
    "SessionManager",
    # State machine vocabulary
    "SessionState",
    "ALLOWED_SESSION_TRANSITIONS",
    "SELECTION_ACCEPTING_STATES",
    "TERMINAL_SESSION_STATES",
    # Data models — used by database layer and GUI
    "SessionData",
    "SpermSelectionRecord",
    # Exception — catch this in GUI and ApplicationManager
    "SessionError",
]