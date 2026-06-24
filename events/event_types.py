"""
ivf_system/events/event_types.py
=================================
Enumeration of every signal the IVF system can publish or subscribe to.

FIX (Phase 12 review):
  Added missing session lifecycle events that SessionManager publishes:
    SESSION_PAUSED, SESSION_RESUMED, SESSION_COMPLETED,
    SESSION_CANCELLED, SESSION_FAILED
  These were defined only as SessionState enum values; they must also
  exist as EventType values so EventBus.publish() can route them.

  SESSION_ENDED and SESSION_SAVED are retained for backward compatibility
  with any existing subscriber that may reference them.
"""

from __future__ import annotations

from enum import Enum, auto


class EventType(Enum):

    # ── SESSION ───────────────────────────────────────────────────────────
    SESSION_STARTED      = auto()   # Operator pressed Start; session_id assigned
    SESSION_PAUSED       = auto()   # Operator paused the active session
    SESSION_RESUMED      = auto()   # Operator resumed after a pause
    SESSION_COMPLETED    = auto()   # Session ended successfully (operator confirmed)
    SESSION_CANCELLED    = auto()   # Session aborted by operator
    SESSION_FAILED       = auto()   # System fault forced session termination
    # Legacy aliases kept for any subscriber referencing them
    SESSION_ENDED        = auto()   # Deprecated — prefer SESSION_COMPLETED/CANCELLED/FAILED
    SESSION_SAVED        = auto()   # Session data flushed to SQLite successfully

    # ── PIPELINE ──────────────────────────────────────────────────────────
    PIPELINE_STARTED     = auto()
    PIPELINE_STOPPED     = auto()
    PIPELINE_ERROR       = auto()
    FRAME_PROCESSED      = auto()

    # ── DETECTION ─────────────────────────────────────────────────────────
    DETECTION_READY      = auto()
    TRACK_LOST           = auto()

    # ── SELECTION ─────────────────────────────────────────────────────────
    CANDIDATE_SCORED     = auto()
    BEST_SPERM_SELECTED  = auto()
    SELECTION_CONFIRMED  = auto()

    # ── STAGE ─────────────────────────────────────────────────────────────
    STAGE_MOVE_REQUESTED = auto()
    STAGE_MOVE_STARTED   = auto()
    STAGE_MOVE_COMPLETED = auto()
    STAGE_MOVE_FAILED    = auto()
    STAGE_HOMED          = auto()
    STAGE_EMERGENCY_STOP = auto()

    # ── LASER ─────────────────────────────────────────────────────────────
    LASER_FIRE_REQUESTED = auto()
    LASER_FIRED          = auto()
    LASER_READY          = auto()
    LASER_ERROR          = auto()

    # ── DATABASE ──────────────────────────────────────────────────────────
    DB_WRITE_QUEUED      = auto()
    DB_WRITE_COMPLETED   = auto()
    DB_ERROR             = auto()

    # ── GUI ───────────────────────────────────────────────────────────────
    GUI_READY            = auto()
    GUI_OPERATOR_CONFIRM = auto()
    GUI_OPERATOR_CANCEL  = auto()
    GUI_OVERLAY_UPDATE   = auto()

    # ── SYSTEM ────────────────────────────────────────────────────────────
    SHUTDOWN_REQUESTED    = auto()
    SHUTDOWN_COMPLETE     = auto()
    WATCHDOG_ALERT        = auto()
    HARDWARE_CONNECTED    = auto()
    HARDWARE_DISCONNECTED = auto()


# ── Convenience sets ──────────────────────────────────────────────────────────

HARDWARE_EVENTS: frozenset[EventType] = frozenset({
    EventType.STAGE_MOVE_REQUESTED,
    EventType.STAGE_MOVE_STARTED,
    EventType.STAGE_MOVE_COMPLETED,
    EventType.STAGE_MOVE_FAILED,
    EventType.STAGE_HOMED,
    EventType.STAGE_EMERGENCY_STOP,
    EventType.LASER_FIRE_REQUESTED,
    EventType.LASER_FIRED,
    EventType.LASER_READY,
    EventType.LASER_ERROR,
})

HIGH_PRIORITY_EVENTS: frozenset[EventType] = frozenset({
    EventType.PIPELINE_ERROR,
    EventType.STAGE_MOVE_FAILED,
    EventType.STAGE_EMERGENCY_STOP,
    EventType.LASER_ERROR,
    EventType.DB_ERROR,
    EventType.WATCHDOG_ALERT,
    EventType.HARDWARE_DISCONNECTED,
    EventType.SHUTDOWN_REQUESTED,
    EventType.SESSION_FAILED,        # Added: session failure is high-priority
})

#: Terminal session events — DatabaseThread subscribes to all three.
SESSION_TERMINAL_EVENTS: frozenset[EventType] = frozenset({
    EventType.SESSION_COMPLETED,
    EventType.SESSION_CANCELLED,
    EventType.SESSION_FAILED,
})