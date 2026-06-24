"""
ivf_system/events/event_types.py
=================================
Enumeration of every signal the IVF system can publish or subscribe to.

RESPONSIBILITY:
  Single source of truth for all event names.
  Zero logic.  Zero I/O.  Zero imports beyond stdlib.

RULES:
  - All inter-subsystem signals must be represented here.
  - No string literals for event names anywhere else in the codebase.
  - Adding a new event = adding one line here + updating the bus subscribers.
  - Events carry NO large payloads.  Use the ``data`` dict for small metadata
    only (IDs, flags, scalar values).  Large data flows through queues.

EVENT GROUPS
------------
SESSION     : Lifecycle of one clinical IVF session.
PIPELINE    : AI pipeline state changes.
DETECTION   : Detection subsystem signals.
SELECTION   : Sperm candidate selection signals.
STAGE       : XY robotic stage command signals.
LASER       : Laser/micromanipulation tool signals.
DATABASE    : Persistence layer signals.
GUI         : User interface interaction signals.
SYSTEM      : Cross-cutting system health signals.
"""

from __future__ import annotations

from enum import Enum, auto


class EventType(Enum):
    """All publish/subscribe signals in the IVF system.

    Grouped by subsystem for readability.
    Each value is a unique auto-generated integer — never compared by value,
    always compared by identity (``event == EventType.SESSION_STARTED``).
    """

    # ── SESSION ───────────────────────────────────────────────────────────
    SESSION_STARTED      = auto()   # Operator pressed Start; session_id assigned
    SESSION_ENDED        = auto()   # Operator pressed Stop or auto-stop triggered
    SESSION_SAVED        = auto()   # Session data flushed to SQLite successfully

    # ── PIPELINE ──────────────────────────────────────────────────────────
    PIPELINE_STARTED     = auto()   # AI thread is running and processing frames
    PIPELINE_STOPPED     = auto()   # AI thread has exited its processing loop
    PIPELINE_ERROR       = auto()   # Unrecoverable error in AI pipeline
    FRAME_PROCESSED      = auto()   # One frame completed the full AI pipeline

    # ── DETECTION ─────────────────────────────────────────────────────────
    DETECTION_READY      = auto()   # YOLOv8 model loaded and warmed up
    TRACK_LOST           = auto()   # A previously tracked sperm ID disappeared

    # ── SELECTION ─────────────────────────────────────────────────────────
    CANDIDATE_SCORED     = auto()   # Scoring completed for one tracked sperm
    BEST_SPERM_SELECTED  = auto()   # Optimal candidate chosen; stage move imminent
    SELECTION_CONFIRMED  = auto()   # Operator confirmed the selected candidate

    # ── STAGE ─────────────────────────────────────────────────────────────
    STAGE_MOVE_REQUESTED = auto()   # AI requested stage move to (x_mm, y_mm)
    STAGE_MOVE_STARTED   = auto()   # STM32 ACK received; stage is in motion
    STAGE_MOVE_COMPLETED = auto()   # Stage reached target position
    STAGE_MOVE_FAILED    = auto()   # ACK timeout or out-of-bounds rejection
    STAGE_HOMED          = auto()   # Homing sequence completed successfully
    STAGE_EMERGENCY_STOP = auto()   # Hard stop triggered (operator or watchdog)

    # ── LASER ─────────────────────────────────────────────────────────────
    LASER_FIRE_REQUESTED = auto()   # AI/operator requested laser pulse
    LASER_FIRED          = auto()   # Laser pulse sent to STM32
    LASER_READY          = auto()   # Warm-up complete; laser is ready to fire
    LASER_ERROR          = auto()   # Laser failed to respond or serial error

    # ── DATABASE ──────────────────────────────────────────────────────────
    DB_WRITE_QUEUED      = auto()   # Record placed in db_queue
    DB_WRITE_COMPLETED   = auto()   # Record committed to SQLite
    DB_ERROR             = auto()   # Write failed after retry

    # ── GUI ───────────────────────────────────────────────────────────────
    GUI_READY            = auto()   # CustomTkinter window fully initialised
    GUI_OPERATOR_CONFIRM = auto()   # Operator clicked Confirm Selection
    GUI_OPERATOR_CANCEL  = auto()   # Operator clicked Cancel / Abort
    GUI_OVERLAY_UPDATE   = auto()   # New overlay frame ready to render

    # ── SYSTEM ────────────────────────────────────────────────────────────
    SHUTDOWN_REQUESTED   = auto()   # Graceful shutdown initiated (any source)
    SHUTDOWN_COMPLETE    = auto()   # All threads stopped; safe to exit process
    WATCHDOG_ALERT       = auto()   # Thread heartbeat missed; degraded operation
    HARDWARE_CONNECTED   = auto()   # Stage or laser serial port opened
    HARDWARE_DISCONNECTED = auto()  # Serial port lost unexpectedly


# ─────────────────────────────────────────────
# CONVENIENCE SETS  (for subscriber filtering)
# ─────────────────────────────────────────────

#: Events that require hardware to be connected before publishing.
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

#: Events that must be logged at WARNING level or above.
HIGH_PRIORITY_EVENTS: frozenset[EventType] = frozenset({
    EventType.PIPELINE_ERROR,
    EventType.STAGE_MOVE_FAILED,
    EventType.STAGE_EMERGENCY_STOP,
    EventType.LASER_ERROR,
    EventType.DB_ERROR,
    EventType.WATCHDOG_ALERT,
    EventType.HARDWARE_DISCONNECTED,
    EventType.SHUTDOWN_REQUESTED,
})