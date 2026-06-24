"""
ivf_system/session/session_state.py
=====================================
Session lifecycle states, immutable session data model, and
exception vocabulary for the IVF Sperm Selection System.

RESPONSIBILITY:
  1. Define the SessionState enum — every state a session can occupy.
  2. Define the ALLOWED_SESSION_TRANSITIONS table — enforced by
     SessionManager on every state change, exactly as thread_state.py
     enforces the thread state machine.
  3. Define SessionData — an immutable-in-spirit dataclass carrying
     all metadata about one active or completed session.
  4. Define SpermSelectionRecord — one entry in the selection log
     accumulated during a session.
  5. Define SessionError — raised on any illegal operation
     (start when active, pause when not running, etc.).

RULES:
  - Zero I/O.  Zero imports from any other ivf_system package.
  - No business logic.  Pure data + transition table.
  - SessionData uses UUID4 for session_id — generated once at
    session start, never changed, never replaced with an integer.
  - All timestamps are UTC ISO-8601 strings (not raw floats) so they
    are human-readable in log files, JSON exports, and SQLite text
    columns without conversion at read time.

STATE MACHINE:
  Normal path:
    IDLE → ACTIVE → COMPLETED

  Pause/resume:
    ACTIVE → PAUSED → ACTIVE

  Operator abort:
    ACTIVE  → CANCELLED
    PAUSED  → CANCELLED

  System fault:
    ACTIVE  → FAILED
    PAUSED  → FAILED

  COMPLETED, CANCELLED, and FAILED are terminal.
  A new session always starts from IDLE (SessionManager resets to IDLE
  after any terminal state).

TRANSITION TABLE:
    IDLE        → ACTIVE
    ACTIVE      → PAUSED, COMPLETED, CANCELLED, FAILED
    PAUSED      → ACTIVE, CANCELLED, FAILED
    COMPLETED   → (terminal)
    CANCELLED   → (terminal)
    FAILED      → (terminal)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import List, Optional


# ─────────────────────────────────────────────
# EXCEPTION
# ─────────────────────────────────────────────

class SessionError(RuntimeError):
    """Raised when a session operation violates the state machine.

    Examples:
        - start() called while a session is already ACTIVE
        - pause() called when state is not ACTIVE
        - complete() called when state is not ACTIVE
        - cancel() called from a terminal state

    Keeping this separate from ValueError / RuntimeError lets the
    ApplicationManager and GUI catch it specifically and display a
    meaningful clinical error message.
    """


# ─────────────────────────────────────────────
# STATE ENUM
# ─────────────────────────────────────────────

class SessionState(Enum):
    """Lifecycle states for one IVF sperm selection session.

    IDLE:
        No session in progress.  SessionManager is ready to accept
        a start() call.  This is also the state after any terminal
        state — the manager resets here so a new session can begin.

    ACTIVE:
        A session is in progress.  The AI pipeline is running,
        sperm candidates are being evaluated, and selections are
        being logged.

    PAUSED:
        The operator temporarily suspended the session (e.g. to
        reposition the dish or adjust microscope focus).  No new
        selections are logged while paused.  The pipeline may
        continue running for preview purposes.

    COMPLETED:
        The operator confirmed the session ended successfully.
        All accumulated data is available for the database layer.
        Terminal — no further transitions.

    CANCELLED:
        The operator deliberately aborted the session.
        Partial data is preserved for audit purposes.
        Terminal — no further transitions.

    FAILED:
        A system fault (hardware crash, AI pipeline failure, UART
        timeout) forced the session to end unexpectedly.
        The failure reason is stored in SessionData.failure_reason.
        Terminal — no further transitions.
    """
    IDLE      = auto()
    ACTIVE    = auto()
    PAUSED    = auto()
    COMPLETED = auto()
    CANCELLED = auto()
    FAILED    = auto()


# ─────────────────────────────────────────────
# TRANSITION TABLE
# ─────────────────────────────────────────────

#: Legal next-states for each current SessionState.
#: Enforced by SessionManager._transition() on every state change.
ALLOWED_SESSION_TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.IDLE:      frozenset({SessionState.ACTIVE}),
    SessionState.ACTIVE:    frozenset({
                                SessionState.PAUSED,
                                SessionState.COMPLETED,
                                SessionState.CANCELLED,
                                SessionState.FAILED,
                            }),
    SessionState.PAUSED:    frozenset({
                                SessionState.ACTIVE,
                                SessionState.CANCELLED,
                                SessionState.FAILED,
                            }),
    SessionState.COMPLETED: frozenset(),   # terminal
    SessionState.CANCELLED: frozenset(),   # terminal
    SessionState.FAILED:    frozenset(),   # terminal
}

#: States in which new sperm selections are accepted.
SELECTION_ACCEPTING_STATES: frozenset[SessionState] = frozenset({
    SessionState.ACTIVE,
})

#: Terminal states — no further transitions possible.
TERMINAL_SESSION_STATES: frozenset[SessionState] = frozenset({
    SessionState.COMPLETED,
    SessionState.CANCELLED,
    SessionState.FAILED,
})


# ─────────────────────────────────────────────
# SPERM SELECTION RECORD
# ─────────────────────────────────────────────

@dataclass
class SpermSelectionRecord:
    """One sperm candidate selection event logged during a session.

    Accumulated in SessionData.selections as BEST_SPERM_SELECTED
    events arrive from the AI layer.

    Fields:
        track_id:       ByteTrack persistent integer ID for this sperm.
        combined_score: Final combined score (0.0–1.0) from the scorer.
        motion_score:   Motion component of the combined score.
        morph_score:    Morphology component of the combined score.
        cx_px:          Centroid X in image pixel coordinates.
        cy_px:          Centroid Y in image pixel coordinates.
        predicted_x_px: Kalman-predicted future X (pixel).
        predicted_y_px: Kalman-predicted future Y (pixel).
        x_mm:           Stage X in millimetres (after pixel→mm conversion).
        y_mm:           Stage Y in millimetres.
        selected_by:    "AI" for autonomous selection, "OPERATOR" for
                        manual override via GUI.
        timestamp_utc:  UTC ISO-8601 string when this event was logged.
    """
    track_id:        int
    combined_score:  float
    motion_score:    float
    morph_score:     float
    cx_px:           float
    cy_px:           float
    predicted_x_px:  float
    predicted_y_px:  float
    x_mm:            float
    y_mm:            float
    selected_by:     str = "AI"
    timestamp_utc:   str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ─────────────────────────────────────────────
# SESSION DATA
# ─────────────────────────────────────────────

@dataclass
class SessionData:
    """Complete data record for one IVF sperm selection session.

    Created once at session start and mutated only by SessionManager
    under its internal lock.  The database layer receives a copy of
    this dataclass (never the live reference) when it needs to persist.

    Identity:
        session_id is a UUID4 string generated once at start().
        It never changes for the lifetime of this session.
        Format: "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx"

    Timestamps:
        All timestamps are UTC ISO-8601 strings.
        Using strings (not floats) means they are human-readable
        in log files, JSON exports, and SQLite TEXT columns
        without any conversion layer.

    Operator metadata:
        operator_id and clinic_id are free-form strings supplied
        by the GUI at session start.  They default to empty string
        (valid — not every deployment requires them) so the system
        can start a session without a full patient intake form.
    """

    # ── Identity ──────────────────────────────────────────────────────────
    session_id:       str   = field(default_factory=lambda: str(uuid.uuid4()))
    patient_id:       str   = ""       # free-form: name, MRN, or anonymised ID
    operator_id:      str   = ""       # from AppSettings.session.operator_id
    clinic_id:        str   = ""       # from AppSettings.session.clinic_id

    # ── Timestamps ────────────────────────────────────────────────────────
    started_at_utc:   str   = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ended_at_utc:     Optional[str] = None   # set when session reaches a terminal state
    paused_at_utc:    Optional[str] = None   # set when PAUSED; cleared on ACTIVE resume

    # ── Counters ─────────────────────────────────────────────────────────
    total_frames_processed: int = 0
    total_sperms_detected:  int = 0
    total_tracks_evaluated: int = 0

    # ── Selections ───────────────────────────────────────────────────────
    selections: List[SpermSelectionRecord] = field(default_factory=list)

    # ── Outcome ──────────────────────────────────────────────────────────
    final_state:      Optional[str] = None   # SessionState.name at terminal
    failure_reason:   Optional[str] = None   # set only on FAILED

    # ── Notes ─────────────────────────────────────────────────────────────
    operator_notes:   str = ""

    def duration_seconds(self) -> Optional[float]:
        """Elapsed seconds from start to end (or now if still active).

        Returns None only if started_at_utc is somehow malformed —
        which should never happen given it is set by the dataclass
        default_factory at construction time.
        """
        try:
            start = datetime.fromisoformat(self.started_at_utc)
            end_str = self.ended_at_utc
            end = datetime.fromisoformat(end_str) if end_str else datetime.now(timezone.utc)
            return (end - start).total_seconds()
        except (ValueError, TypeError):
            return None

    def selection_count(self) -> int:
        """Number of sperm selection events logged this session."""
        return len(self.selections)

    def best_selection(self) -> Optional[SpermSelectionRecord]:
        """The selection with the highest combined_score, or None."""
        if not self.selections:
            return None
        return max(self.selections, key=lambda s: s.combined_score)