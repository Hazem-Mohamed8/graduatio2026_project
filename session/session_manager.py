"""
ivf_system/session/session_manager.py
=======================================
Session lifecycle manager for the IVF Sperm Selection System.

RESPONSIBILITY:
  1. Enforce the session state machine (IDLE → ACTIVE → … → terminal).
  2. Accept start/pause/resume/complete/cancel/fail calls from the GUI
     and ApplicationManager.
  3. Subscribe to EventType.BEST_SPERM_SELECTED to accumulate sperm
     selection records during an active session.
  4. Publish session lifecycle events to the EventBus so the GUI,
     DatabaseThread (Phase 12), and any future audit layer can react
     without polling.
  5. Track live session statistics (frames processed, sperms detected)
     via increment methods called by the AIThread result handler.

RULES:
  - ONE active session at a time. start() raises SessionError if a
    session is already active.
  - NO persistence logic. SessionManager holds SessionData in memory.
    The database layer (Phase 12) subscribes to SESSION_COMPLETED /
    SESSION_CANCELLED / SESSION_FAILED and receives a copy of
    SessionData via the event payload to persist.
  - NO factory. NO repository. SessionData is constructed inline.
  - Thread-safe: every public method acquires self._lock before
    reading or mutating self._session or self._state.
  - EventBus callbacks (on_sperm_selected) are called on the
    PUBLISHER's thread (AIThread), not on a SessionManager-owned
    thread. The lock ensures no race with concurrent GUI calls.
  - SessionManager is constructed ONCE by ApplicationManager and
    injected into every subsystem that needs it.
  - Raises SessionError (not ValueError / RuntimeError) so callers
    can distinguish session-logic violations from other errors.

EVENTS PUBLISHED:
    SESSION_STARTED     — payload: session_id, patient_id, operator_id
    SESSION_PAUSED      — payload: session_id, elapsed_s
    SESSION_RESUMED     — payload: session_id, paused_duration_s
    SESSION_COMPLETED   — payload: session_id, duration_s, selection_count,
                                   session_data (full SessionData as dict)
    SESSION_CANCELLED   — payload: session_id, duration_s, reason
    SESSION_FAILED      — payload: session_id, duration_s, failure_reason

EVENTS SUBSCRIBED:
    BEST_SPERM_SELECTED — expected payload keys:
        track_id, combined_score, motion_score, morph_score,
        cx_px, cy_px, predicted_x_px, predicted_y_px,
        x_mm, y_mm, selected_by (optional, default "AI")

USAGE:
    # Boot (ApplicationManager):
    session_mgr = SessionManager(
        event_bus=bus,
        logger=get_logger("session"),
    )
    session_mgr.subscribe_to_bus()   # registers BEST_SPERM_SELECTED listener

    # GUI — Start button:
    session_mgr.start(patient_id="P-00142", operator_id="Dr. Smith")

    # GUI — Pause button:
    session_mgr.pause()

    # GUI — Resume button:
    session_mgr.resume()

    # GUI — End Session button:
    session_mgr.complete(operator_notes="Good motility sample")

    # Hardware fault (ApplicationManager / watchdog):
    session_mgr.fail(reason="UARTThread crashed")

    # Read live stats for GUI overlay (any thread, read-only):
    info = session_mgr.current_info()
"""

from __future__ import annotations

import copy
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Optional

from ivf_system.session.session_state import (
    ALLOWED_SESSION_TRANSITIONS,
    SELECTION_ACCEPTING_STATES,
    TERMINAL_SESSION_STATES,
    SessionData,
    SessionError,
    SessionState,
    SpermSelectionRecord,
)

# EventBus and EventType imported lazily-ish via TYPE_CHECKING guard
# so this module can be unit-tested without the full events package on
# the path.  In production they are always present.
try:
    from ivf_system.events import EventBus, EventType
    _EVENTS_AVAILABLE = True
except ImportError:  # pragma: no cover
    EventBus = None      # type: ignore[assignment, misc]
    EventType = None     # type: ignore[assignment, misc]
    _EVENTS_AVAILABLE = False


class SessionManager:
    """Owns the lifecycle of exactly one active IVF session at a time.

    Constructed once by ApplicationManager, injected wherever needed.
    Thread-safe: all public methods are protected by an internal RLock
    (re-entrant so subscribe_to_bus / on_sperm_selected can safely call
    internal helpers that also acquire the lock).

    Args:
        event_bus:  EventBus instance.  If None, events are not published
                    and BEST_SPERM_SELECTED is not subscribed to.
                    Passing None is only acceptable in unit tests.
        logger:     A logging.Logger (get_logger("session")).
                    May be None in unit tests.
    """

    def __init__(
        self,
        event_bus: Optional[Any] = None,
        logger: Optional[Any] = None,
    ) -> None:
        self._bus = event_bus
        self._log = logger
        self._lock = threading.RLock()   # RLock: on_sperm_selected → _log_selection

        self._state: SessionState = SessionState.IDLE
        self._session: Optional[SessionData] = None

        # Monotonic reference for pause duration calculation
        self._paused_at_monotonic: Optional[float] = None
        self._total_paused_seconds: float = 0.0

    # ─────────────────────────────────────────────
    # BUS SUBSCRIPTION
    # ─────────────────────────────────────────────

    def subscribe_to_bus(self) -> None:
        """Register on the EventBus to receive BEST_SPERM_SELECTED events.

        Must be called once at boot, after the bus is constructed and
        before any thread starts publishing.  Idempotent in the sense
        that calling it twice will register the callback twice — the
        caller (ApplicationManager) must not do that.

        No-op if event_bus was not provided (unit-test path).
        """
        if self._bus is None or not _EVENTS_AVAILABLE:
            return
        self._bus.subscribe(EventType.BEST_SPERM_SELECTED, self.on_sperm_selected)
        if self._log:
            self._log.info("SessionManager subscribed to BEST_SPERM_SELECTED")

    # ─────────────────────────────────────────────
    # LIFECYCLE — PUBLIC API
    # ─────────────────────────────────────────────

    def start(
        self,
        patient_id: str = "",
        operator_id: str = "",
        clinic_id: str = "",
        operator_notes: str = "",
    ) -> str:
        """Start a new session.

        Args:
            patient_id:     Free-form patient identifier (name, MRN, etc.).
            operator_id:    Clinician performing the procedure.
            clinic_id:      Clinic or lab identifier.
            operator_notes: Pre-session notes from the operator.

        Returns:
            The UUID4 session_id string for the newly created session.

        Raises:
            SessionError: A session is already active (state != IDLE).
        """
        with self._lock:
            self._require_state(SessionState.IDLE, operation="start")

            self._session = SessionData(
                patient_id=patient_id,
                operator_id=operator_id,
                clinic_id=clinic_id,
                operator_notes=operator_notes,
            )
            self._total_paused_seconds = 0.0
            self._paused_at_monotonic = None
            self._transition(SessionState.ACTIVE)

            session_id = self._session.session_id

        if self._log:
            self._log.info(
                "Session started",
                extra={
                    "session_id": session_id,
                    "patient_id": patient_id,
                    "operator_id": operator_id,
                },
            )

        self._publish(
            EventType.SESSION_STARTED,
            {
                "session_id":  session_id,
                "patient_id":  patient_id,
                "operator_id": operator_id,
                "clinic_id":   clinic_id,
            },
        )
        return session_id

    def pause(self) -> None:
        """Pause the active session.

        The operator may pause to reposition the dish or adjust optics.
        No new sperm selections are accepted while paused.

        Raises:
            SessionError: State is not ACTIVE.
        """
        import time as _time

        with self._lock:
            self._require_state(SessionState.ACTIVE, operation="pause")
            self._paused_at_monotonic = _time.monotonic()

            now_utc = datetime.now(timezone.utc).isoformat()
            assert self._session is not None
            self._session.paused_at_utc = now_utc

            elapsed = self._session.duration_seconds() or 0.0
            session_id = self._session.session_id
            self._transition(SessionState.PAUSED)

        if self._log:
            self._log.info(
                "Session paused",
                extra={"session_id": session_id, "elapsed_s": round(elapsed, 1)},
            )
        self._publish(
            EventType.SESSION_PAUSED,
            {"session_id": session_id, "elapsed_s": round(elapsed, 1)},
        )

    def resume(self) -> None:
        """Resume a paused session.

        Raises:
            SessionError: State is not PAUSED.
        """
        import time as _time

        with self._lock:
            self._require_state(SessionState.PAUSED, operation="resume")

            paused_duration = 0.0
            if self._paused_at_monotonic is not None:
                paused_duration = _time.monotonic() - self._paused_at_monotonic
                self._total_paused_seconds += paused_duration
                self._paused_at_monotonic = None

            assert self._session is not None
            self._session.paused_at_utc = None
            session_id = self._session.session_id
            self._transition(SessionState.ACTIVE)

        if self._log:
            self._log.info(
                "Session resumed",
                extra={
                    "session_id": session_id,
                    "paused_duration_s": round(paused_duration, 1),
                },
            )
        self._publish(
            EventType.SESSION_RESUMED,
            {
                "session_id": session_id,
                "paused_duration_s": round(paused_duration, 1),
            },
        )

    def complete(self, operator_notes: str = "") -> SessionData:
        """Mark the session as successfully completed.

        Args:
            operator_notes: Post-session notes from the operator.

        Returns:
            A deep copy of the final SessionData (safe to hand to
            the database layer without aliasing).

        Raises:
            SessionError: State is not ACTIVE.
        """
        with self._lock:
            self._require_state(SessionState.ACTIVE, operation="complete")
            assert self._session is not None

            now_utc = datetime.now(timezone.utc).isoformat()
            self._session.ended_at_utc = now_utc
            self._session.final_state = SessionState.COMPLETED.name
            if operator_notes:
                self._session.operator_notes = operator_notes

            self._transition(SessionState.COMPLETED)
            session_data = copy.deepcopy(self._session)
            session_id = session_data.session_id
            duration = session_data.duration_seconds() or 0.0
            n_selections = session_data.selection_count()

        if self._log:
            self._log.info(
                "Session completed",
                extra={
                    "session_id": session_id,
                    "duration_s": round(duration, 1),
                    "selections": n_selections,
                },
            )
        self._publish(
            EventType.SESSION_COMPLETED,
            {
                "session_id":      session_id,
                "duration_s":      round(duration, 1),
                "selection_count": n_selections,
                "session_data":    asdict(session_data),
            },
        )
        self._reset_to_idle()
        return session_data

    def cancel(self, reason: str = "") -> SessionData:
        """Cancel the session (operator-initiated abort).

        Valid from ACTIVE or PAUSED.

        Args:
            reason: Optional human-readable explanation for the cancellation.

        Returns:
            A deep copy of the SessionData at the time of cancellation.

        Raises:
            SessionError: State is not ACTIVE or PAUSED.
        """
        with self._lock:
            if self._state not in (SessionState.ACTIVE, SessionState.PAUSED):
                raise SessionError(
                    f"cancel() requires ACTIVE or PAUSED state, "
                    f"current state is {self._state.name}"
                )
            assert self._session is not None

            now_utc = datetime.now(timezone.utc).isoformat()
            self._session.ended_at_utc = now_utc
            self._session.final_state = SessionState.CANCELLED.name

            self._transition(SessionState.CANCELLED)
            session_data = copy.deepcopy(self._session)
            session_id = session_data.session_id
            duration = session_data.duration_seconds() or 0.0

        if self._log:
            self._log.warning(
                "Session cancelled",
                extra={
                    "session_id": session_id,
                    "duration_s": round(duration, 1),
                    "reason": reason,
                },
            )
        self._publish(
            EventType.SESSION_CANCELLED,
            {
                "session_id": session_id,
                "duration_s": round(duration, 1),
                "reason":     reason,
            },
        )
        self._reset_to_idle()
        return session_data

    def fail(self, reason: str) -> Optional[SessionData]:
        """Force the session into FAILED state due to a system fault.

        Called by the ApplicationManager or a watchdog when an
        unrecoverable hardware or software fault occurs mid-session.

        Valid from ACTIVE or PAUSED.  If no session is active,
        this is a no-op (the watchdog may fire this defensively).

        Args:
            reason: Machine-readable fault description
                    (e.g. "UARTThread crashed", "AI pipeline timeout").

        Returns:
            Deep copy of SessionData, or None if no session was active.
        """
        with self._lock:
            if self._state not in (SessionState.ACTIVE, SessionState.PAUSED):
                # No active session — defensive call, silently ignore
                if self._log:
                    self._log.debug(
                        "fail() called with no active session — ignored",
                        extra={"reason": reason},
                    )
                return None

            assert self._session is not None
            now_utc = datetime.now(timezone.utc).isoformat()
            self._session.ended_at_utc = now_utc
            self._session.final_state = SessionState.FAILED.name
            self._session.failure_reason = reason

            self._transition(SessionState.FAILED)
            session_data = copy.deepcopy(self._session)
            session_id = session_data.session_id
            duration = session_data.duration_seconds() or 0.0

        if self._log:
            self._log.error(
                "Session FAILED",
                extra={
                    "session_id": session_id,
                    "duration_s": round(duration, 1),
                    "failure_reason": reason,
                },
            )
        self._publish(
            EventType.SESSION_FAILED,
            {
                "session_id":     session_id,
                "duration_s":     round(duration, 1),
                "failure_reason": reason,
            },
        )
        self._reset_to_idle()
        return session_data

    # ─────────────────────────────────────────────
    # EVENT SUBSCRIBER
    # ─────────────────────────────────────────────

    def on_sperm_selected(self, event: Any) -> None:
        """Handle BEST_SPERM_SELECTED events from the AI layer.

        Called on the AIThread (the publisher's thread).
        Protected by _lock so concurrent GUI calls cannot race.

        Expected event.data keys:
            track_id, combined_score, motion_score, morph_score,
            cx_px, cy_px, predicted_x_px, predicted_y_px,
            x_mm, y_mm, selected_by (optional)

        Silently ignored if no session is in a selection-accepting state.
        """
        with self._lock:
            if self._state not in SELECTION_ACCEPTING_STATES:
                return
            assert self._session is not None

            d = event.data
            record = SpermSelectionRecord(
                track_id=int(d.get("track_id", -1)),
                combined_score=float(d.get("combined_score", 0.0)),
                motion_score=float(d.get("motion_score", 0.0)),
                morph_score=float(d.get("morph_score", 0.0)),
                cx_px=float(d.get("cx_px", 0.0)),
                cy_px=float(d.get("cy_px", 0.0)),
                predicted_x_px=float(d.get("predicted_x_px", 0.0)),
                predicted_y_px=float(d.get("predicted_y_px", 0.0)),
                x_mm=float(d.get("x_mm", 0.0)),
                y_mm=float(d.get("y_mm", 0.0)),
                selected_by=str(d.get("selected_by", "AI")),
            )
            self._session.selections.append(record)
            self._session.total_tracks_evaluated += 1

        if self._log:
            self._log.debug(
                "Sperm selection logged",
                extra={
                    "session_id":    self._session.session_id,
                    "track_id":      record.track_id,
                    "score":         round(record.combined_score, 3),
                    "total_logged":  len(self._session.selections),
                },
            )

    # ─────────────────────────────────────────────
    # LIVE STAT INCREMENTS  (called by AIThread)
    # ─────────────────────────────────────────────

    def increment_frames(self, count: int = 1) -> None:
        """Increment total_frames_processed counter.

        Called by AIThread after each frame is processed.
        No-op if no session is active.
        """
        with self._lock:
            if self._session is not None and self._state == SessionState.ACTIVE:
                self._session.total_frames_processed += count

    def increment_detections(self, count: int = 1) -> None:
        """Increment total_sperms_detected counter.

        Called by AIThread after each detection batch.
        No-op if no session is active.
        """
        with self._lock:
            if self._session is not None and self._state == SessionState.ACTIVE:
                self._session.total_sperms_detected += count

    # ─────────────────────────────────────────────
    # READ-ONLY ACCESS  (GUI-safe, any thread)
    # ─────────────────────────────────────────────

    @property
    def state(self) -> SessionState:
        """Current session state.  Thread-safe read."""
        with self._lock:
            return self._state

    @property
    def is_active(self) -> bool:
        """True if a session is currently ACTIVE (not paused, not terminal)."""
        with self._lock:
            return self._state == SessionState.ACTIVE

    @property
    def session_id(self) -> Optional[str]:
        """UUID4 session_id of the current session, or None if IDLE."""
        with self._lock:
            return self._session.session_id if self._session else None

    def current_info(self) -> dict:
        """Shallow summary of the current session for GUI display.

        Returns an empty dict if no session is active.
        Never returns a live reference to SessionData internals.
        """
        with self._lock:
            if self._session is None:
                return {}
            s = self._session
            return {
                "session_id":             s.session_id,
                "state":                  self._state.name,
                "patient_id":             s.patient_id,
                "operator_id":            s.operator_id,
                "started_at_utc":         s.started_at_utc,
                "duration_s":             round(s.duration_seconds() or 0.0, 1),
                "total_frames_processed": s.total_frames_processed,
                "total_sperms_detected":  s.total_sperms_detected,
                "total_tracks_evaluated": s.total_tracks_evaluated,
                "selection_count":        s.selection_count(),
                "best_score": round(
                    s.best_selection().combined_score, 3
                ) if s.best_selection() else None,
            }

    # ─────────────────────────────────────────────
    # INTERNAL HELPERS
    # ─────────────────────────────────────────────

    def _transition(self, new_state: SessionState) -> None:
        """Enforce the state machine and update self._state.

        Always called while self._lock is held.

        Raises:
            SessionError: Transition is not in ALLOWED_SESSION_TRANSITIONS.
        """
        allowed = ALLOWED_SESSION_TRANSITIONS.get(self._state, frozenset())
        if new_state not in allowed:
            raise SessionError(
                f"Illegal session transition: "
                f"{self._state.name} → {new_state.name}"
            )
        if self._log:
            self._log.debug(
                "Session state transition",
                extra={"from": self._state.name, "to": new_state.name},
            )
        self._state = new_state

    def _require_state(self, required: SessionState, *, operation: str) -> None:
        """Raise SessionError if current state is not `required`.

        Always called while self._lock is held.
        """
        if self._state != required:
            raise SessionError(
                f"{operation}() requires {required.name} state, "
                f"current state is {self._state.name}"
            )

    def _reset_to_idle(self) -> None:
        """Clear the active session and return to IDLE.

        Called after any terminal transition (COMPLETED, CANCELLED, FAILED).
        Not a state-machine transition — IDLE is not a legal "next state"
        from terminal states in ALLOWED_SESSION_TRANSITIONS.  This is an
        out-of-band reset that makes the SessionManager ready for the next
        procedure without constructing a new SessionManager instance.
        """
        with self._lock:
            self._session = None
            self._state = SessionState.IDLE
            self._paused_at_monotonic = None
            self._total_paused_seconds = 0.0

    def _publish(self, event_type: Any, data: dict) -> None:
        """Publish an event if a bus is available.  Never raises."""
        if self._bus is None or not _EVENTS_AVAILABLE:
            return
        try:
            self._bus.publish(event_type, data=data, source="session")
        except Exception:  # noqa: BLE001
            if self._log:
                self._log.error(
                    "SessionManager failed to publish event",
                    extra={"event_type": str(event_type)},
                    exc_info=True,
                )

    def __repr__(self) -> str:
        with self._lock:
            sid = self._session.session_id[:8] if self._session else "none"
        return f"SessionManager(state={self._state.name}, session_id={sid}…)"