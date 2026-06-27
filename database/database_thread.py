"""
ivf_system/database/database_thread.py
========================================
DatabaseThread — drains the db_queue and persists records to SQLite.

FIX (Phase 12 review):
  1. Subscribe to SESSION_TERMINAL_EVENTS (COMPLETED/CANCELLED/FAILED)
     instead of the now-removed hard-coded string set.
  2. _handle_session: use dataclasses.fields() to filter unknown keys
     before constructing SessionData — prevents TypeError on extra asdict()
     keys (e.g. future additions to SessionData).
  3. Re-raise DatabaseError from _handle_selection/_handle_log/_handle_session
     only when running in the drain loop, not when called from event callbacks
     (callbacks must never raise — they run on the publisher's thread).

FIX (pre-Phase 16 audit):
  4. _handle_session: after save_session() succeeds, persist each
     SpermSelectionRecord from session_data.selections into the
     selected_sperms table via save_selection(). Previously the
     selected_sperms table was never populated — _handle_selection()
     existed but nothing enqueued {"type": "selection"} items.
     Selections are written within the same _handle_session() call so
     they share the same transactional ordering as their parent session.
     A DatabaseError on any individual selection is caught and logged
     (best-effort) to avoid losing the entire session row if one record
     is malformed.
"""

from __future__ import annotations

import queue
from dataclasses import fields as dc_fields
from typing import Any, Optional

from ivf_system.database.database import Database, DatabaseError
from ivf_system.events.event_types import (
    EventType,
    HIGH_PRIORITY_EVENTS,
    SESSION_TERMINAL_EVENTS,
)
from ivf_system.queues.typed_queue import TypedQueue
from ivf_system.session.session_state import SessionData, SpermSelectionRecord
from ivf_system.threads.base_thread import BaseThread

# Valid field names for SessionData — computed once at import time to avoid
# repeated introspection in the hot path.
_SESSION_DATA_FIELDS: frozenset[str] = frozenset(
    f.name for f in dc_fields(SessionData)
)


class DatabaseThread(BaseThread):
    """Drains db_queue and writes to SQLite.

    Args:
        db:        Initialised Database instance (init() called in on_setup).
        db_queue:  Shared db_queue (TypedQueue[dict]) from QueueRegistry.
        event_bus: Application EventBus. Subscriptions registered in on_setup.
        logger:    Optional logging.Logger.
    """

    def __init__(
        self,
        db:        Database,
        db_queue:  TypedQueue,
        event_bus: Any,
        logger:    Optional[Any] = None,
    ) -> None:
        super().__init__(
            name="DatabaseThread",
            logger=logger,
            max_consecutive_errors=10,
        )
        self._db       = db
        self._db_queue = db_queue
        self._bus      = event_bus

    # ── BaseThread hooks ──────────────────────────────────────────────────

    def on_setup(self) -> None:
        self._db.init()

        if self._bus is not None:
            for et in SESSION_TERMINAL_EVENTS:
                self._bus.subscribe(et, self._on_session_ended)
            for et in HIGH_PRIORITY_EVENTS:
                self._bus.subscribe(et, self._on_high_priority_event)

        if self._log:
            self._log.info("DatabaseThread setup complete")

    def on_iteration(self) -> None:
        """Drain one item from db_queue and persist it."""
        try:
            item = self._db_queue.get(timeout=1.0)
        except queue.Empty:
            return

        record_type = item.get("type") if isinstance(item, dict) else None

        try:
            if record_type == "selection":
                self._handle_selection(item)
            elif record_type == "session":
                self._handle_session(item)
            elif record_type == "log":
                self._handle_log(item)
            else:
                if self._log:
                    self._log.warning(
                        "DatabaseThread: unknown queue item type — dropped",
                        extra={"type": record_type},
                    )
        except DatabaseError:
            raise  # Let BaseThread count this as a consecutive error

    def on_teardown(self) -> None:
        """Best-effort drain of remaining items, then close the engine."""
        remaining = self._db_queue.drain()
        if remaining and self._log:
            self._log.info(
                "DatabaseThread draining at shutdown",
                extra={"count": len(remaining)},
            )

        for item in remaining:
            if not isinstance(item, dict):
                continue
            record_type = item.get("type")
            try:
                if record_type == "selection":
                    self._handle_selection(item)
                elif record_type == "session":
                    self._handle_session(item)
                elif record_type == "log":
                    self._handle_log(item)
            except DatabaseError as exc:
                if self._log:
                    self._log.error(
                        "DatabaseThread: write failed during teardown",
                        extra={"error": str(exc)},
                    )

        self._db.close()
        if self._log:
            self._log.info("DatabaseThread teardown complete")

    # ── EventBus callbacks (called on publisher's thread) ─────────────────

    def _on_session_ended(self, event: Any) -> None:
        """Enqueue a session record when a terminal session event fires.

        Called on SessionManager's caller's thread — must not block or raise.
        """
        data = event.data
        session_data_dict = data.get("session_data")

        if session_data_dict is None:
            # Compact payload: only metadata available
            self._db_queue.put_nowait_or_drop({
                "type":         "log",
                "level":        "INFO",
                "message":      f"Session terminal: {event.event_type.name}",
                "subsystem":    "session",
                "session_uuid": data.get("session_id"),
                "extra":        {"duration_s": data.get("duration_s")},
            })
            return

        self._db_queue.put_nowait_or_drop({
            "type":         "session",
            "session_data": session_data_dict,
        })

    def _on_high_priority_event(self, event: Any) -> None:
        """Enqueue a log entry for every HIGH_PRIORITY_EVENT.

        Called on the publisher's thread — must not block or raise.
        """
        self._db_queue.put_nowait_or_drop({
            "type":         "log",
            "level":        "WARNING",
            "message":      f"Event: {event.event_type.name}",
            "subsystem":    event.source or "system",
            "session_uuid": None,
            "extra":        dict(event.data),
        })

    # ── Item handlers (called on DatabaseThread) ──────────────────────────

    def _handle_selection(self, item: dict) -> None:
        session_uuid = item.get("session_uuid", "")
        record = item.get("record")
        if record is None:
            return
        if not isinstance(record, SpermSelectionRecord):
            try:
                record = SpermSelectionRecord(**record)
            except (TypeError, KeyError) as exc:
                if self._log:
                    self._log.error(
                        "DatabaseThread: cannot deserialise SpermSelectionRecord",
                        extra={"error": str(exc)},
                    )
                return
        self._db.save_selection(session_uuid, record)

    def _handle_log(self, item: dict) -> None:
        self._db.save_log(
            level        = item.get("level", "INFO"),
            message      = item.get("message", ""),
            session_uuid = item.get("session_uuid"),
            subsystem    = item.get("subsystem"),
            extra        = item.get("extra"),
        )

    def _handle_session(self, item: dict) -> None:
        """Reconstruct SessionData from the asdict() payload and persist it.

        Filters unknown keys before construction so future SessionData fields
        added during development don't break older persisted payloads in the
        same process run.
        """
        raw = dict(item.get("session_data", {}))

        # Extract and reconstruct nested selections separately
        selections_raw = raw.pop("selections", [])

        # Filter to known SessionData fields only
        filtered = {k: v for k, v in raw.items() if k in _SESSION_DATA_FIELDS}

        try:
            session_data = SessionData(**filtered)
            for s in selections_raw:
                if isinstance(s, dict):
                    session_data.selections.append(SpermSelectionRecord(**s))
                elif isinstance(s, SpermSelectionRecord):
                    session_data.selections.append(s)
        except (TypeError, KeyError) as exc:
            if self._log:
                self._log.error(
                    "DatabaseThread: cannot reconstruct SessionData",
                    extra={"error": str(exc)},
                )
            return

        self._db.save_session(session_data)

        # Persist each individual selection into the selected_sperms table.
        # save_session() only writes the sessions row; the selected_sperms
        # table must be populated separately via save_selection().
        # Best-effort: a bad record logs and continues — the session row is
        # already committed and must not be rolled back for a single bad record.
        session_uuid = session_data.session_id
        for record in session_data.selections:
            try:
                self._db.save_selection(session_uuid, record)
            except DatabaseError as exc:
                if self._log:
                    self._log.error(
                        "DatabaseThread: failed to persist selection record",
                        extra={
                            "session_uuid": session_uuid,
                            "track_id":     getattr(record, "track_id", None),
                            "error":        str(exc),
                        },
                    )