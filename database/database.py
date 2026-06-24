"""
ivf_system/database/database.py
================================
SQLite persistence wrapper for the IVF Sperm Selection System.

RESPONSIBILITY:
  1. Open a SQLAlchemy engine with WAL mode enabled.
  2. Create all tables on first boot (idempotent).
  3. Expose typed INSERT methods for every record type the system persists:
       - save_session(session_data)      — one row per completed session
       - save_selection(record)          — one row per sperm selection event
       - save_log(level, subsystem, msg) — one row per persisted system log
  4. Expose read methods used by the GUI report view:
       - get_session(session_uuid)       — one session row
       - get_selections(session_uuid)    — all selection rows for a session
       - get_recent_sessions(limit)      — for the patient/history view

RULES:
  - WAL mode: enabled via PRAGMA on every new connection (event listener).
  - Thread safety: SQLAlchemy's QueuePool handles concurrent access.
    DatabaseThread is the only writer. GUI reads can happen from the
    main thread — SQLAlchemy's engine is safe for this with WAL enabled.
  - All writes use parameterised queries via SQLAlchemy Core.
    No string interpolation. No raw SQL strings outside this module.
  - Raises DatabaseError (not generic exceptions) on unrecoverable failure.
  - Database is NOT a singleton. One instance, injected everywhere needed.

PHASE 12 FIXES (verified against schema.py and session_state.py):

  FIX 1 — INSERT OR REPLACE → safe upsert
    INSERT OR REPLACE on a table with an autoincrement primary key deletes
    the old row before inserting a new one. This resets the `date` column
    (server_default=func.now()) to the time of the retry call, corrupting
    the original session start timestamp. It also changes `sessions.id`,
    which can break soft-FK references even when session_uuid is stable.

    Replaced with SQLite INSERT … ON CONFLICT(session_uuid) DO UPDATE SET …
    using SQLAlchemy's dialect-agnostic insert().on_conflict_do_update().
    This leaves the original `id` and `date` intact and only updates the
    mutable columns (final_state, ended_at, duration_seconds, counters).

  FIX 2 — patient_id was silently dropped
    save_session() previously hardcoded "patient_id: None". SessionData
    carries patient_id as a free-form string (name, MRN, or anonymised ID).
    The sessions table column is String (not an FK integer), so we now pass
    session_data.patient_id or None directly.

USAGE:
    db = Database(config=settings.database, logger=get_logger("database"))
    db.init()   # called once by DatabaseThread.on_setup()

    db.save_session(session_data)
    db.save_selection(session_uuid, sperm_record)
    db.save_log("ERROR", "stage", "UART timeout")
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import create_engine, event
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine

from ivf_system.config.schema import DatabaseConfig
from ivf_system.database.schema import (
    get_metadata,
    selected_sperms,
    sessions,
    system_logs,
)
from ivf_system.session.session_state import SessionData, SpermSelectionRecord


# ─────────────────────────────────────────────
# EXCEPTION
# ─────────────────────────────────────────────

class DatabaseError(RuntimeError):
    """Raised when a database operation fails unrecoverably.

    The DatabaseThread catches this and transitions to ERROR state.
    The watchdog escalates to CRASHED if consecutive errors exceed the
    thread's configured threshold.
    """


# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────

class Database:
    """SQLite persistence layer for the IVF Sperm Selection System.

    One instance, constructed by ApplicationManager, injected into
    DatabaseThread. GUI read methods are safe to call from the main
    thread when WAL mode is active (concurrent readers never block).

    Args:
        config:  DatabaseConfig from AppSettings.
        logger:  Optional logging.Logger (get_logger("database")).
    """

    def __init__(
        self,
        config: DatabaseConfig,
        logger: Optional[Any] = None,
    ) -> None:
        self._cfg = config
        self._log = logger
        self._engine: Optional[Engine] = None
        self._ready = False

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def init(self) -> None:
        """Open the engine, configure WAL mode, and create all tables.

        Called once by DatabaseThread.on_setup().

        Raises:
            DatabaseError: Engine cannot be created or tables cannot be
                           created (disk full, permission denied, etc.).
        """
        db_path: Path = self._cfg.path
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatabaseError(
                f"Cannot create database directory {db_path.parent}: {exc}"
            ) from exc

        url = f"sqlite:///{db_path}"

        try:
            self._engine = create_engine(
                url,
                echo=self._cfg.echo_sql,
                connect_args={
                    "check_same_thread": False,
                    "timeout": self._cfg.busy_timeout_ms / 1000.0,
                },
            )
        except Exception as exc:
            raise DatabaseError(f"Failed to create SQLAlchemy engine: {exc}") from exc

        # Attach WAL PRAGMA to every new connection
        if self._cfg.wal_mode:
            @event.listens_for(self._engine, "connect")
            def _set_wal(dbapi_conn: Any, _connection_record: Any) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.close()

        # Create all tables (idempotent — CREATE TABLE IF NOT EXISTS)
        try:
            meta = get_metadata()
            meta.create_all(self._engine)
        except Exception as exc:
            raise DatabaseError(f"Failed to create database tables: {exc}") from exc

        self._ready = True

        if self._log:
            self._log.info(
                "Database initialised",
                extra={
                    "path": str(db_path),
                    "wal": self._cfg.wal_mode,
                },
            )

    def close(self) -> None:
        """Dispose the engine. Safe to call even if init() was not called."""
        if self._engine:
            self._engine.dispose()
            self._engine = None
            self._ready = False

    # ── Write: session ────────────────────────────────────────────────────

    def save_session(self, session_data: SessionData) -> None:
        """Persist a completed/cancelled/failed session row.

        Called by DatabaseThread when it receives a SESSION_* terminal
        event payload (which embeds a full SessionData dict).

        Idempotent via INSERT … ON CONFLICT(session_uuid) DO UPDATE SET.
        On retry the original row's `id` and `date` are preserved —
        only the mutable outcome columns are overwritten.

        FIX (Phase 12): replaced INSERT OR REPLACE with the safe upsert
        above. INSERT OR REPLACE deletes the old row, resets the
        autoincrement id and the server-default `date`, and corrupts
        the session start timestamp on any retry.

        FIX (Phase 12): patient_id is now passed from session_data
        instead of being hardcoded to None.

        Raises:
            DatabaseError: Write failed.
        """
        self._require_ready()

        duration = session_data.duration_seconds()

        # Columns supplied on first insert (all of them)
        insert_values: Dict[str, Any] = {
            "session_uuid":     session_data.session_id,
            # FIX 2: pass the free-form patient identifier, not None
            "patient_id":       session_data.patient_id or None,
            "doctor_name":      session_data.operator_id or None,
            "clinic_id":        session_data.clinic_id or None,
            "ended_at":         _parse_dt(session_data.ended_at_utc),
            "duration_seconds": int(duration) if duration is not None else None,
            "total_detected":   session_data.total_sperms_detected,
            "total_tracks":     session_data.total_tracks_evaluated,
            "total_frames":     session_data.total_frames_processed,
            "final_state":      session_data.final_state,
            "failure_reason":   session_data.failure_reason,
            "notes":            session_data.operator_notes or None,
        }

        # Columns updated when the session_uuid already exists (retry path).
        # Intentionally excludes: session_uuid (conflict target), patient_id,
        # doctor_name, clinic_id, and `date` (server-default set at row creation).
        update_values: Dict[str, Any] = {
            "ended_at":         insert_values["ended_at"],
            "duration_seconds": insert_values["duration_seconds"],
            "total_detected":   insert_values["total_detected"],
            "total_tracks":     insert_values["total_tracks"],
            "total_frames":     insert_values["total_frames"],
            "final_state":      insert_values["final_state"],
            "failure_reason":   insert_values["failure_reason"],
            "notes":            insert_values["notes"],
        }

        # FIX 1: safe upsert — preserves original id, date, and patient metadata
        stmt = (
            sqlite_insert(sessions)
            .values(insert_values)
            .on_conflict_do_update(
                index_elements=["session_uuid"],
                set_=update_values,
            )
        )

        try:
            with self._engine.begin() as conn:
                conn.execute(stmt)
        except Exception as exc:
            raise DatabaseError(f"save_session failed: {exc}") from exc

        if self._log:
            self._log.info(
                "Session saved",
                extra={
                    "session_uuid": session_data.session_id,
                    "state":        session_data.final_state,
                },
            )

    # ── Write: selection ─────────────────────────────────────────────────

    def save_selection(
        self,
        session_uuid: str,
        record: SpermSelectionRecord,
    ) -> None:
        """Persist one sperm selection event row.

        Called by DatabaseThread once per BEST_SPERM_SELECTED event.
        Each selection is a distinct event — no upsert needed; plain INSERT.

        Raises:
            DatabaseError: Write failed.
        """
        self._require_ready()

        row: Dict[str, Any] = {
            "session_uuid":   session_uuid,
            "sperm_id":       record.track_id,
            "combined_score": record.combined_score,
            "motion_score":   record.motion_score,
            "morph_score":    record.morph_score,
            "cx_px":          record.cx_px,
            "cy_px":          record.cy_px,
            "predicted_x_px": record.predicted_x_px,
            "predicted_y_px": record.predicted_y_px,
            "x_mm":           record.x_mm,
            "y_mm":           record.y_mm,
            "selected_by":    record.selected_by,
        }

        try:
            with self._engine.begin() as conn:
                conn.execute(selected_sperms.insert(), row)
        except Exception as exc:
            raise DatabaseError(f"save_selection failed: {exc}") from exc

    # ── Write: log ────────────────────────────────────────────────────────

    def save_log(
        self,
        level: str,
        message: str,
        *,
        session_uuid: Optional[str] = None,
        subsystem: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist a system log entry (WARNING or above) to SQLite.

        Called by DatabaseThread for HIGH_PRIORITY_EVENTS that should
        be queryable from the report view (WATCHDOG_ALERT, STAGE_FAILED,
        LASER_ERROR, etc.).

        Raises:
            DatabaseError: Write failed.
        """
        self._require_ready()

        extra_json: Optional[str] = None
        if extra:
            try:
                extra_json = json.dumps(extra, default=str)
            except (TypeError, ValueError):
                extra_json = str(extra)

        row: Dict[str, Any] = {
            "session_uuid": session_uuid,
            "level":        level.upper(),
            "subsystem":    subsystem,
            "message":      message,
            "extra_json":   extra_json,
        }

        try:
            with self._engine.begin() as conn:
                conn.execute(system_logs.insert(), row)
        except Exception as exc:
            raise DatabaseError(f"save_log failed: {exc}") from exc

    # ── Read: session ─────────────────────────────────────────────────────

    def get_session(self, session_uuid: str) -> Optional[Dict[str, Any]]:
        """Return one session row as a dict, or None if not found."""
        self._require_ready()
        with self._engine.connect() as conn:
            row = conn.execute(
                sessions.select().where(
                    sessions.c.session_uuid == session_uuid
                )
            ).mappings().first()
        return dict(row) if row else None

    def get_recent_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return the most recent `limit` session rows, newest first.

        Ordered by `date` (server_default=func.now() — set at row creation,
        never overwritten by the upsert path).
        """
        self._require_ready()
        with self._engine.connect() as conn:
            rows = conn.execute(
                sessions.select()
                .order_by(sessions.c.date.desc())
                .limit(limit)
            ).mappings().all()
        return [dict(r) for r in rows]

    # ── Read: selections ──────────────────────────────────────────────────

    def get_selections(self, session_uuid: str) -> List[Dict[str, Any]]:
        """Return all sperm selection rows for a session, ordered by timestamp."""
        self._require_ready()
        with self._engine.connect() as conn:
            rows = conn.execute(
                selected_sperms.select()
                .where(selected_sperms.c.session_uuid == session_uuid)
                .order_by(selected_sperms.c.timestamp.asc())
            ).mappings().all()
        return [dict(r) for r in rows]

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._ready

    # ── Internal ─────────────────────────────────────────────────────────

    def _require_ready(self) -> None:
        if not self._ready or self._engine is None:
            raise DatabaseError(
                "Database.init() must be called before any read/write operation."
            )

    def __repr__(self) -> str:
        return (
            f"Database("
            f"path={self._cfg.path}, "
            f"ready={self._ready})"
        )


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _parse_dt(iso_str: Optional[str]) -> Optional[datetime]:
    """Parse a UTC ISO-8601 string to a datetime, or return None."""
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(iso_str)
    except (ValueError, TypeError):
        return None