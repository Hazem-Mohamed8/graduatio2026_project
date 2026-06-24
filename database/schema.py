"""
src/ivf/database/schema.py
============================
SQLAlchemy Core table definitions for the IVF Sperm Selection System.

All tables match the schema in Final_Architecture.md exactly.
No ORM models — Core Table objects only.
Shared engine is constructed by Database.__init__() and passed here
via get_metadata().

TABLES:
    patients        — one row per patient
    sessions        — one row per IVF procedure session
    selected_sperms — one row per sperm selection event
    system_logs     — one row per structured log entry persisted by DBThread

This module is import-only. Zero I/O, zero side effects on import.
The Database class calls metadata.create_all(engine) once at startup.
"""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
)

# One shared MetaData instance — used by Database to create tables and
# by all INSERT helpers to resolve table objects without re-importing them.
metadata = MetaData()

# ─────────────────────────────────────────────
# PATIENTS
# ─────────────────────────────────────────────

patients = Table(
    "patients",
    metadata,
    Column("id",         Integer,  primary_key=True, autoincrement=True),
    Column("name",       String,   nullable=False),
    Column("age",        Integer,  nullable=True),
    Column("notes",      Text,     nullable=True),
    Column("created_at", DateTime, server_default=func.now(), nullable=False),
)

# ─────────────────────────────────────────────
# SESSIONS
# ─────────────────────────────────────────────

sessions = Table(
    "sessions",
    metadata,
    Column("id",                 Integer,  primary_key=True, autoincrement=True),
    # session_id is the UUID4 string from SessionData — stable across the run
    Column("session_uuid",       String,   nullable=False, unique=True),
    Column("patient_id",         Integer,  nullable=True),   # FK to patients.id (enforced app-side)
    Column("doctor_name",        String,   nullable=True),
    Column("clinic_id",          String,   nullable=True),
    Column("date",               DateTime, server_default=func.now(), nullable=False),
    Column("ended_at",           DateTime, nullable=True),
    Column("duration_seconds",   Integer,  nullable=True),
    Column("total_detected",     Integer,  default=0,   nullable=False),
    Column("total_tracks",       Integer,  default=0,   nullable=False),
    Column("total_frames",       Integer,  default=0,   nullable=False),
    Column("final_state",        String,   nullable=True),   # COMPLETED / CANCELLED / FAILED
    Column("failure_reason",     Text,     nullable=True),
    Column("video_path",         Text,     nullable=True),
    Column("notes",              Text,     nullable=True),
)

# ─────────────────────────────────────────────
# SELECTED SPERMS
# ─────────────────────────────────────────────

selected_sperms = Table(
    "selected_sperms",
    metadata,
    Column("id",             Integer, primary_key=True, autoincrement=True),
    Column("session_uuid",   String,  nullable=False),   # FK to sessions.session_uuid
    Column("sperm_id",       Integer, nullable=False),   # ByteTrack track_id
    Column("combined_score", Float,   nullable=False),
    Column("motion_score",   Float,   nullable=True),
    Column("morph_score",    Float,   nullable=True),
    Column("motility_type",  String,  nullable=True),    # PR / NP / IM
    Column("velocity_px",    Float,   nullable=True),    # VCL in px/frame
    Column("linearity",      Float,   nullable=True),    # LIN
    Column("cx_px",          Float,   nullable=True),
    Column("cy_px",          Float,   nullable=True),
    Column("predicted_x_px", Float,  nullable=True),
    Column("predicted_y_px", Float,  nullable=True),
    Column("x_mm",           Float,   nullable=True),
    Column("y_mm",           Float,   nullable=True),
    Column("selected_by",    String,  nullable=False, default="AI"),  # AI / OPERATOR
    Column("snapshot_path",  Text,    nullable=True),
    Column("timestamp",      DateTime, server_default=func.now(), nullable=False),
)

# ─────────────────────────────────────────────
# SYSTEM LOGS  (high-priority events persisted by DBThread)
# ─────────────────────────────────────────────

system_logs = Table(
    "system_logs",
    metadata,
    Column("id",           Integer,  primary_key=True, autoincrement=True),
    Column("session_uuid", String,   nullable=True),
    Column("level",        String,   nullable=False),   # INFO / WARNING / ERROR / CRITICAL
    Column("subsystem",    String,   nullable=True),
    Column("message",      Text,     nullable=False),
    Column("extra_json",   Text,     nullable=True),    # JSON-serialised extra fields
    Column("timestamp",    DateTime, server_default=func.now(), nullable=False),
)


def get_metadata() -> MetaData:
    """Return the shared MetaData instance.

    Used by Database to call create_all() and by tests to reflect tables.
    Never construct a second MetaData in this codebase.
    """
    return metadata