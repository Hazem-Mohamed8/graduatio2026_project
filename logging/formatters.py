"""
ivf_system/logging/formatters.py
=================================
Custom log formatters for the IVF Sperm Selection System.

RESPONSIBILITY:
  Provide two log formatters:
    1. HumanReadableFormatter  — colored, developer-friendly terminal output
    2. JsonFormatter           — structured JSON for Jetson/journald/log aggregation

RULES:
  - Zero I/O.  Formatters only transform LogRecord → str.
  - No config imports.  Formatters are pure transformation logic.
  - Thread-safe: LogRecord objects are immutable during formatting.
  - HumanReadableFormatter uses ANSI escape codes only.  No third-party colorama.

USAGE (internal — called by factory.py only):
    handler.setFormatter(HumanReadableFormatter())
    handler.setFormatter(JsonFormatter(subsystem="camera"))
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from pythonjsonlogger import jsonlogger


# ─────────────────────────────────────────────
# ANSI COLOR CODES  (terminal only)
# ─────────────────────────────────────────────

class _AnsiColor:
    """ANSI escape sequences for terminal coloring."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"

    # Level colors
    DEBUG   = "\033[36m"   # Cyan
    INFO    = "\033[32m"   # Green
    WARNING = "\033[33m"   # Yellow
    ERROR   = "\033[31m"   # Red
    CRITICAL= "\033[35m"   # Magenta

    # Field colors
    TIMESTAMP = "\033[90m"  # Dark gray
    SUBSYSTEM = "\033[34m"  # Blue
    THREAD    = "\033[90m"  # Dark gray


_LEVEL_COLORS: dict[int, str] = {
    logging.DEBUG:    _AnsiColor.DEBUG,
    logging.INFO:     _AnsiColor.INFO,
    logging.WARNING:  _AnsiColor.WARNING,
    logging.ERROR:    _AnsiColor.ERROR,
    logging.CRITICAL: _AnsiColor.CRITICAL,
}

_LEVEL_LABELS: dict[int, str] = {
    logging.DEBUG:    "DBG",
    logging.INFO:     "INF",
    logging.WARNING:  "WRN",
    logging.ERROR:    "ERR",
    logging.CRITICAL: "CRT",
}


# ─────────────────────────────────────────────
# HUMAN-READABLE FORMATTER
# ─────────────────────────────────────────────

class HumanReadableFormatter(logging.Formatter):
    """Colored, developer-friendly formatter for terminal output.

    Output format (example):
        2024-01-15 10:23:45.123 [INF] [camera     ] [Thread-1  ] Capture started  fps=30
        2024-01-15 10:23:45.456 [ERR] [ai         ] [AI-Thread ] Detection failed  error=timeout

    Design:
        - Fixed-width subsystem column (12 chars) for visual alignment.
        - Fixed-width thread column (12 chars).
        - Extra fields (key=value pairs) appended after the message.
        - ANSI colors applied only if use_colors=True (set False for file handlers).
    """

    _SUBSYSTEM_WIDTH = 12
    _THREAD_WIDTH    = 12

    def __init__(self, use_colors: bool = True) -> None:
        super().__init__()
        self._use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        # ── Timestamp ────────────────────────────────────────────────────
        ts = self.formatTime(record, datefmt="%Y-%m-%d %H:%M:%S")
        ms = f"{record.msecs:03.0f}"
        timestamp = f"{ts}.{ms}"

        # ── Level label ──────────────────────────────────────────────────
        level_label = _LEVEL_LABELS.get(record.levelno, "???")
        level_color = _LEVEL_COLORS.get(record.levelno, "")

        # ── Subsystem (logger name) ───────────────────────────────────────
        subsystem = record.name.split(".")[-1]         # last component only
        subsystem_padded = subsystem[:self._SUBSYSTEM_WIDTH].ljust(self._SUBSYSTEM_WIDTH)

        # ── Thread name ──────────────────────────────────────────────────
        thread = (record.threadName or "main")[:self._THREAD_WIDTH].ljust(self._THREAD_WIDTH)

        # ── Message ──────────────────────────────────────────────────────
        message = record.getMessage()

        # ── Extra fields (structured key=value) ──────────────────────────
        # Any extra fields passed via logger.info("msg", extra={"fps": 30}) appear here
        standard_attrs = {
            "args", "created", "exc_info", "exc_text", "filename", "funcName",
            "levelname", "levelno", "lineno", "message", "module", "msecs",
            "msg", "name", "pathname", "process", "processName", "relativeCreated",
            "stack_info", "thread", "threadName",
        }
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in standard_attrs and not k.startswith("_")
        }
        extras_str = "  " + "  ".join(f"{k}={v}" for k, v in extras.items()) if extras else ""

        # ── Exception ────────────────────────────────────────────────────
        exc_str = ""
        if record.exc_info:
            exc_str = "\n" + self.formatException(record.exc_info)

        # ── Assemble ─────────────────────────────────────────────────────
        if self._use_colors:
            line = (
                f"{_AnsiColor.TIMESTAMP}{timestamp}{_AnsiColor.RESET} "
                f"[{level_color}{_AnsiColor.BOLD}{level_label}{_AnsiColor.RESET}] "
                f"[{_AnsiColor.SUBSYSTEM}{subsystem_padded}{_AnsiColor.RESET}] "
                f"[{_AnsiColor.THREAD}{thread}{_AnsiColor.RESET}] "
                f"{message}"
                f"{extras_str}"
                f"{exc_str}"
            )
        else:
            line = (
                f"{timestamp} [{level_label}] [{subsystem_padded}] [{thread}] "
                f"{message}{extras_str}{exc_str}"
            )

        return line


# ─────────────────────────────────────────────
# JSON FORMATTER
# ─────────────────────────────────────────────

class JsonFormatter(jsonlogger.JsonFormatter):
    """Structured JSON formatter for Jetson/journald production output.

    Extends python-json-logger to add IVF-specific fields:
        - subsystem   : logger name (camera, ai, stage, etc.)
        - thread_name : OS thread name for concurrent-system debugging
        - uptime_s    : seconds since process start (helps correlate events)

    Output example (one line per log event):
        {
            "timestamp": "2024-01-15T10:23:45.123Z",
            "level": "INFO",
            "subsystem": "camera",
            "thread_name": "CameraThread",
            "uptime_s": 4.123,
            "message": "Capture started",
            "fps": 30
        }

    This format is directly ingestible by:
        - journald structured logging
        - Elasticsearch / OpenSearch
        - Simple grep/jq post-processing
    """

    _start_time: float = time.monotonic()   # Class-level: process start

    def add_fields(
        self,
        log_record: dict,
        record: logging.LogRecord,
        message_dict: dict,
    ) -> None:
        super().add_fields(log_record, record, message_dict)

        # Rename fields to IVF system convention
        log_record["timestamp"] = self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S")
        log_record["level"]     = record.levelname
        log_record["subsystem"] = record.name
        log_record["thread_name"] = record.threadName or "main"
        log_record["uptime_s"]  = round(time.monotonic() - self._start_time, 3)

        # Remove redundant default fields added by python-json-logger
        for redundant in ("levelname", "name", "threadName"):
            log_record.pop(redundant, None)