"""
ivf_system/logging/factory.py
==============================
Single construction point for all loggers in the IVF system.

RESPONSIBILITY:
  1. Read AppSettings once at boot to determine log level and output paths.
  2. Build a root "ivf" logger with two handlers:
       - StreamHandler  → HumanReadableFormatter  (terminal, always on)
       - FileHandler    → JsonFormatter            (JSON log file, always on)
  3. Provide get_logger(subsystem) to vend child loggers by subsystem name.
  4. Provide configure_root_logger(settings) — called ONCE at application boot.

RULES:
  - configure_root_logger() must be called exactly once before any get_logger() call.
  - No module may call logging.basicConfig() — all config flows through this factory.
  - Child loggers propagate to the root "ivf" logger (standard Python behavior).
  - Thread-safe: Python's logging module uses internal locks.
  - Raises LoggingConfigurationError on setup failure (not generic Exception).

USAGE:
    # At boot (application_manager.py):
    from ivf_system.logging.factory import configure_root_logger, get_logger
    configure_root_logger(settings)

    # In any subsystem:
    from ivf_system.logging.factory import get_logger
    log = get_logger("camera")
    log.info("Frame captured", extra={"fps": 30, "frame_id": 1234})
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from ivf_system.logging.formatters import HumanReadableFormatter, JsonFormatter


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

_ROOT_LOGGER_NAME = "ivf"
_DEFAULT_LOG_DIR  = Path("logs")
_DEFAULT_LOG_FILE = _DEFAULT_LOG_DIR / "ivf_system.jsonl"

# Valid subsystem names — enforced to catch typos early
SUBSYSTEMS = frozenset({
    "camera",
    "ai",
    "detection",
    "segmentation",
    "tracking",
    "scoring",
    "prediction",
    "stage",
    "laser",
    "database",
    "gui",
    "session",
    "config",
    "watchdog",
    "app",
})


# ─────────────────────────────────────────────
# CUSTOM EXCEPTION
# ─────────────────────────────────────────────

class LoggingConfigurationError(RuntimeError):
    """Raised when the logging system cannot be configured.

    Kept separate from ConfigurationError to allow independent catching
    by the application layer startup sequence.
    """


# ─────────────────────────────────────────────
# INTERNAL STATE  (module-level, set once)
# ─────────────────────────────────────────────

_configured: bool = False
_root_logger: Optional[logging.Logger] = None


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def configure_root_logger(
    *,
    debug_mode: bool = False,
    log_file: Optional[Path] = None,
    use_colors: bool = True,
) -> logging.Logger:
    """Configure the IVF system root logger.

    Must be called exactly once at application boot, before any subsystem
    requests a logger.

    Args:
        debug_mode:  If True, sets level to DEBUG; otherwise INFO.
        log_file:    Path for the JSON log file.  Defaults to logs/ivf_system.jsonl.
                     Parent directory is created automatically.
        use_colors:  Enable ANSI colors on the terminal handler.
                     Set False when stdout is piped (CI, journald).

    Returns:
        The configured root logger.

    Raises:
        LoggingConfigurationError:  If called more than once, or if the
                                    log file cannot be created.
    """
    global _configured, _root_logger

    if _configured:
        raise LoggingConfigurationError(
            "configure_root_logger() called more than once. "
            "Call it exactly once at application startup."
        )

    # ── Determine log level ───────────────────────────────────────────────
    level = logging.DEBUG if debug_mode else logging.INFO

    # ── Create root IVF logger ────────────────────────────────────────────
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)
    root.propagate = False   # Do NOT propagate to Python root logger (avoid duplicate output)

    # ── Handler 1: Terminal (human-readable, colored) ────────────────────
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(HumanReadableFormatter(use_colors=use_colors))
    root.addHandler(stream_handler)

    # ── Handler 2: JSON file ─────────────────────────────────────────────
    resolved_log_file = log_file or _DEFAULT_LOG_FILE
    try:
        resolved_log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(resolved_log_file, encoding="utf-8")
    except OSError as exc:
        raise LoggingConfigurationError(
            f"Cannot create log file at {resolved_log_file}: {exc}"
        ) from exc

    file_handler.setLevel(level)
    file_handler.setFormatter(
        JsonFormatter(
            fmt="%(timestamp)s %(level)s %(subsystem)s %(thread_name)s %(uptime_s)s %(message)s"
        )
    )
    root.addHandler(file_handler)

    # ── Mark as configured ────────────────────────────────────────────────
    _configured = True
    _root_logger = root

    root.info(
        "Logging system initialised",
        extra={
            "debug_mode": debug_mode,
            "log_file": str(resolved_log_file),
            "level": logging.getLevelName(level),
        },
    )

    return root


def get_logger(subsystem: str) -> logging.Logger:
    """Return a named child logger for a subsystem.

    The returned logger inherits level and handlers from the root IVF logger
    via Python's propagation mechanism.

    Args:
        subsystem:  One of the strings in SUBSYSTEMS.  Validated to catch
                    typos before they produce silent gaps in log output.

    Returns:
        A ``logging.Logger`` named ``ivf.<subsystem>``.

    Raises:
        LoggingConfigurationError:  If configure_root_logger() has not been
                                    called yet, or if subsystem name is invalid.
    """
    if not _configured:
        raise LoggingConfigurationError(
            f"get_logger('{subsystem}') called before configure_root_logger(). "
            "Call configure_root_logger() once at application startup."
        )

    if subsystem not in SUBSYSTEMS:
        raise LoggingConfigurationError(
            f"Unknown subsystem '{subsystem}'. "
            f"Valid subsystems: {sorted(SUBSYSTEMS)}"
        )

    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{subsystem}")


def get_logger_unchecked(name: str) -> logging.Logger:
    """Return a child logger without subsystem validation.

    Use ONLY in tests or temporary debug code where the subsystem name
    doesn't matter.  Production code must use get_logger().
    """
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")


def reset_for_testing() -> None:
    """Reset the logging factory state for unit tests.

    WARNING: Never call this in production code.
    """
    global _configured, _root_logger

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    for handler in root.handlers[:]:
        handler.close()
        root.removeHandler(handler)

    _configured = False
    _root_logger = None