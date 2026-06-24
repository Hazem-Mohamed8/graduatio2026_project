"""
ivf_system/logging
==================
Structured, thread-safe logging for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from formatters.py or factory.py.

    from ivf_system.logging import configure_root_logger, get_logger

Boot sequence (application_manager.py only):
    configure_root_logger(debug_mode=settings.debug_mode)

Every subsystem:
    log = get_logger("camera")
    log.info("Frame captured", extra={"fps": 30, "latency_ms": 8.2})
    log.warning("Frame dropped", extra={"queue_size": 2})
    log.error("Camera disconnected", exc_info=True)

Structured fields via ``extra``:
    Any keyword in the ``extra`` dict appears as a key=value pair in the
    human-readable terminal output, and as a top-level JSON field in the
    JSON log file.  Use snake_case keys for consistency.

Valid subsystem names:
    camera, ai, detection, segmentation, tracking, scoring,
    prediction, stage, laser, database, gui, session, config,
    watchdog, app
"""

from ivf_system.logging.factory import (
    SUBSYSTEMS,
    LoggingConfigurationError,
    configure_root_logger,
    get_logger,
    get_logger_unchecked,
    reset_for_testing,
)

__all__ = [
    "configure_root_logger",
    "get_logger",
    "get_logger_unchecked",
    "reset_for_testing",
    "SUBSYSTEMS",
    "LoggingConfigurationError",
]