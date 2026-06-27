"""
ivf_system/tasks/base_task.py
================================
Abstract base for every unit of work executed by a managed thread.
...
"""

from __future__ import annotations

import abc
import logging
import time
from typing import Any, Dict, Optional


class TaskStateError(RuntimeError):
    """Raised when a Task lifecycle method is called out of order."""


class BaseTask(abc.ABC):
    """Lifecycle contract for one unit of work owned by a managed thread."""

    def __init__(
        self,
        name: str,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._name = name
        self._log = logger
        self._is_setup = False
        self._is_torn_down = False
        self._call_count: int = 0
        self._error_count: int = 0
        self._total_latency_ms: float = 0.0

    # ── Abstract hooks ────────────────────────────────────────────────────

    @abc.abstractmethod
    def setup(self) -> None:
        """One-time setup before execute() is ever called."""

    @abc.abstractmethod
    def teardown(self) -> None:
        """One-time cleanup after execute() is no longer called."""

    @abc.abstractmethod
    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """One unit of work per call.

        Concrete subclasses define their own typed signature.
        execute_timed() delegates here — the abstract declaration enforces
        that every subclass provides an implementation.
        """

    # ── Lifecycle wrappers ────────────────────────────────────────────────

    def run_setup(self) -> None:
        """Call setup() exactly once."""
        if self._is_setup:
            raise TaskStateError(f"{self._name}: run_setup() called more than once")
        self.setup()
        self._is_setup = True
        if self._log:
            self._log.info("Task setup complete", extra={"task": self._name})

    def run_teardown(self) -> None:
        """Call teardown() exactly once."""
        if not self._is_setup:
            raise TaskStateError(f"{self._name}: run_teardown() called before run_setup()")
        if self._is_torn_down:
            raise TaskStateError(f"{self._name}: run_teardown() called more than once")
        self.teardown()
        self._is_torn_down = True
        if self._log:
            self._log.info("Task teardown complete", extra={"task": self._name})

    # ── Timed execution wrapper ───────────────────────────────────────────

    def execute_timed(self, *args: Any, **kwargs: Any) -> Any:
        """Call execute() and record timing statistics.

        Always use this in thread hot-loops — never call execute() directly.
        Exceptions are re-raised so BaseThread's error counter fires.
        """
        self._require_setup()
        t0 = time.monotonic()
        try:
            result = self.execute(*args, **kwargs)
            self._call_count += 1
            return result
        except Exception:
            self._call_count += 1
            self._error_count += 1
            raise
        finally:
            self._total_latency_ms += (time.monotonic() - t0) * 1000.0

    def stats(self) -> Dict[str, Any]:
        """Point-in-time performance snapshot. Safe to call from any thread."""
        calls = self._call_count
        return {
            "task":           self._name,
            "call_count":     calls,
            "error_count":    self._error_count,
            "total_ms":       round(self._total_latency_ms, 3),
            "avg_latency_ms": round(self._total_latency_ms / calls if calls else 0.0, 3),
        }

    # ── Internal ──────────────────────────────────────────────────────────

    def _require_setup(self) -> None:
        if not self._is_setup:
            raise TaskStateError(f"{self._name}: execute() called before run_setup()")
        if self._is_torn_down:
            raise TaskStateError(f"{self._name}: execute() called after run_teardown()")

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_setup(self) -> bool:
        return self._is_setup

    @property
    def is_torn_down(self) -> bool:
        return self._is_torn_down

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self._name!r}, "
            f"setup={self._is_setup}, "
            f"torn_down={self._is_torn_down})"
        )


# Backward-compatibility alias — never remove.
AbstractTask = BaseTask