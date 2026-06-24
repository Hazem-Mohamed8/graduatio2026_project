"""
ivf_system/tasks/base_task.py
================================
Abstract base for every unit of work executed by a managed thread.

RESPONSIBILITY:
  1. Provide the minimal lifecycle every Task implements: setup() once,
     execute() repeatedly (once per call from the owning thread's
     on_iteration()), teardown() once.

  2. Task is NOT a thread. It owns no loop, no stop event, no queues.
     The owning BaseThread subclass (e.g. a future AIThread) calls
     task.run_setup() from its own on_setup(), task.execute(...) from
     its own on_iteration(), and task.run_teardown() from its own
     on_teardown(). This keeps "what work happens" (Task) separate from
     "how/when it runs" (Thread).

  3. Guard against:
        - setup() being invoked more than once
        - teardown() being invoked more than once
        - teardown() being called before setup()
        - execute() being called before setup()
        - execute() being called after teardown()

RULES:
  - Concrete subclasses implement setup() and teardown().
  - execute() is intentionally NOT abstract because signatures vary.
  - No queues.
  - No EventBus ownership.
  - No threading primitives.
  - No factories.
  - No registries.
  - Exceptions propagate to the owning thread layer.
"""

from __future__ import annotations

import abc
import logging
from typing import Optional


# ─────────────────────────────────────────────
# EXCEPTION
# ─────────────────────────────────────────────


class TaskStateError(RuntimeError):
    """Raised when a Task lifecycle method is called out of order."""


# ─────────────────────────────────────────────
# BASE TASK
# ─────────────────────────────────────────────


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

    # ─────────────────────────────────────────
    # Lifecycle hooks subclasses MUST implement
    # ─────────────────────────────────────────

    @abc.abstractmethod
    def setup(self) -> None:
        """One-time setup before execute() is ever called."""

    @abc.abstractmethod
    def teardown(self) -> None:
        """One-time cleanup after execute() is no longer called."""

    # ─────────────────────────────────────────
    # Public lifecycle wrappers
    # ─────────────────────────────────────────

    def run_setup(self) -> None:
        """Call setup() exactly once."""
        if self._is_setup:
            raise TaskStateError(
                f"{self._name}: run_setup() called more than once"
            )

        self.setup()
        self._is_setup = True

        if self._log:
            self._log.info(
                "Task setup complete",
                extra={"task": self._name},
            )

    def run_teardown(self) -> None:
        """Call teardown() exactly once."""
        if not self._is_setup:
            raise TaskStateError(
                f"{self._name}: run_teardown() called before run_setup()"
            )

        if self._is_torn_down:
            raise TaskStateError(
                f"{self._name}: run_teardown() called more than once"
            )

        self.teardown()
        self._is_torn_down = True

        if self._log:
            self._log.info(
                "Task teardown complete",
                extra={"task": self._name},
            )

    # ─────────────────────────────────────────
    # Execution state validation
    # ─────────────────────────────────────────

    def _require_setup(self) -> None:
        """Ensure the task is in a valid execution state."""
        if not self._is_setup:
            raise TaskStateError(
                f"{self._name}: execute() called before run_setup()"
            )

        if self._is_torn_down:
            raise TaskStateError(
                f"{self._name}: execute() called after run_teardown()"
            )

    # ─────────────────────────────────────────
    # Properties
    # ─────────────────────────────────────────

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_setup(self) -> bool:
        return self._is_setup

    @property
    def is_torn_down(self) -> bool:
        return self._is_torn_down

    # ─────────────────────────────────────────
    # Debug helpers
    # ─────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self._name!r}, "
            f"setup={self._is_setup}, "
            f"torn_down={self._is_torn_down})"
        )
