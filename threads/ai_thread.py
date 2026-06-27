"""
ivf_system/threads/ai_thread.py
=================================
AI inference thread.

RESPONSIBILITY:
  Consume frames from frame_queue, run the full AI pipeline via
  RunAIPipelineTask.execute_timed(), and place the AIResult onto
  result_queue for GUIThread to render.

OWNS:
  RunAIPipelineTask  — the single unit of AI work
  frame_queue        — source of raw frames (produced by CameraThread)
  result_queue       — sink for AI results (consumed by GUIThread)

NEVER OWNS:
  Camera             — CameraThread's responsibility
  Database           — DatabaseThread's responsibility
  Stage / Laser      — StageThread's responsibility
  GUI state          — GUIThread's responsibility

THREAD SAFETY:
  on_iteration() blocks on frame_queue.get(timeout=...) so
  request_stop() is observed promptly even when the camera is idle.
  All other state is owned exclusively by this thread.

USAGE:
    ai_thread = AIThread(
        task=pipeline_task,
        frame_queue=registry.frame_queue,
        result_queue=registry.result_queue,
        logger=get_logger("ai"),
        event_bus=bus,
    )
    ai_thread.start()
    ...
    ai_thread.request_stop()
    ai_thread.join(timeout=2.0)
"""

from __future__ import annotations

import queue
from typing import TYPE_CHECKING, Optional

from ivf_system.threads.base_thread import BaseThread

if TYPE_CHECKING:
    from logging import Logger

    from ivf_system.events.event_bus import EventBus
    from ivf_system.queues.typed_queue import TypedQueue
    from ivf_system.tasks.pipeline_task import RunAIPipelineTask

# How long on_iteration() waits for a frame before looping back to check
# the stop event.  Must be short enough for responsive shutdown.
_FRAME_GET_TIMEOUT_S: float = 0.05   # 50 ms → ≤ 50 ms shutdown latency


class AIThread(BaseThread):
    """Inference thread: frame_queue → RunAIPipelineTask → result_queue.

    Args:
        task:         Fully constructed (but not yet setup) RunAIPipelineTask.
                      AIThread calls task.run_setup() / run_teardown() as part
                      of its own on_setup() / on_teardown() lifecycle.
        frame_queue:  Shared TypedQueue fed by CameraThread.
        result_queue: Shared TypedQueue consumed by GUIThread.
        logger:       Optional structured logger.
        event_bus:    Optional EventBus — passed to BaseThread for crash
                      publishing; AIThread itself does not subscribe here.
    """

    def __init__(
        self,
        task: "RunAIPipelineTask",
        frame_queue: "TypedQueue",
        result_queue: "TypedQueue",
        logger: Optional["Logger"] = None,
        event_bus: Optional["EventBus"] = None,
    ) -> None:
        super().__init__(
            name="AIThread",
            logger=logger,
            event_bus=event_bus,
        )
        self._task         = task
        self._frame_queue  = frame_queue
        self._result_queue = result_queue

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def on_setup(self) -> None:
        """Initialise the AI task before the inference loop starts.

        The task validates that its injected components (detector, segworker)
        are loaded and raises RuntimeError if they are not.  That exception
        propagates to BaseThread.run(), which transitions to CRASHED and
        publishes WATCHDOG_ALERT — the loop never starts.
        """
        self._task.run_setup()
        if self._log:
            self._log.info("AIThread ready — inference loop starting")

    def on_iteration(self) -> None:
        """Consume one frame and produce one AIResult.

        Blocks for up to _FRAME_GET_TIMEOUT_S waiting for a frame.
        A queue.Empty timeout is silently swallowed so the stop event
        is checked on the next loop iteration — this is intentional and
        not an error condition.
        """
        try:
            item = self._frame_queue.get(timeout=_FRAME_GET_TIMEOUT_S)
        except queue.Empty:
            # No frame available yet — loop back and check stop event.
            return

        frame     = item["frame"]
        frame_idx = item["frame_id"]

        result = self._task.execute_timed(frame, frame_idx)

        # Push result toward GUIThread.  DROP_OLDEST on result_queue means
        # a slow GUI never causes the AI to block or accumulate stale results.
        self._result_queue.put_nowait_or_drop(result)

        if self._log:
            self._log.debug(
                "Frame processed",
                extra={
                    "frame_id":    frame_idx,
                    "raw_count":   result.get("raw_count",   0),
                    "clean_count": result.get("clean_count", 0),
                    "best_id":     result.get("best_track_id"),
                },
            )

    def on_teardown(self) -> None:
        """Tear down the AI task after the inference loop exits."""
        self._task.run_teardown()
        if self._log:
            self._log.info(
                "AIThread stopped",
                extra=self._task.stats(),
            )