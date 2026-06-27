"""
ivf_system/threads/camera_thread.py
=====================================
Camera acquisition thread.

Responsibilities:
- Own one AbstractCamera.
- Connect / disconnect the camera.
- Continuously acquire frames.
- Push frames into frame_queue.

This thread knows NOTHING about:
- AI
- GUI
- Database
- Stage
- Session

It only acquires frames.
"""
from __future__ import annotations

import queue
from typing import TYPE_CHECKING, Optional

from ivf_system.threads.base_thread import BaseThread

if TYPE_CHECKING:
    from logging import Logger

    from ivf_system.hal.base import AbstractCamera          # ← correct location
    from ivf_system.events.event_bus import EventBus
    from ivf_system.queues.typed_queue import TypedQueue


class CameraThread(BaseThread):
    """
    Owns exactly one camera.

    Responsibilities
    ----------------
    - Connect camera.
    - Acquire frames.
    - Push frames into frame_queue.
    - Disconnect camera.

    This thread NEVER knows anything about:
        • AI
        • GUI
        • Robotics
        • Database

    It is only a producer for frame_queue.
    """

    def __init__(
        self,
        camera: "AbstractCamera",
        frame_queue: "TypedQueue",
        logger: Optional["Logger"] = None,
        event_bus: Optional["EventBus"] = None,
    ) -> None:
        super().__init__(
            name="CameraThread",
            logger=logger,
            event_bus=event_bus,
        )
        self._camera = camera
        self._frame_queue = frame_queue
        self._frame_index = 0

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def on_setup(self) -> None:
        """Connect camera before entering acquisition loop."""
        self._camera.connect()
        if self._log:
            self._log.info(
                "Camera connected",
                extra={"backend": self._camera.backend_name},
            )

    def on_iteration(self) -> None:
        """Read one frame and publish it to frame_queue.

        CameraThread must never block indefinitely.
        Old frames are discarded automatically by TypedQueue when
        DropPolicy.DROP_OLDEST is active.
        """
        frame = self._camera.read_frame()
        item = {
            "frame_id": self._frame_index,
            "frame":    frame,
        }
        self._frame_queue.put_nowait_or_drop(item)
        self._frame_index += 1

    def on_teardown(self) -> None:
        """Disconnect camera after the loop exits."""
        self._camera.disconnect()
        if self._log:
            self._log.info("Camera disconnected")