"""
ivf_system/camera/null_camera.py
==================================
No-op camera implementation for dry-run mode and unit testing.

RESPONSIBILITY:
  Implement AbstractCamera without touching any hardware, driver, or video
  file. Produces synthetic frames so the rest of the pipeline (AI thread,
  GUI, queues) can run end-to-end with zero physical camera attached.

RULES:
  - Never raises CameraNotFoundError / CameraFrameError. By design this
    backend always "succeeds" — that's the whole point of dry_run mode:
    it must never block startup or testing on missing hardware.
  - Zero dependencies beyond numpy. Safe to import in CI with no GPU,
    no camera driver, no display attached.
  - Does NOT simulate real camera timing (no sleep per frame). Callers
    that need realistic FPS pacing for queue-backpressure testing should
    throttle externally (e.g. in CameraThread's loop), not here.
  - Frame content is a deterministic, slowly-moving bar rather than a
    static black frame, so downstream motion/diff logic has *something*
    non-trivial to react to during integration tests.

USAGE:
    camera = NullCamera(settings.camera, get_logger("camera"))
    with camera:
        frame = camera.read_frame()   # synthetic uint8 BGR frame
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from ivf_system.hal.base import AbstractCamera


class NullCamera(AbstractCamera):
    """Synthetic, hardware-free camera for dry_run=True and unit tests.

    Selected by the ApplicationManager whenever settings.dry_run is True,
    or directly by tests that need a fully wired pipeline without a
    physical camera attached.
    """

    def __init__(self, config: Any, logger: Any) -> None:
        super().__init__(config, logger)
        self._frame_count = 0

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def connect(self) -> None:
        self._connected = True
        self._frame_count = 0
        if self._log:
            self._log.info(
                "NullCamera connected (dry_run / test mode — no hardware)",
                extra={"resolution": self.resolution, "fps": self.fps},
            )

    def disconnect(self) -> None:
        self._connected = False
        if self._log:
            self._log.info("NullCamera disconnected")

    # ── Frame acquisition ────────────────────────────────────────────────

    def read_frame(self) -> np.ndarray:
        width, height = self.resolution
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Sliding bar gives motion-detection / frame-diff code something
        # real to observe without a physical camera.
        bar_x = (self._frame_count * 4) % max(width, 1)
        bar_end = min(bar_x + 20, width)
        frame[:, bar_x:bar_end] = (60, 180, 90)  # BGR

        self._frame_count += 1
        return frame

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def fps(self) -> float:
        return float(getattr(self._config, "fps", 30))

    @property
    def resolution(self) -> Tuple[int, int]:
        width = int(getattr(self._config, "width", 1280))
        height = int(getattr(self._config, "height", 720))
        return (width, height)

    @property
    def backend_name(self) -> str:
        return "null"