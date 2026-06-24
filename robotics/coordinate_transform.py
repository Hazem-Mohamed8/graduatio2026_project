"""
ivf_system/robotics/coordinate_transform.py
=============================================
Pure-math coordinate conversion between image-pixel space and
stage-millimetre space.

RESPONSIBILITY:
  Convert pixel coordinates from the AI layer into millimetre
  coordinates for the robotics layer, and vice versa for GUI overlays.

  This class is the SINGLE source of truth for all pixel↔mm mapping.
  Neither StageController nor LaserController may perform this arithmetic
  directly.  Neither may the AI layer.

ARCHITECTURE:
  Layer position: Robotics Layer (above HAL, below Application Layer)

  Input:   pixel (float, float)     from YOLOv8Detector / SpermPredictor
  Output:  millimetres (float, float) for StageController.move_to()

  The class is stateless and thread-safe — pure math, no I/O, no locks.
  A single shared instance is constructed by ApplicationManager and
  injected wherever coordinate conversion is needed.

CALIBRATION:
  All calibration values come from StageConfig injected at construction.
  NEVER pass raw mm_per_pixel values from outside this class.
  Recalibration = construct a new CoordinateTransform with updated config.

  StageConfig fields consumed:
    mm_per_pixel_x    float  mm per pixel, horizontal axis
    mm_per_pixel_y    float  mm per pixel, vertical axis
    max_travel_x_mm   float  stage X travel limit (mm)
    max_travel_y_mm   float  stage Y travel limit (mm)

COORDINATE SYSTEM CONTRACT:
  Pixel origin (0, 0):   top-left corner of the camera frame
  Stage origin (0.0, 0.0): home position (end-stop switches)
  Positive px X → positive mm X (right)
  Positive px Y → positive mm Y (away from operator / toward Y end-stop)

  This is a SIMPLE SCALING transform.  Rotation, perspective, and
  lens distortion correction are out of scope — those belong to a
  future calibration module if needed.

USAGE:
    transform = CoordinateTransform(config=settings.stage)

    # AI layer → stage layer
    x_mm, y_mm = transform.pixel_to_mm(cx, cy)

    # Stage → GUI overlay (inverse path)
    px, py = transform.mm_to_pixel(x_mm, y_mm)

    # Safety clamp before move (StageController calls this internally)
    x_mm_safe, y_mm_safe = transform.clamp_to_bounds(x_mm, y_mm)

    # All-in-one: convert and clamp
    x_mm, y_mm, was_clamped = transform.pixel_to_mm_clamped(cx, cy)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

if TYPE_CHECKING:
    from ivf_system.config.schema import StageConfig


class CoordinateTransform:
    """Pixel ↔ stage-millimetre coordinate converter.

    Stateless, thread-safe.  No I/O.  No locks.
    One shared instance per application.

    Args:
        config:  StageConfig from AppSettings.  Must have mm_per_pixel_x
                 and mm_per_pixel_y > 0 (enforced by Pydantic on load).
        logger:  Optional logger for debug-level tracing.

    Raises:
        ValueError: mm_per_pixel values are not positive (defensive check;
                    Pydantic should catch this first).
    """

    def __init__(
        self,
        config: "StageConfig",
        logger: Optional[Any] = None,
    ) -> None:
        if config.mm_per_pixel_x <= 0:
            raise ValueError(
                f"mm_per_pixel_x must be positive, got {config.mm_per_pixel_x}"
            )
        if config.mm_per_pixel_y <= 0:
            raise ValueError(
                f"mm_per_pixel_y must be positive, got {config.mm_per_pixel_y}"
            )

        self._mm_per_px_x   = config.mm_per_pixel_x
        self._mm_per_px_y   = config.mm_per_pixel_y
        self._max_x_mm      = config.max_travel_x_mm
        self._max_y_mm      = config.max_travel_y_mm
        self._log           = logger

    # ── Primary conversion ────────────────────────────────────────────────

    def pixel_to_mm(self, px: float, py: float) -> Tuple[float, float]:
        """Convert image pixel coordinates to stage millimetres.

        Does NOT clamp to travel limits.  Use pixel_to_mm_clamped() if
        you need a move-safe result in a single call.

        Args:
            px: X coordinate in pixels (from detection centroid or predictor).
            py: Y coordinate in pixels.

        Returns:
            (x_mm, y_mm) — stage coordinates in millimetres.
        """
        x_mm = px * self._mm_per_px_x
        y_mm = py * self._mm_per_px_y
        return x_mm, y_mm

    def mm_to_pixel(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Convert stage millimetres back to image pixel coordinates.

        Used by the GUI overlay to draw stage position annotations on the
        live camera feed.

        Args:
            x_mm: Stage X in millimetres.
            y_mm: Stage Y in millimetres.

        Returns:
            (px, py) — pixel coordinates (may be outside the frame bounds
            if the stage position is outside the camera's field of view).
        """
        px = x_mm / self._mm_per_px_x
        py = y_mm / self._mm_per_px_y
        return px, py

    # ── Bounds management ─────────────────────────────────────────────────

    def clamp_to_bounds(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Clamp millimetre coordinates to the stage travel envelope.

        Coordinates below 0 are clamped to 0 (home).
        Coordinates above the max travel are clamped to the limit.

        Args:
            x_mm: Stage X coordinate to clamp.
            y_mm: Stage Y coordinate to clamp.

        Returns:
            (x_mm_clamped, y_mm_clamped) guaranteed within
            [0.0, max_travel_x_mm] × [0.0, max_travel_y_mm].
        """
        x_clamped = max(0.0, min(float(x_mm), self._max_x_mm))
        y_clamped = max(0.0, min(float(y_mm), self._max_y_mm))
        return x_clamped, y_clamped

    def is_within_bounds(self, x_mm: float, y_mm: float) -> bool:
        """Return True if (x_mm, y_mm) is inside the stage travel envelope.

        Args:
            x_mm: Stage X coordinate in millimetres.
            y_mm: Stage Y coordinate in millimetres.

        Returns:
            True if the position is reachable without hitting end-stops.
        """
        return (
            0.0 <= x_mm <= self._max_x_mm
            and 0.0 <= y_mm <= self._max_y_mm
        )

    def pixel_to_mm_clamped(
        self, px: float, py: float
    ) -> Tuple[float, float, bool]:
        """Convert pixel → mm and clamp in one call.

        Convenience method for the typical robotics path: convert the AI
        prediction centroid to stage coordinates and ensure the result is
        safe to pass to StageController.move_to() without bounds errors.

        Args:
            px: X coordinate in pixels.
            py: Y coordinate in pixels.

        Returns:
            (x_mm, y_mm, was_clamped) where was_clamped is True if the
            raw conversion would have exceeded the travel envelope.
        """
        x_mm_raw, y_mm_raw = self.pixel_to_mm(px, py)
        x_clamped, y_clamped = self.clamp_to_bounds(x_mm_raw, y_mm_raw)
        was_clamped = (x_clamped != x_mm_raw) or (y_clamped != y_mm_raw)

        if was_clamped and self._log:
            self._log.warning(
                "Coordinate clamped to stage bounds",
                extra={
                    "raw_mm":     (round(x_mm_raw, 4), round(y_mm_raw, 4)),
                    "clamped_mm": (round(x_clamped, 4), round(y_clamped, 4)),
                    "limit_mm":   (self._max_x_mm, self._max_y_mm),
                },
            )
        return x_clamped, y_clamped, was_clamped

    # ── Inspection ────────────────────────────────────────────────────────

    @property
    def mm_per_pixel_x(self) -> float:
        """Active horizontal calibration constant (mm/px)."""
        return self._mm_per_px_x

    @property
    def mm_per_pixel_y(self) -> float:
        """Active vertical calibration constant (mm/px)."""
        return self._mm_per_px_y

    @property
    def stage_bounds_mm(self) -> Tuple[float, float]:
        """Stage travel envelope as (max_x_mm, max_y_mm)."""
        return self._max_x_mm, self._max_y_mm

    def __repr__(self) -> str:
        return (
            f"CoordinateTransform("
            f"x={self._mm_per_px_x} mm/px, "
            f"y={self._mm_per_px_y} mm/px, "
            f"bounds=({self._max_x_mm}, {self._max_y_mm}) mm)"
        )