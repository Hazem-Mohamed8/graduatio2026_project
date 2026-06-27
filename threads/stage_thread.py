"""
ivf_system/threads/stage_thread.py
=====================================
Dedicated thread that owns the XY stage and optional laser.

RESPONSIBILITY:
  1. Connect StageController (and LaserController if provided) during on_setup().
  2. Drain STAGE_MOVE_REQUESTED events from the EventBus-fed move queue,
     executing each via StageController.move_to() in strict serial order.
  3. Respond to STAGE_EMERGENCY_STOP and WATCHDOG_ALERT by calling
     stage.emergency_stop() immediately — these callbacks execute on the
     publisher's thread without waiting for on_iteration().
  4. Respond to LASER_FIRE_REQUESTED (optional) by calling laser.fire()
     from within the serialized move-queue drain loop, so laser commands
     never overlap with an in-flight move.
  5. Disconnect hardware in on_teardown().

WHY A DEDICATED THREAD:
  StageController.move_to() blocks for up to several seconds (full-diagonal
  travel time × 2 safety margin).  This must not block the AI pipeline
  (frame_queue starvation) or the GUI (frozen UI).  An independent thread
  with an independent event-fed command queue is the only correct model.

MOVE SERIALIZATION:
  StageThread is the sole caller of stage.move_to() and laser.fire().
  The _move_queue (threading.Queue, FIFO) ensures commands are processed
  in the order they arrive, one at a time.  No concurrent moves are
  possible because only this thread drains _move_queue.

EMERGENCY STOP DESIGN:
  stage.emergency_stop() is lock-free and never raises (per its contract
  in StageController).  It is therefore safe to call from ANY thread,
  including the EventBus publisher's thread, while move_to() is blocking
  under _protocol_lock on StageThread.  Calling it from the EventBus
  callback gives the shortest possible latency — the STOP byte reaches
  the wire before on_iteration() even notices the stop signal.

LASER OWNERSHIP:
  LaserController is optional (None in sessions without laser use).
  If provided, LASER_FIRE_REQUESTED is subscribed; fire() executes from
  within on_iteration() so it never overlaps with a concurrent move.
  The ApplicationManager injects ONE shared AbstractUART into both
  StageController and LaserController — StageThread does not construct
  either UART.

EVENTS SUBSCRIBED:
  STAGE_MOVE_REQUESTED  — payload: x_mm (float), y_mm (float)
  STAGE_EMERGENCY_STOP  — no payload required; triggers emergency_stop()
  WATCHDOG_ALERT        — any thread crash; triggers emergency_stop()
                          defensively (safe because emergency_stop() is
                          idempotent and never raises)
  LASER_FIRE_REQUESTED  — optional; triggers laser.fire() (if laser set)

EVENTS PUBLISHED (by StageController, not StageThread):
  STAGE_MOVE_STARTED / STAGE_MOVE_COMPLETED / STAGE_MOVE_FAILED
  STAGE_HOMED / STAGE_EMERGENCY_STOP
  LASER_FIRED / LASER_ERROR / LASER_READY

USAGE:
    stage_thread = StageThread(
        stage=stage_controller,
        event_bus=bus,
        laser=laser_controller,       # optional
        logger=get_logger("stage"),
    )
    # Register before start_all():
    manager.register(stage_thread, start_priority=30, max_heartbeat_age_s=10.0)
    manager.start_all()
    ...
    manager.stop_all()
"""

from __future__ import annotations

import queue
import threading
from typing import TYPE_CHECKING, Any, Optional

from ivf_system.threads.base_thread import BaseThread

if TYPE_CHECKING:
    from logging import Logger

    from ivf_system.events.event_bus import EventBus
    from ivf_system.hal.base import AbstractLaser, AbstractStage

# How long on_iteration() waits on _move_queue before looping back to
# check the stop event.  Short enough for responsive shutdown; long
# enough not to busy-spin.
_QUEUE_TIMEOUT_S: float = 0.05   # 50 ms

# Internal sentinel item types placed on _move_queue
_TYPE_MOVE  = "move"
_TYPE_LASER = "laser_fire"


class StageThread(BaseThread):
    """Owns and serializes all stage and laser hardware commands.

    Args:
        stage:      A fully constructed StageController (not yet connected).
                    StageThread calls stage.connect() in on_setup().
        event_bus:  Application EventBus.  Subscriptions are registered in
                    on_setup() after hardware is connected.
        laser:      Optional LaserController.  If provided, LASER_FIRE_REQUESTED
                    is subscribed and fire() is called from on_iteration().
        logger:     Optional structured logger.
    """

    def __init__(
        self,
        stage: "AbstractStage",
        event_bus: "EventBus",
        laser: Optional["AbstractLaser"] = None,
        logger: Optional["Logger"] = None,
    ) -> None:
        super().__init__(
            name="StageThread",
            logger=logger,
            event_bus=event_bus,
            # A single failed move should not kill the thread — the stage
            # recovers to idle.  5 consecutive errors (default) is fine.
        )
        self._stage     = stage
        self._laser     = laser
        self._bus       = event_bus

        # Internal FIFO for move and laser-fire commands.
        # Unbounded — in practice bounded by the rate at which BEST_SPERM_SELECTED
        # fires (one per AI scoring cycle, not per frame).
        self._move_queue: queue.Queue[dict] = queue.Queue()

        # Flag set by _on_emergency_stop() so on_iteration() can drain
        # _move_queue without executing stale moves after a stop.
        self._emergency_stopped = threading.Event()

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def on_setup(self) -> None:
        """Connect hardware and register EventBus subscriptions.

        Hardware is connected FIRST.  EventBus subscriptions are registered
        AFTER — this ensures that if a move request arrives the instant we
        subscribe, the hardware is already ready to execute it.

        Raises:
            StageNotConnectedError: UART port cannot be opened.
            StageHomingError:       Homing failed (if home_on_startup=True).
            LaserNotConnectedError: Laser UART cannot be opened (if laser set).
        """
        self._stage.connect()

        if self._log:
            self._log.info(
                "StageThread: stage connected",
                extra={"position_mm": self._stage.position},
            )

        if self._laser is not None:
            self._laser.connect()
            if self._log:
                self._log.info("StageThread: laser connected")

        # Register subscriptions after hardware is live
        if self._bus is not None:
            from ivf_system.events.event_types import EventType
            self._bus.subscribe(EventType.STAGE_MOVE_REQUESTED,  self._on_move_requested)
            self._bus.subscribe(EventType.STAGE_EMERGENCY_STOP,  self._on_emergency_stop)
            self._bus.subscribe(EventType.WATCHDOG_ALERT,        self._on_watchdog_alert)
            if self._laser is not None:
                self._bus.subscribe(EventType.LASER_FIRE_REQUESTED, self._on_laser_fire_requested)

        if self._log:
            self._log.info("StageThread setup complete")

    def on_iteration(self) -> None:
        """Drain one command from _move_queue and execute it.

        Blocks for _QUEUE_TIMEOUT_S waiting for work.  An empty timeout
        is silently swallowed so the stop event is checked promptly on
        the next iteration.

        After an emergency stop, pending move and laser-fire commands are
        silently discarded to avoid executing stale commands against a
        stage that may be in an unknown position.
        """
        try:
            item = self._move_queue.get(timeout=_QUEUE_TIMEOUT_S)
        except queue.Empty:
            return

        if self._emergency_stopped.is_set():
            # Discard all pending commands after an emergency stop.
            if self._log:
                self._log.warning(
                    "StageThread: command discarded after emergency stop",
                    extra={"type": item.get("type")},
                )
            return

        cmd_type = item.get("type")

        if cmd_type == _TYPE_MOVE:
            self._execute_move(item)
        elif cmd_type == _TYPE_LASER:
            self._execute_laser_fire()
        else:
            if self._log:
                self._log.warning(
                    "StageThread: unknown command type discarded",
                    extra={"type": cmd_type},
                )

    def on_teardown(self) -> None:
        """Disconnect hardware after the move loop exits."""
        # Drain and discard any pending commands — we are shutting down.
        drained = 0
        while not self._move_queue.empty():
            try:
                self._move_queue.get_nowait()
                drained += 1
            except queue.Empty:
                break

        if drained and self._log:
            self._log.warning(
                "StageThread: discarded pending commands at shutdown",
                extra={"count": drained},
            )

        if self._laser is not None:
            try:
                self._laser.disconnect()
            except Exception:
                pass   # best-effort; teardown must never raise

        try:
            self._stage.disconnect()
        except Exception:
            pass   # best-effort

        if self._log:
            self._log.info("StageThread teardown complete")

    # ── EventBus callbacks (called on the PUBLISHER's thread) ─────────────

    def _on_move_requested(self, event: Any) -> None:
        """Enqueue a move command.

        Called on the AI thread (BEST_SPERM_SELECTED publisher).
        Must not block or raise.
        """
        data = event.data
        x_mm = data.get("x_mm")
        y_mm = data.get("y_mm")

        if x_mm is None or y_mm is None:
            if self._log:
                self._log.warning(
                    "StageThread: STAGE_MOVE_REQUESTED missing x_mm/y_mm — ignored",
                    extra={"data": data},
                )
            return

        self._move_queue.put_nowait({
            "type": _TYPE_MOVE,
            "x_mm": float(x_mm),
            "y_mm": float(y_mm),
        })

    def _on_laser_fire_requested(self, event: Any) -> None:
        """Enqueue a laser fire command.

        Called on the publisher's thread.  Must not block or raise.
        """
        if self._laser is None:
            return
        self._move_queue.put_nowait({"type": _TYPE_LASER})

    def _on_emergency_stop(self, event: Any) -> None:
        """Execute emergency stop IMMEDIATELY on the publisher's thread.

        This callback runs on whatever thread published STAGE_EMERGENCY_STOP.
        stage.emergency_stop() is lock-free and never raises — it is safe
        to call from any thread while move_to() is blocking on StageThread.
        """
        self._emergency_stopped.set()
        try:
            self._stage.emergency_stop()
        except Exception:
            pass   # emergency_stop() contract: never raises; guard anyway

        if self._log:
            try:
                self._log.error(
                    "StageThread: STAGE_EMERGENCY_STOP received",
                    extra={"source": event.source},
                )
            except Exception:
                pass

    def _on_watchdog_alert(self, event: Any) -> None:
        """Defensively stop the stage on any thread crash.

        A crashed AI thread or database thread cannot directly harm the stage,
        but an unknown system state warrants halting motion as a precaution.
        emergency_stop() is idempotent and never raises.
        """
        self._emergency_stopped.set()
        try:
            self._stage.emergency_stop()
        except Exception:
            pass

        if self._log:
            try:
                self._log.error(
                    "StageThread: emergency stop triggered by WATCHDOG_ALERT",
                    extra={
                        "crashed_thread": event.data.get("thread"),
                        "reason":         event.data.get("reason"),
                    },
                )
            except Exception:
                pass

    # ── Internal command executors (called on StageThread) ────────────────

    def _execute_move(self, item: dict) -> None:
        """Call stage.move_to() and log the outcome.

        Exceptions from move_to() (StageACKTimeoutError, StageOutOfBoundsError,
        StageNotConnectedError) propagate to on_iteration(), where BaseThread
        counts them toward max_consecutive_errors.  This is intentional:
        a single bad move is transient; repeated failures crash the thread,
        publish WATCHDOG_ALERT, and halt the session.
        """
        x_mm: float = item["x_mm"]
        y_mm: float = item["y_mm"]

        if self._log:
            self._log.info(
                "StageThread: executing move",
                extra={"x_mm": x_mm, "y_mm": y_mm},
            )

        # Raises on failure — propagates to BaseThread error counter.
        self._stage.move_to(x_mm, y_mm)

    def _execute_laser_fire(self) -> None:
        """Call laser.fire() from the move-serialization loop.

        Executed on StageThread only — never concurrently with a move.
        Exceptions propagate to on_iteration() and are counted by BaseThread.
        """
        if self._laser is None:
            return

        if self._log:
            self._log.info("StageThread: executing laser fire")

        # Raises LaserNotReadyError / LaserACKTimeoutError on failure.
        self._laser.fire()