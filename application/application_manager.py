"""
ivf_system/application/application_manager.py
================================================
ApplicationManager — the single composition root of the IVF system.

RESPONSIBILITY:
  Construct every subsystem EXACTLY ONCE, inject shared singletons in the
  correct order, register every managed thread with ThreadManager, and
  expose start() / stop() / request_shutdown() for the entry point to call.

  ApplicationManager contains ZERO business logic. It is a wiring
  diagram expressed in Python.

PHASE 15 CHANGE — GUIThread added:
  GUIThread is NOT a BaseThread subclass (Tkinter owns the main thread).
  It is registered with ThreadManager via _GUIThreadAdapter which satisfies
  the same duck-type protocol (.name, .health, .request_stop(), .is_alive(),
  .start(), .join()) without inheriting BaseThread.

  .start() on the adapter is a no-op. GUIThread starts via:
      app.gui_thread.run_on_main_thread()
  called by main.py AFTER app.start() returns and AFTER signal handlers
  are registered. This call blocks in Tkinter's mainloop() until the
  operator closes the window.

  request_shutdown() is added to ApplicationManager. It is the sole entry
  point for ControlPanel._on_shutdown() — ControlPanel calls
  app_manager.request_shutdown() which delegates to gui_thread.request_stop(),
  scheduling root.destroy() safely via after(0, ...).

STOP ORDER (explicit stop_priority values):
  stop_priority  5 → GUIThread        stop first — GUI signals workers
  stop_priority 10 → CameraThread     stop producing frames
  stop_priority 20 → AIThread         stop consuming frames / producing results
  stop_priority 30 → StageThread      stop consuming stage commands
  stop_priority 40 → DatabaseThread   stop consuming DB writes last

  GUI stops first so the operator sees the window close before workers
  are torn down — and so ControlPanel's shutdown path has already fired
  SHUTDOWN_REQUESTED before workers receive request_stop().

SINGLETON OWNERSHIP (unchanged from previous phases):
  EventBus, QueueRegistry, ThreadManager, UART, Database, SessionManager

THREAD OWNERSHIP (unchanged from previous phases):
  CameraThread owns Camera
  AIThread owns RunAIPipelineTask
  StageThread owns StageController + LaserController
  DatabaseThread owns Database writes
  GUIThread owns MainWindow (constructed lazily on OS main thread)

START ORDER (ascending start_priority):
  5  GUIThread       (.start() is no-op; real start via run_on_main_thread())
  10 CameraThread
  20 AIThread
  30 StageThread
  40 DatabaseThread
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ivf_system.ai.detector import YOLOv8Detector
from ivf_system.ai.predictor import SpermPredictor
from ivf_system.ai.scorer import WHOScorer
from ivf_system.ai.segmentation import SegmentationWorker
from ivf_system.ai.tracker import TrajectoryTracker
from ivf_system.camera.camera_factory import build_camera
from ivf_system.communication.mock_uart import MockUART
from ivf_system.communication.serial_uart import SerialUART
from ivf_system.config.schema import AppSettings
from ivf_system.database.database import Database
from ivf_system.database.database_thread import DatabaseThread
from ivf_system.events.event_bus import EventBus
from ivf_system.gui.gui_thread import GUIThread, _GUIThreadAdapter
from ivf_system.hal.abstract_uart import AbstractUART
from ivf_system.queues.registry import QueueRegistry
from ivf_system.robotics.laser_controller import LaserController
from ivf_system.robotics.stage_controller import StageController
from ivf_system.session.session_manager import SessionManager
from ivf_system.tasks.pipeline_task import RunAIPipelineTask
from ivf_system.threads.ai_thread import AIThread
from ivf_system.threads.camera_thread import CameraThread
from ivf_system.threads.stage_thread import StageThread
from ivf_system.threads.thread_manager import ThreadManager

from ivf_system.logging import configure_root_logger, get_logger


_MORPH_SCALER_PATH   = Path("models/morph_scaler.save")
_MORPH_FEATURES_PATH = Path("models/selected_features.json")


class ApplicationManagerError(RuntimeError):
    """Raised when composition itself fails (construction or start/stop)."""


class ApplicationManager:
    """Composition root — constructs and wires every subsystem exactly once.

    Args:
        settings: Fully constructed, validated AppSettings.
    """

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

        configure_root_logger(debug_mode=settings.debug_mode)
        self._log = get_logger("app")
        self._started = False

        # ── Infrastructure singletons ────────────────────────────────────
        self._event_bus = EventBus(logger=get_logger("app"))
        self._queues    = QueueRegistry(settings.queues)
        self._thread_manager = ThreadManager(
            logger=get_logger("app"),
            event_bus=self._event_bus,
        )

        # ── Communication: exactly ONE UART, shared by stage + laser ─────
        self._uart: AbstractUART = self._build_uart()

        # ── HAL: Camera ───────────────────────────────────────────────────
        self._camera = build_camera(
            config=settings.camera,
            dry_run=settings.dry_run,
            logger=get_logger("camera"),
        )

        # ── Robotics: Stage + optional Laser ─────────────────────────────
        self._stage = StageController(
            config=settings.stage,
            uart=self._uart,
            event_bus=self._event_bus,
            logger=get_logger("stage"),
        )
        self._laser: Optional[LaserController] = None
        if settings.laser.enabled:
            self._laser = LaserController(
                config=settings.laser,
                uart=self._uart,
                event_bus=self._event_bus,
                logger=get_logger("laser"),
            )

        # ── Database ──────────────────────────────────────────────────────
        self._database = Database(
            config=settings.database,
            logger=get_logger("database"),
        )

        # ── Session ────────────────────────────────────────────────────────
        self._session_mgr = SessionManager(
            event_bus=self._event_bus,
            logger=get_logger("session"),
        )
        self._session_mgr.subscribe_to_bus()

        # ── AI components + asset loading ─────────────────────────────────
        self._detector = YOLOv8Detector(
            config=settings.detection,
            logger=get_logger("detection"),
        )
        self._detector.load()

        self._tracker = TrajectoryTracker(
            config=settings.tracking,
            frame_width=settings.camera.width,
            frame_height=settings.camera.height,
            roi_margin_px=settings.detection.roi_margin_px,
            logger=get_logger("tracking"),
        )

        self._scorer = WHOScorer(
            config=settings.scoring,
            zscore_threshold=settings.tracking.zscore_threshold,
            logger=get_logger("scoring"),
        )
        self._scorer.load_morph_assets(
            scaler_path=_MORPH_SCALER_PATH,
            features_path=_MORPH_FEATURES_PATH,
        )

        self._seg_worker = SegmentationWorker(
            config=settings.segmentation,
            logger=get_logger("segmentation"),
        )
        self._seg_worker.load(
            scaler_path=_MORPH_SCALER_PATH,
            features_path=_MORPH_FEATURES_PATH,
        )

        self._predictor = SpermPredictor(
            config=settings.prediction,
            logger=get_logger("prediction"),
        )
        self._predictor.load_lstm_assets()

        # ── Pipeline task ─────────────────────────────────────────────────
        self._pipeline_task = RunAIPipelineTask(
            settings=settings,
            detector=self._detector,
            tracker=self._tracker,
            scorer=self._scorer,
            predictor=self._predictor,
            seg_worker=self._seg_worker,
            event_bus=self._event_bus,
            session_mgr=self._session_mgr,
            logger=get_logger("ai"),
        )

        # ── Worker threads ────────────────────────────────────────────────
        self._camera_thread = CameraThread(
            camera=self._camera,
            frame_queue=self._queues.frame_queue,
            logger=get_logger("app"),
            event_bus=self._event_bus,
        )
        self._ai_thread = AIThread(
            task=self._pipeline_task,
            frame_queue=self._queues.frame_queue,
            result_queue=self._queues.result_queue,
            logger=get_logger("app"),
            event_bus=self._event_bus,
        )
        self._stage_thread = StageThread(
            stage=self._stage,
            event_bus=self._event_bus,
            laser=self._laser,
            logger=get_logger("app"),
        )
        self._database_thread = DatabaseThread(
            db=self._database,
            db_queue=self._queues.db_queue,
            event_bus=self._event_bus,
            logger=get_logger("app"),
        )

        # ── GUI Thread ────────────────────────────────────────────────────
        # GUIThread is NOT a BaseThread subclass — Tkinter owns the main
        # thread. MainWindow construction is deferred to run_on_main_thread()
        # which main.py calls on the OS main thread after app.start() returns.
        #
        # self (ApplicationManager) is passed as app_manager so MainWindow /
        # ControlPanel can call self.request_shutdown() for the shutdown button.
        self._gui_thread = GUIThread(
            event_bus=self._event_bus,
            thread_manager=self._thread_manager,
            session_manager=self._session_mgr,
            database=self._database,
            result_queue=self._queues.result_queue,
            app_manager=self,
            logger=get_logger("gui"),
        )

        if self._log:
            self._log.info("ApplicationManager composition complete")

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Register every thread with ThreadManager and start worker threads.

        GUIThread is registered via _GUIThreadAdapter whose .start() is a
        no-op — the GUI starts via gui_thread.run_on_main_thread() in main.py
        after this method returns.

        Raises:
            ApplicationManagerError: start() called more than once.
        """
        if self._started:
            raise ApplicationManagerError(
                "ApplicationManager.start() already called."
            )

        # ── Register GUIThread adapter ────────────────────────────────────
        # stop_priority=5 → GUI stops FIRST in stop_all().
        # The GUI closing signals operators and lets workers flush cleanly
        # before they are themselves asked to stop.
        # max_heartbeat_age_s=30.0 → Tk is event-driven; prevent false stalls.
        self._thread_manager.register(
            _GUIThreadAdapter(self._gui_thread),
            start_priority=5,
            stop_priority=5,
            max_heartbeat_age_s=30.0,
        )

        # ── Register worker threads ───────────────────────────────────────
        self._thread_manager.register(
            self._camera_thread,
            start_priority=10,
            stop_priority=10,
            max_heartbeat_age_s=5.0,
        )
        self._thread_manager.register(
            self._ai_thread,
            start_priority=20,
            stop_priority=20,
            max_heartbeat_age_s=5.0,
        )
        self._thread_manager.register(
            self._stage_thread,
            start_priority=30,
            stop_priority=30,
            max_heartbeat_age_s=10.0,
        )
        self._thread_manager.register(
            self._database_thread,
            start_priority=40,
            stop_priority=40,
            max_heartbeat_age_s=10.0,
        )

        # start_all() calls .start() on every registered object in ascending
        # start_priority order. _GUIThreadAdapter.start() is a no-op — only
        # the four worker threads actually spawn here.
        self._thread_manager.start_all()
        self._started = True

        if self._log:
            self._log.info(
                "ApplicationManager started — worker threads launched, "
                "GUI pending run_on_main_thread()"
            )

    def stop(self, timeout_per_thread_s: float = 2.0) -> None:
        """Stop every managed thread via ThreadManager.

        stop_all() calls request_stop() + join() on every registered object
        in ascending stop_priority order:
            5  → GUIThread adapter  (schedules root.destroy via after(0,...))
            10 → CameraThread
            20 → AIThread
            30 → StageThread
            40 → DatabaseThread

        Args:
            timeout_per_thread_s: Per-thread join timeout. Forwarded to
                                   ThreadManager.stop_all().
        """
        stuck = self._thread_manager.stop_all(
            timeout_per_thread_s=timeout_per_thread_s
        )
        if stuck and self._log:
            self._log.error(
                "ApplicationManager: threads failed to stop cleanly",
                extra={"threads": stuck},
            )
        self._started = False

        if self._log:
            self._log.info("ApplicationManager stopped")

    def request_shutdown(self) -> None:
        """Initiate graceful shutdown from any thread.

        Called by ControlPanel._on_shutdown() via MainWindow (which holds
        a reference to this ApplicationManager as app_manager).

        Schedules root.destroy() via GUIThread.request_stop() which uses
        after(0, ...) — the only cross-thread safe Tk call. mainloop()
        exits, run_on_main_thread() returns in main.py, and main.py calls
        app.stop() in its finally block.

        This method never calls stop() directly — doing so from the Tk
        thread would block mainloop() from processing the destroy() event.
        """
        if self._log:
            self._log.info(
                "ApplicationManager: shutdown requested via request_shutdown()"
            )
        self._gui_thread.request_stop()

    # ── Internal ──────────────────────────────────────────────────────────

    def _build_uart(self) -> AbstractUART:
        """Construct the single shared UART instance."""
        if self._settings.dry_run:
            return MockUART(auto_ack=True, logger=get_logger("app"))
        return SerialUART(
            port=self._settings.stage.port,
            baud_rate=self._settings.stage.baud_rate,
            timeout_s=self._settings.stage.timeout_s,
            logger=get_logger("app"),
        )

    # ── Read-only properties ──────────────────────────────────────────────

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    @property
    def queues(self) -> QueueRegistry:
        return self._queues

    @property
    def thread_manager(self) -> ThreadManager:
        return self._thread_manager

    @property
    def session_manager(self) -> SessionManager:
        return self._session_mgr

    @property
    def database(self) -> Database:
        return self._database

    @property
    def gui_thread(self) -> GUIThread:
        """The GUIThread instance. main.py calls .run_on_main_thread() on this."""
        return self._gui_thread

    def __repr__(self) -> str:
        return f"ApplicationManager(started={self._started})"