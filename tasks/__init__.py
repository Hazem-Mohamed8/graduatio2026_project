"""
ivf_system/tasks
================
Task layer for the IVF Sperm Selection System.

PUBLIC API
----------
All consumers import from this package only.
Never import directly from base_task or pipeline_task submodules.

    from ivf_system.tasks import AbstractTask, RunAIPipelineTask

Package responsibilities
------------------------
Tasks are the unit-of-work layer between threads and domain logic.

  Thread  →  calls task.execute_timed(frame)  →  gets result dict
  Thread  →  puts result dict into queue / publishes event

This separation means:
  - Business logic is in the task, fully testable without threads.
  - Thread code (BaseThread subclasses) contains only scheduling,
    queue interaction, and event publishing — no inference logic.
  - Each task is a pure callable: inject dependencies, call execute(),
    receive a plain dict.

Task contract:
    execute(frame, **context) -> dict

    Always returns at minimum: {"success": bool}
    Raises on unrecoverable errors (thread handles via error counter).

    Use execute_timed() in production — it adds:
        task_name, latency_ms, call_count, error_count

Current tasks:
    RunAIPipelineTask  — full per-frame AI pipeline
                         detect → track → score → predict → convert
                         Called by AIThread on every frame.

Planned tasks (future phases):
    HomingTask         — command stage to home position (UARTThread)
    MoveStageTask      — command stage to (x_mm, y_mm) (UARTThread)
    FireLaserTask      — trigger laser pulse (UARTThread)

Task creation (ApplicationManager only):
    task = RunAIPipelineTask(
        detector=detector,
        tracker=tracker,
        scorer=scorer,
        predictor=predictor,
        mm_per_pixel_x=settings.stage.mm_per_pixel_x,
        mm_per_pixel_y=settings.stage.mm_per_pixel_y,
        logger=get_logger("ai"),
    )

Injection into threads:
    ai_thread = AIThread(
        task=task,
        frame_queue=registry.frame_queue,
        result_queue=registry.result_queue,
        command_queue=registry.command_queue,
        db_queue=registry.db_queue,
        session_mgr=session_mgr,
        event_bus=bus,
        logger=get_logger("ai"),
    )

Performance monitoring (watchdog / GUI):
    stats = task.stats()
    # {"task": "RunAIPipelineTask", "call_count": N,
    #  "error_count": N, "avg_latency_ms": N, "total_ms": N}

Tasks are NOT thread-safe internally.
Each thread owns exactly one task instance.
"""

from ivf_system.tasks.base_task import AbstractTask
from ivf_system.tasks.pipeline_task import RunAIPipelineTask

from .base_task import BaseTask, AbstractTask
from .pipeline_task import RunAIPipelineTask

__all__ = [
    "BaseTask",
    "AbstractTask",
    "RunAIPipelineTask",
]