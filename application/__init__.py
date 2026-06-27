"""
ivf_system/application
========================
The application layer — exactly one public class: ApplicationManager.

This package is the composition root of the entire system. No other
package may construct EventBus, QueueRegistry, ThreadManager, the shared
UART, StageController, LaserController, or any of the four managed
threads directly — they are all constructed exactly once here and
injected everywhere else.

USAGE:
    from ivf_system.application import ApplicationManager

    app = ApplicationManager(settings=settings)
    app.start()
    ...
    app.stop()
"""

from ivf_system.application.application_manager import (
    ApplicationManager,
    ApplicationManagerError,
)

__all__ = [
    "ApplicationManager",
    "ApplicationManagerError",
]