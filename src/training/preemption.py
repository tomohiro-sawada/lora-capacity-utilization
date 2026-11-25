"""SLURM-friendly preemption signaling for training.

Registers SIGTERM and SIGUSR1 handlers that set a flag only; the trainer
checks the flag at optimizer-step boundaries and writes a checkpoint before
raising :class:`TrainingPreempted`.
"""

from __future__ import annotations

import signal
import threading
from typing import Callable


class TrainingPreempted(BaseException):
    """Raised when a clean preemption checkpoint was written and training must stop.

    Subclass BaseException so ``except Exception`` in outer code does not swallow it
    if callers mix patterns; :func:`run_train.main` should catch this explicitly.
    """


_preemption_lock = threading.Lock()
_preemption_requested: bool = False
_last_signal: int | None = None
_installed: bool = False


def preemption_requested() -> bool:
    """Return True if a signal requested graceful shutdown."""
    with _preemption_lock:
        return _preemption_requested


def last_preemption_signal() -> int | None:
    """Numeric signal number that triggered preemption, if any."""
    with _preemption_lock:
        return _last_signal


def reset_preemption_flag() -> None:
    """Clear the flag (mainly for tests)."""
    global _preemption_requested, _last_signal
    with _preemption_lock:
        _preemption_requested = False
        _last_signal = None


def _handler(signum: int, _frame: object) -> None:
    global _preemption_requested, _last_signal
    with _preemption_lock:
        _preemption_requested = True
        _last_signal = int(signum)


def install_preemption_handlers(
    *,
    signals: tuple[int, ...] = (signal.SIGTERM, signal.SIGUSR1),
) -> None:
    """Install handlers for SIGTERM and SIGUSR1 (best-effort).

    Idempotent: repeated calls are ignored after the first successful install.
    """
    global _installed
    if _installed:
        return
    for sig in signals:
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            # Platform or context without signal support (e.g. some tests)
            continue
    _installed = True


def uninstall_preemption_handlers(
    *,
    restore_default: Callable[[int], None] | None = None,
    signals: tuple[int, ...] = (signal.SIGTERM, signal.SIGUSR1),
) -> None:
    """Restore default handlers (test helper)."""
    global _installed
    restorer = restore_default or (lambda s: signal.signal(s, signal.SIG_DFL))
    for sig in signals:
        try:
            restorer(sig)
        except (ValueError, OSError):
            continue
    _installed = False
    reset_preemption_flag()
