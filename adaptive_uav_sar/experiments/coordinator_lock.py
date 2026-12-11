"""Process-level exclusive coordinator lock for a local POSIX execution directory."""
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class CoordinatorBusyError(RuntimeError):
    """Another coordinator holds the execution directory lock."""


@contextmanager
def coordinator_lock(directory: Path) -> Iterator[None]:
    """Hold a nonblocking OS advisory lock until the coordinator exits.

    macOS/Linux local filesystems are supported. The persistent lock file is
    intentionally never unlinked: replacing its inode could admit two writers.
    The OS releases the lock even after SIGKILL; no PID-based stale lock removal
    is needed. All cooperating writers must use this same lock.
    """
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError('Coordinator locking requires POSIX flock (macOS/Linux).') from exc
    path = Path(directory) / 'coordinator.lock'
    with path.open('a+b') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CoordinatorBusyError(f'Execution directory is locked: {directory}') from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
