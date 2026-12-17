"""Process lifetime and exclusive ownership of shared interactive resources.

This module intentionally uses only the standard library: the launch lifetime
must be established before importing ROS or native geometry libraries.
"""
import ctypes
import errno
import fcntl
import os
from pathlib import Path
import signal
import stat
import sys


def bind_to_launch():
    """Bind a direct launch child to its owner, including the startup race.

The token is consumed so subprocesses started by this application do not
mistake their immediate parent for the original launch process.
"""
    token = os.environ.pop('SIMLAB_LAUNCH_PID', None)
    if token is None:
        return
    expected = int(token)
    if expected <= 1 or os.getppid() != expected:
        raise SystemExit('Launch owner exited before application startup')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # Linux PR_SET_PDEATHSIG
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    if os.getppid() != expected:
        raise SystemExit('Launch owner exited during application startup')


def main(argv=None):
    """Exec a launch child without adding a supervisor process or thread."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2 or args[0] != '--exec':
        raise SystemExit('Usage: python3 -m simlab.process_lifecycle --exec PROGRAM [ARG ...]')
    bind_to_launch()
    os.execvp(args[1], args[1:])


class ResourceLease:
    """Kernel-owned exclusive lease, automatically released on process exit.

The persistent file is a lock identity, not a PID-based liveness registry.
Never unlink it: doing so would allow two owners to lock different inodes.
"""

    def __init__(self, key):
        if not key or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in key):
            raise ValueError('Invalid resource lease key')
        # A process-specific TMPDIR must not create a second lock identity for
        # the same DDS resources. Linux /tmp is shared by local launch sessions.
        directory = Path('/tmp') / f'simlab-{os.getuid()}'
        directory.mkdir(mode=0o700, exist_ok=True)
        metadata = directory.lstat()
        if (not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid()
                or stat.S_IMODE(metadata.st_mode) != 0o700):
            raise RuntimeError(f'Unsafe resource lease directory: {directory}')
        self._fd = None
        fd = os.open(directory / (key + '.lock'),
                     os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.write(fd, str(os.getpid()).encode('ascii'))
        except BaseException as error:
            owner = os.pread(fd, 64, 0).decode('ascii', errors='replace').strip()
            os.close(fd)
            if isinstance(error, OSError) and error.errno in (errno.EAGAIN, errno.EACCES):
                detail = f' (PID {owner})' if owner.isdecimal() else ''
                raise RuntimeError(f'Another controller owns {key}{detail}; close its launch first') from error
            raise
        self._fd = fd

    def close(self):
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()


def acquire_launch_lease(domain_id):
    """Reject shared-domain launch conflicts before any robot process starts.

    The returned lease belongs to the launch process for its entire lifetime.
    The frontend probe also detects launches predating this admission guard.
    It is released immediately so the admitted frontend can acquire its lease.
    """
    domain_id = int(domain_id)
    if domain_id < 0:
        raise ValueError('ROS_DOMAIN_ID must be nonnegative')
    lease = ResourceLease(f'launch-domain-{domain_id}')
    try:
        with ResourceLease(f'interactive-domain-{domain_id}'):
            pass
    except BaseException:
        lease.close()
        raise
    return lease


if __name__ == '__main__':
    main()
