#   #
#    This program is free software; you can redistribute it and/or
#    modify it under the terms of the GNU General Public License
#    as published by the Free Software Foundation; either version
#    of the License, or (at your option) any later version.
#   #
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#   #
#    You should have received a copy of the GNU General Public License
#    along with this program; if not, write to the Free Software Foundation,
#    Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
#   #
#   Copyright 2019-2026(C) Andrea Donati

_TREE_DESC = "file_lock: lock consultivo OS (fcntl.flock / msvcrt.locking) con supporto timeout e re-entrancy in-process."

import os
import threading
import time
from contextlib import contextmanager

if os.name == 'nt':
    import msvcrt
else:
    import fcntl


class FileLockTimeout(TimeoutError):
    """Sollevata quando il lock non viene acquisito entro il timeout."""


_held_guard = threading.Lock()
_held = {}


def _try_acquire(fd):
    if os.name == 'nt':
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _release(fd):
    try:
        if os.name == 'nt':
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def file_lock(path, timeout=0.0, poll_interval=0.1):
    """Acquisisce un lock esclusivo consultivo sul file indicato.

    Il lock e rilasciato dal kernel anche in caso di crash del processo.
    Un secondo ingresso nello stesso processo (stesso path) e re-entrante.
    timeout=None attende indefinitamente; timeout=0 tenta una sola volta.
    """
    if not path:
        raise ValueError("Percorso lock non valido.")
    key = os.path.abspath(path)

    with _held_guard:
        entry = _held.get(key)
        if entry is not None:
            entry['depth'] += 1
            reentrant = True
        else:
            reentrant = False

    if reentrant:
        try:
            yield
        finally:
            with _held_guard:
                entry = _held.get(key)
                if entry is not None:
                    entry['depth'] -= 1
                    if entry['depth'] <= 0:
                        _held.pop(key, None)
                        _release(entry['fd'])
                        try:
                            os.close(entry['fd'])
                        except OSError:
                            pass
        return

    parent = os.path.dirname(key)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd = os.open(key, os.O_RDWR | os.O_CREAT, 0o644)
    if os.name == 'nt':
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b'0')
        except OSError:
            pass

    acquired = False
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    while True:
        if _try_acquire(fd):
            acquired = True
            break
        if deadline is not None and time.monotonic() >= deadline:
            break
        time.sleep(poll_interval)

    if not acquired:
        try:
            os.close(fd)
        except OSError:
            pass
        raise FileLockTimeout(f"Lock gia acquisito da un altro processo: {key}")

    with _held_guard:
        _held[key] = {'fd': fd, 'depth': 1}
    try:
        yield
    finally:
        with _held_guard:
            entry = _held.pop(key, None)
        if entry is not None:
            _release(entry['fd'])
            try:
                os.close(entry['fd'])
            except OSError:
                pass


def is_lock_acquired(path) -> bool:
    """True se il lock sul percorso e acquisito (da questo o da un altro processo)."""
    if not path:
        return False
    key = os.path.abspath(path)
    with _held_guard:
        if key in _held:
            return True
    if not os.path.exists(key):
        return False
    try:
        fd = os.open(key, os.O_RDWR)
    except OSError:
        try:
            fd = os.open(key, os.O_RDONLY)
        except OSError:
            return False
    try:
        if _try_acquire(fd):
            _release(fd)
            return False
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
