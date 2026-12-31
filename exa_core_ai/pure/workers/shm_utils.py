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

_TREE_DESC = 'shm_utils: apertura/scrittura array NumPy su SharedMemory per i worker isolati (zero bpy, zero file su disco).'

import contextlib
import multiprocessing.shared_memory as _shm
import numpy as np

try:
    from multiprocessing import resource_tracker
except ImportError:  # pragma: no cover
    resource_tracker = None


def _untrack(name):
    """Rimuove il blocco dal resource_tracker: sara' Blender (creatore lato client) a unlinkarlo."""
    if resource_tracker is None:
        return
    try:
        resource_tracker.unregister(name, 'shared_memory')
    except Exception:
        pass


def _open_existing(name):
    """Apre un segmento esistente senza registrarlo nel resource_tracker."""
    try:
        return _shm.SharedMemory(name=name, create=False, track=False)
    except TypeError:
        # track= esiste solo da Python 3.13: su versioni precedenti si deregistra a mano.
        shm = _shm.SharedMemory(name=name, create=False)
        _untrack(getattr(shm, '_name', name))
        return shm


@contextlib.contextmanager
def open_shm_array(shm_info):
    """Apre un segmento SharedMemory esistente e restituisce una vista NumPy zero-copy.

    La vista punta direttamente al buffer condiviso (nessuna copia). Il blocco finally
    rilascia sempre la vista e chiude l'handle (senza unlink: la rimozione resta del
    processo creatore tramite `unlink_shm`).
    """
    name = shm_info['name']
    shape = tuple(shm_info['shape'])
    dtype = np.dtype(shm_info.get('dtype') or np.uint8)
    shm = _open_existing(name)
    view = None
    try:
        view = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        yield view
    finally:
        del view
        try:
            shm.close()
        except Exception:
            pass


def unlink_shm(shm_info):
    """Esegue in sicurezza l'unlink del segmento dal processo creatore (ignora assenza/errori).

    Apre l'handle con il tracking standard di SharedMemory (registra) e lascia che
    `unlink()` deregistri dal resource_tracker: la coppia register/unregister resta
    bilanciata anche su Python < 3.13 (niente KeyError o tracce spurie del tracker).
    """
    if not shm_info:
        return
    name = shm_info.get('name') if isinstance(shm_info, dict) else str(shm_info)
    if not name:
        return
    try:
        try:
            shm = _shm.SharedMemory(name=name, create=False, track=True)
        except TypeError:
            shm = _shm.SharedMemory(name=name, create=False)
    except (FileNotFoundError, OSError):
        return
    try:
        shm.unlink()
    except (FileNotFoundError, OSError):
        pass
    finally:
        try:
            shm.close()
        except Exception:
            pass


def read_shm_array(shm_info, copy=True):
    """Apre un segmento SharedMemory esistente (create=False) e restituisce un array NumPy.

    Non esegue unlink: la rimozione del segmento resta di competenza del processo
    Blender creatore (SharedMemoryTransfer.read_and_release).
    """
    name = shm_info['name']
    shape = tuple(shm_info['shape'])
    dtype = np.dtype(shm_info.get('dtype') or np.uint8)
    shm = _open_existing(name)
    arr = None
    out = None
    try:
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        out = np.array(arr, copy=True) if copy else arr
    finally:
        del arr
        shm.close()
    return out


def _write_new_shm(arr):
    """Crea un segmento SharedMemory, ci copia `arr` e ritorna (handle aperto, descrittore)."""
    arr = np.ascontiguousarray(arr)
    try:
        shm = _shm.SharedMemory(create=True, size=arr.nbytes, track=False)
    except TypeError:
        # track= esiste solo da Python 3.13: su versioni precedenti si deregistra a mano.
        shm = _shm.SharedMemory(create=True, size=arr.nbytes)
        _untrack(getattr(shm, '_name', ''))
    view = None
    try:
        view = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
        np.copyto(view, arr)
    except Exception:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass
        raise
    finally:
        del view
    return shm, {'name': shm.name, 'shape': tuple(arr.shape), 'dtype': arr.dtype.str}


def write_shm_array(arr):
    """Copia l'array in un nuovo segmento SharedMemory e ne ritorna il descrittore.

    Chiude subito l'handle del creatore (su Windows il segmento sopravvive solo finche'
    un handle resta aperto: usare `ShmKeeper` quando il destinatario legge piu tardi).

    Returns:
        dict: {'name': shm.name, 'shape': tuple, 'dtype': str} serializzabile via bridge.
    """
    shm, info = _write_new_shm(arr)
    try:
        shm.close()
    except Exception:
        pass
    return info


class ShmKeeper:
    """Tiene aperti gli handle SharedMemory creati con `write()` finche' non rilasciati.

    Su Windows il kernel distrugge il segmento quando l'ultimo handle viene chiuso:
    il processo creatore deve conservarlo finche' il ricevente non ha letto i dati.
    `release(info)` chiude un singolo segmento, `release_all()` chiude tutti gli handle.
    """

    def __init__(self):
        self._handles = {}
        self._names = []

    def write(self, arr):
        """Crea un segmento, copia `arr` e conserva l'handle aperto; ritorna il descrittore."""
        shm, info = _write_new_shm(arr)
        name = info['name']
        self._handles[name] = shm
        self._names.append(name)
        return info

    def release(self, info):
        """Chiude l'handle del segmento descritto da `info` (idempotente)."""
        name = info.get('name') if isinstance(info, dict) else str(info or '')
        shm = self._handles.pop(name, None)
        try:
            self._names.remove(name)
        except ValueError:
            pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass

    def release_all(self):
        """Chiude tutti gli handle ancora aperti (idempotente)."""
        for name in list(self._names):
            self.release({'name': name})
        self._handles.clear()
        self._names.clear()

    def __len__(self):
        return len(self._handles)