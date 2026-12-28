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

# py_bridge

import os
import threading

from .bridge_out import Bridge
from ..local_config_reader import LocalConfigReader

_instances = {}
_default_payload_dirs = []
_default_runtime_name = 'python'
# Serializza apertura/chiusura dei bridge: chi apre non riceve mai un bridge in
# corso di chiusura (il daemon verrebbe terminato a metà richiesta).
_bridge_lock = threading.RLock()


def set_default_runtime(runtime_name):
    """Imposta il profilo runtime predefinito (chiave in local_config.json)."""
    global _default_runtime_name
    if runtime_name and str(runtime_name).strip():
        _default_runtime_name = str(runtime_name).strip()
    return _default_runtime_name


def get_default_runtime_name():
    return _default_runtime_name


def _normalize_payload_dirs(payload_dirs):
    if isinstance(payload_dirs, str):
        payload_dirs = [payload_dirs]
    return [os.path.abspath(p) for p in (payload_dirs or [])]


def get_builtin_workers_dir():
    """Return the absolute path to the built-in ExaCoreAi workers directory."""
    # Risolve exa_core_ai/pure/workers relativamente a questo modulo
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'workers'))


def set_payload_dirs(payload_dirs):
    """Imposta le cartelle task degli addon ospiti (lista di path assoluti in ordine di priorita)."""
    global _default_payload_dirs
    normalized = _normalize_payload_dirs(payload_dirs)
    # I worker built-in sono sempre risolvibili come fallback (priorita piu bassa).
    builtin = get_builtin_workers_dir()
    normalized = [path for path in normalized if path != builtin]
    normalized.append(builtin)
    with _bridge_lock:
        _default_payload_dirs = normalized
        for instance in list(_instances.values()):
            instance.payload_dirs = list(_default_payload_dirs)


def _insert_before_builtin(paths, norm_path):
    builtin = get_builtin_workers_dir()
    if builtin in paths:
        index = paths.index(builtin)
        paths.insert(index, norm_path)
    else:
        paths.append(norm_path)


def add_payload_dir(payload_dir):
    """Add a directory to the default payload sys_paths (before the builtin fallback)."""
    if not payload_dir:
        return
    norm_path = os.path.abspath(payload_dir)
    with _bridge_lock:
        # Evita duplicati mantenendo l'ordine di priorita (builtin sempre ultimo)
        if norm_path not in _default_payload_dirs:
            _insert_before_builtin(_default_payload_dirs, norm_path)
        for instance in list(_instances.values()):
            if norm_path not in instance.payload_dirs:
                _insert_before_builtin(instance.payload_dirs, norm_path)


def set_payload_dir(payload_dir):
    """Compat: imposta una singola cartella task dell'addon ospite."""
    set_payload_dirs([payload_dir])


def get_bridge(runtime_name=None, payload_dirs=None):
    """Restituisce o inizializza il bridge per il runtime richiesto."""
    if runtime_name is None:
        runtime_name = _default_runtime_name
    target_payload = _normalize_payload_dirs(payload_dirs) or list(_default_payload_dirs)

    with _bridge_lock:
        if runtime_name in _instances:
            instance = _instances[runtime_name]
            if target_payload:
                instance.payload_dirs = list(target_payload)
            return instance

        reader = LocalConfigReader()
        if not reader.is_available():
            return None

        try:
            executable = reader.get_runtime(runtime_name)
            instance = Bridge(executable, None, target_payload, runtime_name=runtime_name)
            _instances[runtime_name] = instance
            return instance
        except KeyError as error:
            print(f"Errore configurazione Bridge: {error}")
            return None


def get_open_bridge(runtime_name=None):
    """Restituisce il bridge già inizializzato per il runtime, senza mai crearne uno."""
    if runtime_name is None:
        runtime_name = _default_runtime_name
    with _bridge_lock:
        return _instances.get(runtime_name)


def close_bridge(runtime_name=None):
    """Chiude il bridge del runtime indicato senza mai sollevare eccezioni."""
    if runtime_name is None:
        runtime_name = _default_runtime_name
    with _bridge_lock:
        instance = _instances.pop(runtime_name, None)
    if instance is not None:
        try:
            instance.close()
        except Exception:
            pass


def close_all_bridges():
    """Chiude tutti i bridge avviati senza mai sollevare eccezioni.

    La chiusura resta serializzata con `get_bridge` (`_bridge_lock`): chi apre
    un bridge concorrentemente attende la fine del teardown e ne ottiene uno nuovo,
    mai un bridge con il daemon in fase di terminazione.
    """
    with _bridge_lock:
        instances = list(_instances.values())
        _instances.clear()
        for instance in instances:
            try:
                instance.close()
            except Exception:
                pass


class _LazyBridge:
    """Proxy leggero che risolve il bridge solo al momento dell'uso effettivo."""

    def __getattr__(self, name):
        instance = get_bridge(_default_runtime_name)
        if instance is None:
            raise RuntimeError("Servizio ExaCoreAi non ancora installato.")
        return getattr(instance, name)

    def __bool__(self):
        return get_bridge(_default_runtime_name) is not None


bridge = _LazyBridge()
