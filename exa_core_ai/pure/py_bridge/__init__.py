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

from .bridge_out import Bridge
from ..local_config_reader import LocalConfigReader

_instances = {}
_default_payload_dirs = []


def _normalize_payload_dirs(payload_dirs):
    if isinstance(payload_dirs, str):
        payload_dirs = [payload_dirs]
    return [os.path.abspath(p) for p in (payload_dirs or [])]


def set_payload_dirs(payload_dirs):
    """Imposta le cartelle task degli addon ospiti (lista di path assoluti)."""
    global _default_payload_dirs
    _default_payload_dirs = _normalize_payload_dirs(payload_dirs)
    for instance in _instances.values():
        instance.payload_dirs = list(_default_payload_dirs)


def set_payload_dir(payload_dir):
    """Compat: imposta una singola cartella task dell'addon ospite."""
    set_payload_dirs([payload_dir])


def get_bridge(runtime_name="python", payload_dirs=None):
    """Restituisce o inizializza il bridge per il runtime richiesto."""
    target_payload = _normalize_payload_dirs(payload_dirs) or list(_default_payload_dirs)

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
        bridge_in_path = reader.get_bridge_in_path()
        instance = Bridge(executable, bridge_in_path, target_payload)
        _instances[runtime_name] = instance
        return instance
    except KeyError as error:
        print(f"Errore configurazione Bridge: {error}")
        return None


def close_all_bridges():
    """Chiude tutti i bridge avviati senza mai sollevare eccezioni."""
    for instance in list(_instances.values()):
        try:
            instance.close()
        except Exception:
            pass
    _instances.clear()


class _LazyBridge:
    """Proxy leggero che risolve il bridge solo al momento dell'uso effettivo."""

    def __getattr__(self, name):
        instance = get_bridge("python")
        if instance is None:
            raise RuntimeError("Servizio ExaCoreAi non ancora installato.")
        return getattr(instance, name)

    def __bool__(self):
        return get_bridge("python") is not None


bridge = _LazyBridge()
