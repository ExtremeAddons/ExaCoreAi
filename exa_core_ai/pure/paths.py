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

_TREE_DESC = "paths: percorsi del runtime isolato ExaCoreAi (core dir, data dir, local_config, runtimes, cache, bridge, logs)."

import json
import os
import uuid

_data_dir = None
_op_prefix = ''
_default_runtime = ''


def set_data_dir(base_path: str) -> str:
    """Imposta la directory base ExtremeAddons/ (es. .../ExtremeAddons)."""
    global _data_dir
    if not base_path or not str(base_path).strip():
        raise ValueError("base_path non puo essere vuoto.")
    _data_dir = os.path.abspath(str(base_path))
    return _data_dir


def get_data_dir() -> str:
    return _data_dir or ''


def set_addon_identity(op_prefix: str, runtime_profile: str) -> None:
    """Registra l'identita dell'addon corrente (prefisso operatori + profilo runtime predefinito)."""
    global _op_prefix, _default_runtime
    if not op_prefix or not str(op_prefix).strip():
        raise ValueError("op_prefix non puo essere vuoto.")
    if not runtime_profile or not str(runtime_profile).strip():
        raise ValueError("runtime_profile non puo essere vuoto.")
    _op_prefix = str(op_prefix).strip()
    _default_runtime = str(runtime_profile).strip()


def get_op_prefix() -> str:
    return _op_prefix


def get_default_runtime() -> str:
    return _default_runtime


def get_service_config_path() -> str:
    """Percorso assoluto di exa_core_ai/service_config.json."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'service_config.json')


def load_service_config() -> dict:
    """Legge il service_config.json dell'addon corrente (dict vuoto se assente/invalido)."""
    try:
        with open(get_service_config_path(), 'r', encoding='utf_8') as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def get_core_dir(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    root = os.path.abspath(base_path) if base_path else _data_dir
    if not root:
        raise RuntimeError("Directory dati ExaCoreAi non configurata. Chiamare set_data_dir() prima.")
    if not target_folder_name:
        target_folder_name = load_service_config().get('target_folder_name', 'ExaCoreAi')
    return os.path.join(root, target_folder_name)


def get_local_config_path(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    return os.path.join(get_core_dir(base_path, target_folder_name), 'local_config.json')


def get_install_lock_path(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    return os.path.join(get_core_dir(base_path, target_folder_name), '.install.lock')


def get_manifest_cache_path(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    """Absolute path of the cached remote manifest (last valid copy)."""
    return os.path.join(get_core_dir(base_path, target_folder_name), 'cache', 'manifest_cache.json')


def get_runtimes_dir(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    return os.path.join(get_core_dir(base_path, target_folder_name), 'runtimes')


def get_runtime_dir(profile_id: str, base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    if not profile_id:
        raise ValueError("profile_id non puo essere vuoto.")
    return os.path.join(get_runtimes_dir(base_path, target_folder_name), str(profile_id))


def get_ort_cache_dir(profile_id: str, model_key: str = None,
                      base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    cache_root = os.path.join(get_core_dir(base_path, target_folder_name), 'cache')
    if profile_id:
        cache_root = os.path.join(cache_root, str(profile_id))
    if model_key:
        cache_root = os.path.join(cache_root, str(model_key))
    os.makedirs(cache_root, exist_ok=True)
    return cache_root


def get_bridge_script_path(code_hash12: str, base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    bridge_dir = os.path.join(get_core_dir(base_path, target_folder_name), 'bridge')
    os.makedirs(bridge_dir, exist_ok=True)
    return os.path.join(bridge_dir, f'bridge_in_{code_hash12}.py')


def get_logs_dir(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    logs = os.path.join(get_core_dir(base_path, target_folder_name), 'logs')
    os.makedirs(logs, exist_ok=True)
    return logs


def get_bridge_log_path(op_prefix: str = None, base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    prefix = op_prefix or _op_prefix or 'exa'
    return os.path.join(get_logs_dir(base_path, target_folder_name), f'bridge_stderr_{prefix}.log')


def get_progress_dir(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    progress_dir = os.path.join(get_logs_dir(base_path, target_folder_name), 'progress')
    os.makedirs(progress_dir, exist_ok=True)
    return progress_dir


def make_progress_file_path(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    filename = f'inpaint_progress_{os.getpid()}_{uuid.uuid4().hex}.json'
    return os.path.join(get_progress_dir(base_path, target_folder_name), filename)
