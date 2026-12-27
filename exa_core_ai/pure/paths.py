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

_TREE_DESC = "paths: percorsi del runtime isolato ExaCoreAi (core dir, data dir, local_config)."

import os

_data_dir = None


def set_data_dir(base_path: str) -> str:
    """Imposta la directory base ExtremeAddons/ (es. .../ExtremeAddons)."""
    global _data_dir
    _data_dir = os.path.abspath(base_path)
    return _data_dir


def get_data_dir() -> str:
    return _data_dir or ''


def get_core_dir(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    root = os.path.abspath(base_path) if base_path else _data_dir
    if not root:
        raise RuntimeError("Directory dati ExaCoreAi non configurata. Chiamare set_data_dir() prima.")
    return os.path.join(root, target_folder_name)


def get_local_config_path(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    return os.path.join(get_core_dir(base_path, target_folder_name), 'local_config.json')


def get_logs_dir(base_path: str = None, target_folder_name: str = 'ExaCoreAi') -> str:
    logs = os.path.join(get_core_dir(base_path, target_folder_name), 'logs')
    os.makedirs(logs, exist_ok=True)
    return logs
