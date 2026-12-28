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

_TREE_DESC = "exa_core_ai/pure: export pubblico lazy PEP 562 del nucleo ExaCoreAi senza bpy (config, bridge IPC, installer, client AI)."

# pure: nucleo ExaCoreAi senza bpy (config, bridge IPC, installer).

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .file_lock import file_lock
    from .file_lock import is_lock_acquired
    from .local_config_reader import LocalConfigReader
    from .paths import get_core_dir
    from .paths import get_data_dir
    from .paths import get_default_runtime
    from .paths import get_install_lock_path
    from .paths import get_local_config_path
    from .paths import get_op_prefix
    from .paths import get_ort_cache_dir
    from .paths import get_runtime_dir
    from .paths import get_service_config_path
    from .paths import set_addon_identity
    from .paths import set_data_dir
    from .py_bridge import Bridge
    from .py_bridge import bridge
    from .py_bridge import close_all_bridges
    from .py_bridge import close_bridge
    from .py_bridge import get_bridge
    from .py_bridge import add_payload_dir
    from .py_bridge import get_builtin_workers_dir
    from .py_bridge import set_default_runtime
    from .py_bridge import set_payload_dir
    from .py_bridge import set_payload_dirs
    from .installer.orchestrator import Orchestrator
    from .installer.installation_validator import ServiceValidator
    from .inpaint_client import InpaintClient
    from .inpaint_client import shutdown_executors
    from .segmentation_client import SegmentationClient
    from .segmentation_client import discover_segmentation_model


def __getattr__(name):
    if name == 'file_lock':
        from .file_lock import file_lock
        return file_lock
    if name == 'is_lock_acquired':
        from .file_lock import is_lock_acquired
        return is_lock_acquired
    if name == 'LocalConfigReader':
        from .local_config_reader import LocalConfigReader
        return LocalConfigReader
    if name == 'set_data_dir':
        from .paths import set_data_dir
        return set_data_dir
    if name == 'get_data_dir':
        from .paths import get_data_dir
        return get_data_dir
    if name == 'get_core_dir':
        from .paths import get_core_dir
        return get_core_dir
    if name == 'get_local_config_path':
        from .paths import get_local_config_path
        return get_local_config_path
    if name == 'get_service_config_path':
        from .paths import get_service_config_path
        return get_service_config_path
    if name == 'get_install_lock_path':
        from .paths import get_install_lock_path
        return get_install_lock_path
    if name == 'get_runtime_dir':
        from .paths import get_runtime_dir
        return get_runtime_dir
    if name == 'get_ort_cache_dir':
        from .paths import get_ort_cache_dir
        return get_ort_cache_dir
    if name == 'set_addon_identity':
        from .paths import set_addon_identity
        return set_addon_identity
    if name == 'get_op_prefix':
        from .paths import get_op_prefix
        return get_op_prefix
    if name == 'get_default_runtime':
        from .paths import get_default_runtime
        return get_default_runtime
    if name == 'Bridge':
        from .py_bridge import Bridge
        return Bridge
    if name == 'bridge':
        from .py_bridge import bridge
        return bridge
    if name == 'get_bridge':
        from .py_bridge import get_bridge
        return get_bridge
    if name == 'close_bridge':
        from .py_bridge import close_bridge
        return close_bridge
    if name == 'set_default_runtime':
        from .py_bridge import set_default_runtime
        return set_default_runtime
    if name == 'add_payload_dir':
        from .py_bridge import add_payload_dir
        return add_payload_dir
    if name == 'get_builtin_workers_dir':
        from .py_bridge import get_builtin_workers_dir
        return get_builtin_workers_dir
    if name == 'set_payload_dir':
        from .py_bridge import set_payload_dir
        return set_payload_dir
    if name == 'set_payload_dirs':
        from .py_bridge import set_payload_dirs
        return set_payload_dirs
    if name == 'close_all_bridges':
        from .py_bridge import close_all_bridges
        return close_all_bridges
    if name == 'Orchestrator':
        from .installer.orchestrator import Orchestrator
        return Orchestrator
    if name == 'ServiceValidator':
        from .installer.installation_validator import ServiceValidator
        return ServiceValidator
    if name == 'InpaintClient':
        from .inpaint_client import InpaintClient
        return InpaintClient
    if name == 'shutdown_executors':
        from .inpaint_client import shutdown_executors
        return shutdown_executors
    if name == 'SegmentationClient':
        from .segmentation_client import SegmentationClient
        return SegmentationClient
    if name == 'discover_segmentation_model':
        from .segmentation_client import discover_segmentation_model
        return discover_segmentation_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
