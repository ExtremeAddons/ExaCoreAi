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
#

import os

_registered_prefix = ''


def get_registered_prefix():
    """Prefisso con cui l'installer è stato registrato: fonte unica per i nomi delle proprietà WindowManager."""
    return _registered_prefix


def _service_default_runtime():
    from ..pure.paths import load_service_config
    config = load_service_config()
    default_runtime = config.get('default_runtime')
    if not default_runtime:
        runtimes = config.get('runtimes') or {}
        default_runtime = next(iter(runtimes), 'python')
    return default_runtime


def _register_operator(cls, op_prefix, suffix):
    """Registra un operatore con bl_idname e nome classe dinamici, senza collisioni."""
    import bpy

    cls.bl_idname = f'{op_prefix}.{suffix}'
    full_name = f'{op_prefix.upper()}_OT_{suffix}'
    existing = getattr(bpy.types, full_name, None)
    if existing is not None and existing is not cls:
        raise RuntimeError(f"Collisione operatore: '{full_name}' gia registrata su bpy.types.")
    cls.__name__ = full_name
    cls.__qualname__ = full_name
    bpy.utils.register_class(cls)
    return cls


def _register_window_manager_properties(op_prefix):
    import bpy

    wm = bpy.types.WindowManager
    specs = (
        ('running', lambda: bpy.props.BoolProperty(name="Is Running", default=False)),
        ('progress', lambda: bpy.props.FloatProperty(
            name="Progress", default=0.0, min=0.0, max=100.0, subtype='PERCENTAGE'
        )),
        ('msg', lambda: bpy.props.StringProperty(name="Message", default="")),
        ('indeterminate', lambda: bpy.props.BoolProperty(name="Indeterminate Progress", default=False)),
        ('detail', lambda: bpy.props.StringProperty(name="Download Detail", default="")),
        ('error', lambda: bpy.props.StringProperty(name="Install Error", default="")),
    )
    for suffix, make_prop in specs:
        prop_name = f'{op_prefix}_exa_install_{suffix}'
        if not hasattr(wm, prop_name):
            setattr(wm, prop_name, make_prop())


def register_ai_exa_core(tasks_dir=None, data_dir=None, addon_root=None, op_prefix=None):

    global _registered_prefix

    import bpy

    if not op_prefix or not str(op_prefix).strip():
        raise ValueError("register_ai_exa_core requires op_prefix (non-empty).")
    op_prefix = str(op_prefix).strip()

    from .icons import register_custom_icons
    from .bl_draw import EXAAICORE_OT_dismiss_install_error, EXAAICORE_OT_toggle_details
    from .bl_ops_installer import EXAAICORE_OT_installer
    from ..pure.paths import set_addon_identity, set_data_dir
    from ..pure.py_bridge import get_builtin_workers_dir
    from ..pure.py_bridge import set_default_runtime
    from ..pure.py_bridge import set_payload_dirs

    _registered_prefix = op_prefix

    if data_dir:
        set_data_dir(data_dir)

    default_runtime = _service_default_runtime()
    set_addon_identity(op_prefix, default_runtime)
    set_default_runtime(default_runtime)

    if addon_root is None:
        addon_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Include sempre i worker condivisi di ExaCoreAi; aggiunge eventuali cartelle custom solo se fornite
    payload_dirs = [get_builtin_workers_dir()]
    if tasks_dir:
        payload_dirs.append(tasks_dir)
    if addon_root:
        payload_dirs.append(addon_root)
    set_payload_dirs(payload_dirs)

    # Prefisso dinamico: se più addon ExtremeAddons sono attivi contemporaneamente
    # i bl_idname non collidono mai.
    _register_operator(EXAAICORE_OT_installer, op_prefix, 'install_microservice')
    _register_operator(EXAAICORE_OT_toggle_details, op_prefix, 'toggle_details')
    _register_operator(EXAAICORE_OT_dismiss_install_error, op_prefix, 'dismiss_install_error')

    _register_window_manager_properties(op_prefix)

    register_custom_icons()


def unregister_ai_exa_core():

    global _registered_prefix

    import bpy

    from .icons import unregister_custom_icons
    from .bl_draw import (
        EXAAICORE_OT_dismiss_install_error,
        EXAAICORE_OT_toggle_details,
        invalidate_status_cache,
    )
    from .bl_ops_installer import EXAAICORE_OT_installer
    from ..pure.py_bridge import close_bridge
    from ..pure.paths import get_default_runtime

    op_prefix = _registered_prefix
    default_runtime = get_default_runtime() or _service_default_runtime()

    # Annulla un eventuale Orchestrator attivo
    orchestrator = getattr(EXAAICORE_OT_installer, '_active_orchestrator', None)
    if orchestrator is not None:
        try:
            orchestrator.request_cancel()
        except Exception:
            pass
        EXAAICORE_OT_installer._active_orchestrator = None
        EXAAICORE_OT_installer.orchestrator = None

    try:
        from ..pure.inpaint_client import shutdown_executors
        shutdown_executors()
    except Exception:
        pass
    try:
        from ..pure.segmentation_client import shutdown_executors as shutdown_segmentation_executors
        shutdown_segmentation_executors()
    except Exception:
        pass

    # Chiude l'eventuale python isolato come demone se è stato avviato
    try:
        close_bridge(default_runtime)
    except Exception:
        pass

    wm = bpy.types.WindowManager
    for suffix in ('running', 'progress', 'msg', 'indeterminate', 'detail', 'error'):
        prop_name = f'{op_prefix}_exa_install_{suffix}'
        if hasattr(wm, prop_name):
            delattr(wm, prop_name)

    for cls in (
        EXAAICORE_OT_dismiss_install_error,
        EXAAICORE_OT_toggle_details,
        EXAAICORE_OT_installer,
    ):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass

    unregister_custom_icons()
    invalidate_status_cache()
    _registered_prefix = ''
