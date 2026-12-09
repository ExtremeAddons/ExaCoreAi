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
#   Copyright 2019 2026(C) Andrea Donati
#

import os

_registered_prefix = 'exa'


def get_registered_prefix():
    """Prefisso con cui l'installer è stato registrato: fonte unica per i nomi delle proprietà WindowManager."""
    return _registered_prefix


def register_ai_exa_core(tasks_dir=None, data_dir=None, addon_root=None, op_prefix='exa'):

    global _registered_prefix

    import bpy

    from .icons import register_custom_icons
    from .bl_draw import EXAAICORE_OT_toggle_details
    from .bl_ops_installer import EXAAICORE_OT_installer
    from ..pure.paths import set_data_dir
    from ..pure.py_bridge import get_builtin_workers_dir
    from ..pure.py_bridge import set_payload_dirs

    _registered_prefix = op_prefix

    if data_dir:
        set_data_dir(data_dir)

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
    EXAAICORE_OT_installer.bl_idname = f'{op_prefix}.install_microservice'
    EXAAICORE_OT_installer.__name__ = f'{op_prefix}_install_microservice'
    EXAAICORE_OT_toggle_details.bl_idname = f'{op_prefix}.toggle_details'
    EXAAICORE_OT_toggle_details.__name__ = f'{op_prefix}_toggle_details'

    for cls in (EXAAICORE_OT_installer, EXAAICORE_OT_toggle_details):
        bpy.utils.register_class(cls)

    wm = bpy.types.WindowManager
    setattr(wm, f'{op_prefix}_exa_install_running', bpy.props.BoolProperty(
        name="Is Running",
        default=False
    ))
    setattr(wm, f'{op_prefix}_exa_install_progress', bpy.props.FloatProperty(
        name="Progress",
        default=0.0,
        min=0.0,
        max=100.0,
        subtype='PERCENTAGE'
    ))
    setattr(wm, f'{op_prefix}_exa_install_msg', bpy.props.StringProperty(
        name="Message",
        default=""
    ))

    register_custom_icons()


def unregister_ai_exa_core():

    import bpy

    from .icons import unregister_custom_icons
    from .bl_draw import EXAAICORE_OT_toggle_details, invalidate_status_cache
    from .bl_ops_installer import EXAAICORE_OT_installer
    from ..pure.py_bridge import close_all_bridges

    op_prefix = _registered_prefix

    # Chiude l'eventuale python isolato come demone se è stato avviato
    # (close_all_bridges non solleva se nessun bridge è mai stato creato)
    close_all_bridges()

    wm = bpy.types.WindowManager
    for suffix in ('running', 'progress', 'msg'):
        prop_name = f'{op_prefix}_exa_install_{suffix}'
        if hasattr(wm, prop_name):
            delattr(wm, prop_name)

    for cls in (EXAAICORE_OT_toggle_details, EXAAICORE_OT_installer):
        bpy.utils.unregister_class(cls)

    unregister_custom_icons()
    invalidate_status_cache()
