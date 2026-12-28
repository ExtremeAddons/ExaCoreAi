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

import math
import os
import queue
import shutil
import time

import bpy
from ..pure.file_lock import file_lock, is_lock_acquired
from ..pure.installer.local_config_writer import (
    _atomic_write_json,
    _read_json,
)
from ..pure.installer.orchestrator import Orchestrator
from ..pure.paths import (
    get_core_dir,
    get_install_lock_path,
    get_local_config_path,
    get_op_prefix,
    get_runtime_dir,
    load_service_config,
)
from ..pure.py_bridge import close_all_bridges, close_bridge
from .bl_draw import Draw, invalidate_status_cache


class EXAAICORE_OT_installer(bpy.types.Operator):
    bl_label = "Install ExaCoreAi Engine"
    bl_options = {'REGISTER', 'INTERNAL'}

    options: bpy.props.EnumProperty(
        name="Options",
        description="Choose an option",
        items=[
            ('INSTALL', "Install", "Install the microservice"),
            ('UNINSTALL', "Uninstall", "Uninstall the microservice")
        ],
        default='INSTALL'
    )

    install_path: bpy.props.StringProperty(
        name="Install path",
        description="Absolute path to the ExtremeAddons root folder",
        options={'HIDDEN'},
        default="",
    )

    confirm: bpy.props.EnumProperty(
        name="Confirm",
        description="Confirm that you want to proceed",
        items=[
            ('YES', "Yes", "Proceed"),
            ('NO', "No", "Cancel")
        ],
        default='NO'
    )

    _timer = None
    orchestrator = None
    _active_orchestrator = None
    _cached_config = None

    def _prop(self, suffix):
        """Nome della proprietà WindowManager: stesso prefisso usato dalla registrazione (mai derivato da bl_idname)."""
        from . import get_registered_prefix
        return f'{get_registered_prefix()}_exa_install_{suffix}'

    def _ensure_wm_props(self):
        """Registra le proprietà WindowManager se assenti (sessioni senza register_ai_exa_core)."""
        import bpy
        wm_type = bpy.types.WindowManager
        specs = (
            ('running', lambda: bpy.props.BoolProperty(name="Is Running", default=False)),
            ('progress', lambda: bpy.props.FloatProperty(name="Progress", default=0.0, min=0.0, max=100.0, subtype='PERCENTAGE')),
            ('indeterminate', lambda: bpy.props.BoolProperty(name="Indeterminate Progress", default=False)),
            ('msg', lambda: bpy.props.StringProperty(name="Message", default="")),
            ('detail', lambda: bpy.props.StringProperty(name="Download Detail", default="")),
        )
        for suffix, make_prop in specs:
            prop_name = self._prop(suffix)
            if not hasattr(wm_type, prop_name):
                setattr(wm_type, prop_name, make_prop())

    def invoke(self, context, event):
        self._load_config()
        self.confirm = 'NO'
        return context.window_manager.invoke_props_dialog(self, width=450)

    def _cleanup_wm_props(self, context):
        wm = context.window_manager
        for suffix, value in (('running', False), ('progress', 0.0), ('indeterminate', False), ('msg', ""), ('detail', "")):
            prop_name = self._prop(suffix)
            if hasattr(wm, prop_name):
                setattr(wm, prop_name, value)

    def _load_config(self):
        if self._cached_config is not None:
            return
        self._cached_config = load_service_config()

    def draw(self, context):
        if self.options == 'INSTALL':
            self._popup_install(context)
        elif self.options == 'UNINSTALL':
            self._popup_uninstall(context)

    def _popup_install(self, context):
        layout = self.layout
        layout.separator()
        layout.label(text="Warning: Missing or outdated components will be downloaded.", icon='INFO')
        layout.label(text="Already installed components are skipped.")
        layout.label(text="This process requires an active internet connection.")
        layout.label(text="Files will be extracted to your disk without altering Blender.")

        from . import get_registered_prefix
        Draw(extreme_addons_path=self.install_path, op_prefix=get_registered_prefix()).draw_requirement_files(
            layout, use_box=True
        )

        layout.separator()
        layout.label(text="Are you sure you want to proceed?", icon='QUESTION')
        layout.separator()

        row = layout.row()
        row.prop(self, "confirm", expand=True)
        layout.separator()

    def _popup_uninstall(self, context):
        layout = self.layout
        layout.separator()
        layout.label(text="Warning: This will remove the ExaCoreAi engine and its assets.", icon='ERROR')
        layout.label(text="This process will delete files from your disk.")
        layout.label(text="Are you sure you want to proceed?")
        layout.separator()

        row = layout.row()
        row.prop(self, "confirm", expand=True)
        layout.separator()

    def execute(self, context):
        if self.options == 'INSTALL':
            return self._install(context)
        elif self.options == 'UNINSTALL':
            return self._uninstall(context)
        return {'FINISHED'}

    def _cleanup(self, context):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
        self._timer = None
        self.orchestrator = None
        type(self)._active_orchestrator = None
        self._cleanup_wm_props(context)
        if context.area:
            context.area.tag_redraw()

    def _install(self, context):
        if self.confirm == 'NO':
            self._cleanup_wm_props(context)
            self.report({'INFO'}, "Installation cancelled by user.")
            return {'CANCELLED'}

        base_path = os.path.abspath(os.path.expanduser(self.install_path.strip()))
        if not base_path:
            self.report({'ERROR'}, "The install path must be provided by the caller.")
            return {'CANCELLED'}

        wm = context.window_manager
        if getattr(wm, self._prop('running'), False) or self._timer is not None:
            self.report({'WARNING'}, "An installation is already running.")
            return {'CANCELLED'}
        if is_lock_acquired(get_install_lock_path(base_path)):
            self.report({'WARNING'}, "Another ExaCoreAi installation is already in progress.")
            return {'CANCELLED'}

        os.makedirs(base_path, exist_ok=True)

        # Stato UI garantito PRIMA di partire: se qualcosa fallisce qui
        # l'installazione non è ancora iniziata (niente processo zombie).
        self._ensure_wm_props()
        wm = context.window_manager
        setattr(wm, self._prop('running'), True)
        setattr(wm, self._prop('progress'), 0.0)
        setattr(wm, self._prop('msg'), "Starting installation...")

        self.orchestrator = Orchestrator(base_path)
        type(self)._active_orchestrator = self.orchestrator
        self.orchestrator.start_installation_async()
        self._indeterminate = False

        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)

        self.report({'INFO'}, f"Installation started in background at: {base_path}")
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC' and event.value == 'PRESS':
            if self.orchestrator:
                self.orchestrator.request_cancel()
            self._cleanup(context)
            self.report({'INFO'}, "Installation cancelled by user.")
            return {'CANCELLED'}

        if event.type == 'TIMER':
            if self.orchestrator:
                try:
                    while True:
                        item = self.orchestrator.message_queue.get_nowait()
                        status, message, progress = item[0], item[1], item[2]
                        detail = item[3] if len(item) > 3 else ""

                        wm = context.window_manager
                        # -1.0 = attività a tempo sconosciuto: barra indeterminata (oscillante)
                        self._indeterminate = progress < 0.0
                        setattr(wm, self._prop('msg'), message)
                        setattr(wm, self._prop('detail'), detail)
                        if not self._indeterminate:
                            setattr(wm, self._prop('progress'), float(progress) * 100.0)

                        if status == "FINISHED":
                            invalidate_status_cache()
                            self._cleanup(context)
                            self.report({'INFO'}, message)
                            return {'FINISHED'}

                        elif status == "ERROR":
                            self._cleanup(context)
                            self.report({'ERROR'}, message)
                            return {'CANCELLED'}

                        elif status == "CANCELLED":
                            self._cleanup(context)
                            self.report({'WARNING'}, message)
                            return {'CANCELLED'}

                except queue.Empty:
                    pass

            if getattr(self, "_indeterminate", False):
                # Animazione della barra indeterminata (il timer 0.1s pilota i redraw)
                wm = context.window_manager
                oscillation = 50.0 + 45.0 * math.sin(time.monotonic() * 3.0)
                setattr(wm, self._prop('progress'), oscillation)

            if context.area:
                context.area.tag_redraw()

        return {'PASS_THROUGH'}

    @staticmethod
    def _remove_path(path):
        if not path or not os.path.exists(path):
            return
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except OSError:
                pass

    def _uninstall(self, context):
        if self.confirm == 'NO':
            self._cleanup_wm_props(context)
            self.report({'INFO'}, "Uninstallation cancelled by user.")
            return {'CANCELLED'}

        base_path = os.path.abspath(os.path.expanduser(self.install_path.strip()))
        if not base_path:
            self._cleanup_wm_props(context)
            self.report({'ERROR'}, "Install path is missing.")
            return {'CANCELLED'}

        config = load_service_config()
        target_folder_name = config.get("target_folder_name", "ExaCoreAi")
        target_dir = get_core_dir(base_path, target_folder_name)
        local_config_path = get_local_config_path(base_path, target_folder_name)
        lock_path = get_install_lock_path(base_path, target_folder_name)

        if is_lock_acquired(lock_path):
            self.report({'WARNING'}, "An ExaCoreAi installation is in progress.")
            self._cleanup_wm_props(context)
            return {'CANCELLED'}

        if not os.path.exists(target_dir):
            invalidate_status_cache()
            self._cleanup_wm_props(context)
            return {'FINISHED'}

        op_prefix = get_op_prefix()
        if not op_prefix:
            from . import get_registered_prefix
            op_prefix = get_registered_prefix()

        remove_all = False
        removed_profiles = []
        try:
            if not os.path.isfile(local_config_path):
                remove_all = True
            else:
                with file_lock(lock_path):
                    config_data = _read_json(local_config_path)
                    consumers = dict(config_data.get("consumers", {}) or {})
                    consumers.pop(op_prefix, None)

                    referenced_runtimes = set()
                    referenced_assets = set()
                    for entry in consumers.values():
                        if isinstance(entry, dict):
                            referenced_runtimes.update(entry.get("runtimes", []) or [])
                            referenced_assets.update(entry.get("assets", []) or [])

                    runtimes = dict(config_data.get("runtimes", {}) or {})
                    for profile_id in list(runtimes.keys()):
                        if profile_id in referenced_runtimes:
                            continue
                        runtimes.pop(profile_id, None)
                        removed_profiles.append(profile_id)

                    assets = dict(config_data.get("assets", {}) or {})
                    removed_assets = []
                    for asset_key in list(assets.keys()):
                        if asset_key in referenced_assets:
                            continue
                        entry = assets.pop(asset_key, None)
                        removed_assets.append(entry)

                    config_data["consumers"] = consumers
                    config_data["runtimes"] = runtimes
                    config_data["assets"] = assets
                    if not consumers and not runtimes and not assets:
                        remove_all = True
                    else:
                        _atomic_write_json(local_config_path, config_data)
            # Chiude i processi isolati dei runtime da rimuovere PRIMA di cancellare i file
            if remove_all:
                try:
                    close_all_bridges()
                except Exception:
                    pass
            else:
                for profile_id in removed_profiles:
                    try:
                        close_bridge(profile_id)
                    except Exception:
                        pass
            for profile_id in removed_profiles:
                self._remove_path(get_runtime_dir(profile_id, base_path, target_folder_name))
                self._remove_path(os.path.join(target_dir, "cache", profile_id))
            for entry in removed_assets:
                if isinstance(entry, dict):
                    self._remove_path(entry.get("path"))
            if remove_all:
                shutil.rmtree(target_dir, ignore_errors=True)
            self.report({'INFO'}, "ExaCoreAi engine removed successfully.")
        except Exception as error:
            self.report({'ERROR'}, f"Failed to remove folder: {error}")
            invalidate_status_cache()
            self._cleanup_wm_props(context)
            return {'CANCELLED'}

        invalidate_status_cache()
        self._cleanup_wm_props(context)
        return {'FINISHED'}