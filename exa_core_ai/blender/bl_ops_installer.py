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

import json
import math
import os
import queue
import shutil
import time

import bpy
from ..pure.installer.orchestrator import Orchestrator
from ..pure.py_bridge import close_all_bridges
from .bl_draw import Draw, invalidate_status_cache


class EXAAICORE_OT_installer(bpy.types.Operator):
    bl_idname = "exa.install_microservice"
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
        config_path = os.path.join(os.path.dirname(__file__), "../service_config.json")
        with open(config_path, "r", encoding="utf_8") as file:
            self._cached_config = json.load(file)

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

        Draw(extreme_addons_path=self.install_path).draw_requirement_files(layout, use_box=True)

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

        os.makedirs(base_path, exist_ok=True)

        # Stato UI garantito PRIMA di partire: se qualcosa fallisce qui
        # l'installazione non è ancora iniziata (niente processo zombie).
        self._ensure_wm_props()
        wm = context.window_manager
        setattr(wm, self._prop('running'), True)
        setattr(wm, self._prop('progress'), 0.0)
        setattr(wm, self._prop('msg'), "Starting installation...")

        self.orchestrator = Orchestrator(base_path)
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

        target_dir = os.path.join(base_path, "ExaCoreAi")

        if os.path.exists(target_dir):
            try:
                # Chiude il processo isolato PRIMA della rimozione (evita PermissionError su Windows)
                close_all_bridges()
                shutil.rmtree(target_dir)
                self.report({'INFO'}, "ExaCoreAi engine removed successfully.")
            except Exception as error:
                self.report({'ERROR'}, f"Failed to remove folder: {error}")
                invalidate_status_cache()
                self._cleanup_wm_props(context)
                return {'CANCELLED'}

        invalidate_status_cache()
        self._cleanup_wm_props(context)
        return {'FINISHED'}