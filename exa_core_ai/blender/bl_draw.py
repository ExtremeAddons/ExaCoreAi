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


from ..pure.file_lock import is_lock_acquired
from ..pure.installer.installation_validator import ServiceValidator
from ..pure.paths import (
    get_core_dir,
    get_install_lock_path,
    get_local_config_path,
    get_service_config_path,
)
import os
import textwrap
import bpy


# Cache di stato: evita di interrogare il disco ad ogni redraw delle Preferenze
_status_cache = {}


def invalidate_status_cache():
    _status_cache.clear()


def _status_signature(extreme_addons_path):
    """Impronta dello stato su disco: local_config.json (mtime/size/ino) + esistenza ExaCoreAi."""
    try:
        local_config_path = get_local_config_path(extreme_addons_path)
        stat_result = os.stat(local_config_path)
        config_signature = (stat_result.st_mtime_ns, stat_result.st_size, stat_result.st_ino)
    except OSError:
        config_signature = None
    try:
        core_exists = os.path.isdir(get_core_dir(extreme_addons_path))
    except Exception:
        core_exists = False
    return (config_signature, core_exists)


class Draw:
    # Variabile di classe per mantenere lo stato del menu a tendina aperto/chiuso finché l'addon è attivo
    show_details_state = False

    def __init__(self, extreme_addons_path, op_prefix):
        """Initialize the Draw class with the extreme addons path and the addon operator prefix.

        :param extreme_addons_path: The path to the extreme addons directory.
        :param op_prefix: The operator prefix registered by the current addon (required).
        """
        if not op_prefix or not str(op_prefix).strip():
            raise ValueError("Draw requires op_prefix (non-empty).")

        self.op_prefix = str(op_prefix).strip()
        self.local_config_path = get_local_config_path(extreme_addons_path)
        self.service_config_path = get_service_config_path()
        self.extreme_addons_path = extreme_addons_path

        signature = _status_signature(extreme_addons_path)
        cached = _status_cache.get(extreme_addons_path)
        if cached is not None and cached[0] == signature:
            _, installation_ok, r_list = cached
        else:
            installation_ok = ServiceValidator(extreme_addons_path).is_installed()
            r_list = ServiceValidator(extreme_addons_path).get_resource_lists()
            _status_cache[extreme_addons_path] = (signature, installation_ok, r_list)

        self.installation_ok = installation_ok
        self.r_list = r_list
        try:
            self.install_locked = is_lock_acquired(get_install_lock_path(extreme_addons_path))
        except Exception:
            self.install_locked = False

    def draw_requirement_files(self, layout, context=None, use_box=False):
        """Disegna le risorse richieste con un menu a tendina sicuro e indipendente."""

        if context is not None:
            box = layout.box()
            row = box.row(align=True)

            # Usiamo un operatore o una proprieta di classe pulita per evitare il WindowManager globale
            icon = 'DISCLOSURE_TRI_DOWN' if Draw.show_details_state else 'DISCLOSURE_TRI_RIGHT'

            # Creiamo un pulsante toggle pulito per gestire l'espansione senza registrazioni dinamiche illegali
            op = row.operator(f'{self.op_prefix}.toggle_details', text="Installed Packages & Dependencies", icon=icon, emboss=False)

            if not Draw.show_details_state:
                return

            target_layout = box.column(align=True)
        else:
            target_layout = layout.box().column(align=True) if use_box else layout.column(align=True)

        target_layout.separator()

        if self.r_list.get("runtimes"):
            target_layout.label(text="Runtimes:", icon='FILE_SCRIPT')
            for runtime in self.r_list["runtimes"]:
                target_layout.label(text=f"  • {runtime}")
            target_layout.separator()

        if self.r_list.get("dependencies"):
            target_layout.label(text="Dependencies:", icon='PACKAGE')
            for dep in self.r_list["dependencies"]:
                target_layout.label(text=f"  • {dep}")
            target_layout.separator()

        if self.r_list.get("assets"):
            target_layout.label(text="Assets & AI Models:", icon='FILE_BACKUP')
            for asset in self.r_list["assets"]:
                target_layout.label(text=f"  • {asset}")

    def draw_exa_ai_core(self, context, layout):
        """Draws the AI Core interface with inline progress bar and collapsible details."""

        col = layout.column(align=True)
        from .icons.interfaceicons import get_icon
        col.label(text="Exa AI Core Engine", icon_value=get_icon('exa_logo'))
        col.separator()

        wm = context.window_manager
        is_installing = getattr(wm, f'{self.op_prefix}_exa_install_running', False)

        if is_installing:
            box_progress = col.box()
            box_progress.label(text="Installing Exa AI Core...", icon='PACKAGE')

            msg = getattr(wm, f'{self.op_prefix}_exa_install_msg', "")
            if msg:
                box_progress.label(text=msg, icon='INFO')

            if hasattr(wm, f'{self.op_prefix}_exa_install_progress'):
                indeterminate = getattr(wm, f'{self.op_prefix}_exa_install_indeterminate', False)
                progress_text = "Progress…" if indeterminate else "Progress"
                detail = getattr(wm, f'{self.op_prefix}_exa_install_detail', "")
                if detail:
                    # Blender 5.2 non espone nessun modo di allineare o espandere elementi
                    # in una riga (niente size_proportional): il contatore vive nel testo della barra.
                    progress_text = f"{progress_text} · {detail}"
                box_progress.prop(wm, f'{self.op_prefix}_exa_install_progress', text=progress_text, slider=True)

            col.separator()

        install_error = getattr(wm, f'{self.op_prefix}_exa_install_error', "")
        if install_error and not is_installing:
            box_error = col.box()
            box_error.alert = True
            box_error.label(text="Installation failed:", icon='ERROR')
            wrapped_lines = []
            for raw_line in str(install_error).splitlines() or [str(install_error)]:
                wrapped_lines.extend(textwrap.wrap(raw_line, width=70) or [""])
            for line in wrapped_lines[:8]:
                box_error.label(text=line)
            if len(wrapped_lines) > 8:
                box_error.label(text="...")
            dismiss_row = box_error.row(align=True)
            dismiss_row.operator(
                f'{self.op_prefix}.dismiss_install_error', text="OK", icon='CHECKMARK'
            )
            col.separator()

        service_ok = self.installation_ok
        if not service_ok:
            box = col.box()
            box.alert = True
            box.label(text="The Exa AI Core is not installed. Install it to enable advanced tools and AI features.",
                      icon='ERROR')
            self.draw_requirement_files(box, context=context)

        else:
            box = col.box()
            box.label(text="The Exa AI Core is installed and active.", icon='CHECKMARK')
            self.draw_requirement_files(box, context=context)

        col.separator()
        row = col.row(align=True)
        row.scale_y = 2
        row.enabled = (not is_installing) and (not self.install_locked)

        if service_ok:
            text = "Update / Repair Exa AI Core"
        else:
            text = "Install Exa AI Core"

        ops = row.operator(f'{self.op_prefix}.install_microservice', text=text, icon='DOWNLOAD')
        ops.install_path = self.extreme_addons_path
        ops.options = 'INSTALL'

        if service_ok:
            ops = row.operator(f'{self.op_prefix}.install_microservice', text="Uninstall Exa AI Core", icon='TRASH')
            ops.install_path = self.extreme_addons_path
            ops.options = 'UNINSTALL'


class EXAAICORE_OT_toggle_details(bpy.types.Operator):
    """Lightweight operator to toggle the details dropdown without touching global types."""
    bl_label = "Toggle Details"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        Draw.show_details_state = not Draw.show_details_state
        return {'FINISHED'}


class EXAAICORE_OT_dismiss_install_error(bpy.types.Operator):
    """Clear the persistent installer error shown in the preferences panel."""
    bl_label = "Dismiss Installer Error"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        from . import get_registered_prefix
        prop_name = f'{get_registered_prefix()}_exa_install_error'
        wm = context.window_manager
        if hasattr(wm, prop_name):
            setattr(wm, prop_name, "")
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}
