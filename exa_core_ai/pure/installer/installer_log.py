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

_TREE_DESC = "installer_log: log persistente delle fasi di installazione ExaCoreAi con rotazione semplice."

"""Persistent installer log (pure Python, zero bpy).

Every phase (manifest, download, extraction, pip, orchestrator) writes here
so failures can be diagnosed even after the transient Blender report vanished.
"""

import os
import threading
import time

from ..paths import get_core_dir, get_op_prefix, load_service_config


class InstallerLog:
    """Thread-safe append-only installer log with simple size-based rotation."""

    def __init__(self, logs_dir, op_prefix=None, max_bytes=5 * 1024 * 1024):
        self.logs_dir = logs_dir
        prefix = op_prefix or get_op_prefix() or "exa"
        self.path = os.path.join(logs_dir, "installer_{}.log".format(prefix))
        self._max_bytes = int(max_bytes)
        self._lock = threading.Lock()

    @classmethod
    def for_base_path(cls, base_path, op_prefix=None):
        """Build a log pointing to <base>/<target_folder>/logs."""
        target_folder = load_service_config().get("target_folder_name", "ExaCoreAi")
        core_dir = get_core_dir(base_path, target_folder)
        return cls(os.path.join(core_dir, "logs"), op_prefix)

    @classmethod
    def for_target_dir(cls, target_dir, op_prefix=None):
        """Build a log pointing to <target_dir>/logs."""
        return cls(os.path.join(target_dir, "logs"), op_prefix)

    def write(self, message, level="INFO"):
        """Append one or more lines to the log; never raises."""
        try:
            os.makedirs(self.logs_dir, exist_ok=True)
            with self._lock:
                self._rotate_if_needed()
                stamp = time.strftime("%Y-%m-%d %H:%M:%S")
                with open(self.path, "a", encoding="utf-8") as log_file:
                    lines = str(message).splitlines() or [""]
                    for line in lines:
                        log_file.write("{} [{}] {}\n".format(stamp, level, line))
        except OSError:
            pass

    def _rotate_if_needed(self):
        try:
            if os.path.exists(self.path) and os.path.getsize(self.path) > self._max_bytes:
                os.replace(self.path, self.path + ".1")
        except OSError:
            pass
