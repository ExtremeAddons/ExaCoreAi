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

import json
import os


class LocalConfigWriter:
    """
    Writes the final local configuration file after a successful installation.
    Records runtime executables, their installed dependencies, and asset paths.
    """

    def __init__(self, plan):
        self.plan = plan

    def write_config(self):
        """
        Build and persist the local_config.json with absolute paths
        for runtimes (executable + dependencies) and assets.

        Uses the resolved dependency names recorded by DependencyManager when available,
        falling back to the original dependency list from the plan.
        """
        global_target_dir = os.path.abspath(self.plan.get("global_target_dir"))
        bridge_in_path = os.path.join(global_target_dir, "bridge_in.py")

        # Resolved dependencies map populated by DependencyManager during installation
        resolved_dependencies_map = self.plan.get("resolved_dependencies", {})

        config_data = {
            "install_path": global_target_dir,
            "bridge_in_path": bridge_in_path,
            "runtimes": {},
            "assets": {}
        }

        for job in self.plan.get("jobs", []):
            job_type = job.get("type")
            name = job.get("name")
            target_path = job.get("target_path")

            if not name or not target_path:
                continue

            if job_type == "runtime":
                executable = job.get("executable")
                # Prefer resolved dependencies (hardware-specific) over original list
                dependencies = resolved_dependencies_map.get(name, job.get("dependencies", []))

                runtime_entry = {}
                if executable:
                    runtime_entry["executable"] = os.path.abspath(
                        os.path.join(target_path, executable)
                    )
                if dependencies:
                    runtime_entry["dependencies"] = dependencies

                config_data["runtimes"][name] = runtime_entry

            elif job_type == "asset":
                config_data["assets"][name] = os.path.abspath(target_path)

        # Riconcilia con lo stato reale del disco: preserva le voci precedenti ancora valide
        # e registra gli asset già presenti ma mai registrati (es. installazione parziale).
        config_data = self._merge_existing_on_disk(global_target_dir, config_data)

        os.makedirs(global_target_dir, exist_ok=True)
        config_path = os.path.join(global_target_dir, "local_config.json")

        with open(config_path, "w", encoding="utf8") as f:
            json.dump(config_data, f, indent=4)

    def _merge_existing_on_disk(self, global_target_dir, config_data):
        """Idempotent reconciliation of the config with what actually exists on disk.

        - keeps previously registered runtimes/assets whose path still exists and that
          are not part of the current plan (e.g. installed by an older service_config);
        - registers assets declared in service_config.json that exist on disk but were
          never written (e.g. after a failed pipeline run before this writer executed).

        Entries pointing to missing paths are dropped: the config never advertises
        resources that are not there. Second run over the same state = zero diff.
        """
        try:
            with open(os.path.join(os.path.dirname(__file__), "../../service_config.json"), "r", encoding="utf_8") as file:
                service_assets = json.load(file).get("assets", [])
        except (OSError, ValueError):
            service_assets = []

        existing = {}
        try:
            with open(os.path.join(global_target_dir, "local_config.json"), "r", encoding="utf8") as file:
                existing = json.load(file) or {}
        except (OSError, ValueError):
            existing = {}

        for section in ("runtimes", "assets"):
            merged = {}
            new_entries = config_data.get(section, {}) or {}
            old_entries = existing.get(section, {}) or {}

            for name, entry in new_entries.items():
                path = entry if isinstance(entry, str) else (entry or {}).get("executable")
                if path and os.path.exists(path):
                    merged[name] = entry

            for name, entry in old_entries.items():
                if name in merged:
                    continue
                # I runtimes validi sono sempre dict {executable, dependencies}:
                # le stringhe qui sono asset filtrati dal merge precedente e vanno scartate.
                if section == "runtimes" and not isinstance(entry, dict):
                    continue
                path = entry if isinstance(entry, str) else (entry or {}).get("executable")
                if path and os.path.exists(path):
                    merged[name] = entry

            # Solo per la sezione assets: gli asset di service_config presenti su disco ma mai registrati.
            # (Mai in "runtimes": qui le voci sono dict executable/dependencies, non path stringa.)
            if section == "assets":
                for asset in service_assets:
                    name = asset.get("name")
                    subfolder = asset.get("target_subfolder", name)
                    if not name or not subfolder or name in merged:
                        continue
                    candidate = os.path.abspath(os.path.join(global_target_dir, subfolder))
                    if os.path.exists(candidate):
                        merged[name] = candidate

            config_data[section] = merged

        return config_data

    @staticmethod
    def resync_from_disk(global_target_dir):
        """Rebuild local_config.json from the current state of disk without any download.

        Intended as self-repair after a failed installation: same reconciliation as
        write_config(), but starting from an empty plan (only existing + service_config
        assets that are present on disk survive). Idempotent.
        """
        global_target_dir = os.path.abspath(global_target_dir)
        config_data = LocalConfigWriter({"global_target_dir": global_target_dir, "jobs": []}) \
            ._merge_existing_on_disk(global_target_dir, {"runtimes": {}, "assets": {}})

        os.makedirs(global_target_dir, exist_ok=True)
        with open(os.path.join(global_target_dir, "local_config.json"), "w", encoding="utf8") as f:
            json.dump(config_data, f, indent=4)
        return config_data