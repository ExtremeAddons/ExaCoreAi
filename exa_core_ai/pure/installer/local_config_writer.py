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
import re

from .installation_validator import ServiceValidator, get_desired_signature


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
            "assets": {},
            "asset_state": {}
        }

        for job in self.plan.get("jobs", []):
            job_type = job.get("type")
            name = job.get("name")
            target_path = job.get("target_path")

            if not name or not target_path:
                continue

            if job_type == "runtime":
                executable = job.get("executable")
                runtime_entry = {}
                if executable:
                    runtime_entry["executable"] = os.path.abspath(
                        os.path.join(target_path, executable)
                    )
                # Prefer resolved dependencies (hardware-specific) over original list;
                # un runtime saltato (gia installato) non sovrascrive le dipendenze esistenti
                dependencies = resolved_dependencies_map.get(name)
                if dependencies is None and not job.get("skip_dependencies"):
                    dependencies = job.get("dependencies", [])
                if dependencies:
                    runtime_entry["dependencies"] = dependencies

                config_data["runtimes"][name] = runtime_entry

            elif job_type == "asset":
                # Registra solo asset completi: la sola cartella (es. archivio non estratto) non basta
                if not ServiceValidator.asset_files_present(target_path, job.get("required_files", [])):
                    continue
                config_data["assets"][name] = os.path.abspath(target_path)
                state_entry = self._build_asset_state(job)
                if state_entry:
                    config_data["asset_state"][name] = state_entry

        # Riconcilia con lo stato reale del disco: preserva le voci precedenti ancora valide
        # e registra gli asset già presenti ma mai registrati (es. installazione parziale).
        config_data = self._merge_existing_on_disk(global_target_dir, config_data)

        os.makedirs(global_target_dir, exist_ok=True)
        config_path = os.path.join(global_target_dir, "local_config.json")

        with open(config_path, "w", encoding="utf8") as f:
            json.dump(config_data, f, indent=4)

    @staticmethod
    def _build_asset_state(job):
        """Stato locale dell'asset: versione, firma remota e dimensioni dei file richiesti."""
        state_entry = {}
        version = job.get("version")
        if version:
            state_entry["version"] = version
        signature = get_desired_signature(job)
        if signature:
            state_entry["signature"] = signature
        sizes = ServiceValidator.collect_required_file_sizes(
            job.get("target_path"), job.get("required_files", [])
        )
        if sizes:
            state_entry["files"] = sizes
        return state_entry

    @staticmethod
    def _dependency_key(dependency):
        base_name = re.split(r'[=<>!~\[]', str(dependency).strip())[0].strip().lower()
        if base_name.startswith("onnxruntime"):
            return "onnxruntime"
        return base_name.replace("-", "_")

    @staticmethod
    def _merge_dependency_lists(old_dependencies, new_dependencies):
        """Unione delle dipendenze: le voci del nuovo piano prevalgono su quelle vecchie omonime."""
        merged = {}
        for dependency in list(old_dependencies or []):
            merged[LocalConfigWriter._dependency_key(dependency)] = dependency
        for dependency in list(new_dependencies or []):
            merged[LocalConfigWriter._dependency_key(dependency)] = dependency
        return list(merged.values())

    def _merge_runtime_entries(self, old_entry, new_entry):
        merged_entry = dict(new_entry)
        if not merged_entry.get("executable") and old_entry.get("executable"):
            merged_entry["executable"] = old_entry["executable"]
        merged_dependencies = self._merge_dependency_lists(
            old_entry.get("dependencies", []),
            new_entry.get("dependencies", []),
        )
        if merged_dependencies:
            merged_entry["dependencies"] = merged_dependencies
        return merged_entry

    def _merge_existing_on_disk(self, global_target_dir, config_data):
        """Idempotent reconciliation of the config with what actually exists on disk.

        - keeps previously registered runtimes/assets whose path still exists and that
          are not part of the current plan (e.g. installed by an older service_config);
        - registers assets declared in service_config.json that exist on disk but were
          never written (e.g. after a failed pipeline run before this writer executed);
        - merges runtime dependencies instead of overwriting them;
        - preserves asset_state entries for assets that are still valid on disk.

        Entries pointing to missing paths are dropped: the config never advertises
        resources that are not there. Second run over the same state = zero diff.
        """
        try:
            with open(os.path.join(os.path.dirname(__file__), "../../service_config.json"), "r", encoding="utf_8") as file:
                service_assets = json.load(file).get("assets", [])
        except (OSError, ValueError):
            service_assets = []
        if not isinstance(service_assets, list):
            service_assets = []

        required_by_name = {
            asset.get("name"): asset.get("required_files", [])
            for asset in service_assets
            if isinstance(asset, dict) and asset.get("name")
        }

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
                if not path or not os.path.exists(path):
                    continue
                if section == "runtimes" and isinstance(entry, dict) and isinstance(old_entries.get(name), dict):
                    entry = self._merge_runtime_entries(old_entries[name], entry)
                merged[name] = entry

            for name, entry in old_entries.items():
                if name in merged:
                    continue
                # I runtimes validi sono sempre dict {executable, dependencies}:
                # le stringhe qui sono asset filtrati dal merge precedente e vanno scartate.
                if section == "runtimes" and not isinstance(entry, dict):
                    continue
                path = entry if isinstance(entry, str) else (entry or {}).get("executable")
                if not path or not os.path.exists(path):
                    continue
                if section == "assets":
                    required_files = required_by_name.get(name)
                    if required_files is not None and not ServiceValidator.asset_files_present(path, required_files):
                        continue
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
                    if ServiceValidator.asset_files_present(candidate, asset.get("required_files", [])):
                        merged[name] = candidate

            config_data[section] = merged

        # Preserva lo stato registrato per gli asset ancora validi che il piano non ha riscritto
        merged_assets = config_data.get("assets", {}) or {}
        merged_state = {}
        new_state = config_data.get("asset_state", {}) or {}
        old_state = existing.get("asset_state", {}) or {}
        for name, entry in new_state.items():
            if name in merged_assets:
                merged_state[name] = entry
        for name, entry in old_state.items():
            if name in merged_state or name not in merged_assets:
                continue
            merged_state[name] = entry
        config_data["asset_state"] = merged_state

        return config_data

    @staticmethod
    def resync_from_disk(global_target_dir):
        """Rebuild local_config.json from the current state of disk without any download.

        Intended as self-repair after a failed installation: same reconciliation as
        write_config(), but starting from an empty plan (only existing + service_config
        assets that are present on disk survive). Idempotent.
        """
        global_target_dir = os.path.abspath(global_target_dir)
        empty_config = {
            "install_path": global_target_dir,
            "bridge_in_path": os.path.join(global_target_dir, "bridge_in.py"),
            "runtimes": {},
            "assets": {},
            "asset_state": {},
        }
        config_data = LocalConfigWriter({"global_target_dir": global_target_dir, "jobs": []}) \
            ._merge_existing_on_disk(global_target_dir, empty_config)

        os.makedirs(global_target_dir, exist_ok=True)
        with open(os.path.join(global_target_dir, "local_config.json"), "w", encoding="utf8") as f:
            json.dump(config_data, f, indent=4)
        return config_data