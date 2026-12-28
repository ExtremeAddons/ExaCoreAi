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

from .installation_validator import (
    ServiceValidator,
    compute_deps_hash,
    get_desired_signature,
)
from ..file_lock import file_lock
from ..paths import get_op_prefix, load_service_config


SCHEMA_VERSION = 1


def _atomic_write_json(path, data):
    """Scrive JSON in modo atomico (.tmp + flush + os.replace)."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp_path = path + '.tmp'
    with open(tmp_path, 'w', encoding='utf_8') as file:
        json.dump(data, file, indent=4)
        file.flush()
        try:
            os.fsync(file.fileno())
        except OSError:
            pass
    os.replace(tmp_path, path)


def _read_json(path):
    try:
        with open(path, 'r', encoding='utf_8') as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class LocalConfigWriter:
    """
    Writes the final local configuration file after a successful installation.
    Records runtime profiles, versioned asset revisions and per-addon consumers.
    """

    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(self, plan):
        self.plan = plan

    def write_config(self):
        """Build and persist local_config.json atomically under OS lock."""
        global_target_dir = os.path.abspath(self.plan.get("global_target_dir"))

        resolved_dependencies_map = self.plan.get("resolved_dependencies", {}) or {}
        installed_packages_map = self.plan.get("installed_packages", {}) or {}
        existing = _read_json(os.path.join(global_target_dir, "local_config.json"))
        old_runtimes = existing.get("runtimes", {}) or {}
        old_assets = existing.get("assets", {}) or {}

        config_data = {
            "schema_version": SCHEMA_VERSION,
            "install_path": global_target_dir,
            "runtimes": {},
            "assets": {},
            "consumers": {},
        }

        for job in self.plan.get("jobs", []) or []:
            job_type = job.get("type")
            name = job.get("name")
            target_path = job.get("target_path")
            if not name or not target_path:
                continue

            if job_type == "runtime":
                old_entry = old_runtimes.get(name) if isinstance(old_runtimes.get(name), dict) else {}
                executable = job.get("executable")
                if executable:
                    executable_abs = executable if os.path.isabs(executable) else os.path.abspath(
                        os.path.join(target_path, executable)
                    )
                else:
                    executable_abs = old_entry.get("executable", "")
                if not executable_abs:
                    continue

                if job.get("skip_dependencies"):
                    dependencies = old_entry.get("dependencies") or job.get("dependencies", [])
                    installed_packages = old_entry.get("installed_packages") or installed_packages_map.get(name, {})
                    deps_hash = old_entry.get("deps_hash") or job.get("deps_hash") or compute_deps_hash(dependencies)
                else:
                    dependencies = resolved_dependencies_map.get(name) or job.get("dependencies", [])
                    installed_packages = installed_packages_map.get(name) or old_entry.get("installed_packages", {})
                    deps_hash = job.get("deps_hash") or compute_deps_hash(job.get("dependencies", []))

                config_data["runtimes"][name] = {
                    "engine": job.get("engine", "python"),
                    "version": job.get("version"),
                    "executable": executable_abs,
                    "deps_hash": deps_hash,
                    "dependencies": list(dependencies or []),
                    "installed_packages": dict(installed_packages or {}),
                }

            elif job_type == "asset":
                required_files = job.get("required_files", []) or []
                if not ServiceValidator.asset_files_present(target_path, required_files):
                    continue
                asset_key = f"{name}@{job.get('version')}"
                old_entry = old_assets.get(asset_key) if isinstance(old_assets.get(asset_key), dict) else {}
                signature = get_desired_signature(job) or old_entry.get("signature")
                config_data["assets"][asset_key] = {
                    "name": name,
                    "version": job.get("version"),
                    "type": job.get("asset_type") or old_entry.get("type"),
                    "path": os.path.abspath(target_path),
                    "signature": signature,
                    "files": ServiceValidator.collect_required_file_sizes(target_path, required_files),
                }

        config_data = self._merge_existing_on_disk(
            global_target_dir, config_data, existing=existing
        )

        op_prefix = self.plan.get("op_prefix") or get_op_prefix()
        if op_prefix:
            service_config = load_service_config()
            declared_runtimes = list((service_config.get("runtimes") or {}).keys())
            declared_assets = [
                f"{asset.get('name')}@{asset.get('version')}"
                for asset in (service_config.get("assets") or [])
                if isinstance(asset, dict) and asset.get("name")
            ]
            consumers = config_data.setdefault("consumers", {})
            consumers[op_prefix] = {
                "runtimes": declared_runtimes,
                "assets": declared_assets,
            }

        config_path = os.path.join(global_target_dir, "local_config.json")
        lock_path = os.path.join(global_target_dir, ".install.lock")
        os.makedirs(global_target_dir, exist_ok=True)
        with file_lock(lock_path):
            _atomic_write_json(config_path, config_data)
        return config_data

    @staticmethod
    def _entry_path(entry):
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            return entry.get("executable") or entry.get("path")
        return None

    @staticmethod
    def _asset_entry_valid(entry, required_files):
        if not isinstance(entry, dict):
            return False
        path = entry.get("path")
        if not path or not os.path.exists(path):
            return False
        if required_files is not None:
            return ServiceValidator.asset_files_present(path, required_files)
        if os.path.isdir(path):
            try:
                return len(os.listdir(path)) > 0
            except OSError:
                return False
        return True

    def _merge_existing_on_disk(self, global_target_dir, config_data, existing=None):
        """Idempotent reconciliation with existing local_config.json and actual disk state.

        - preserves runtime profiles and asset revisions that still exist on disk and are
          not part of the current plan (they may belong to other addons or other revisions);
        - registers service_config assets present on disk but never written;
        - preserves consumers of all other addons;
        - second run over the same state = zero diff.
        """
        service_config = load_service_config()
        service_assets = service_config.get("assets", [])
        if not isinstance(service_assets, list):
            service_assets = []
        required_by_name = {}
        for asset in service_assets:
            if isinstance(asset, dict) and asset.get("name"):
                required_by_name[f"{asset.get('name')}@{asset.get('version')}"] = asset.get("required_files", [])

        if existing is None:
            existing = _read_json(os.path.join(global_target_dir, "local_config.json"))

        # Runtimes: preserva i profili esistenti ancora validi, poi sovrascrive col piano.
        merged_runtimes = {}
        for name, entry in (existing.get("runtimes", {}) or {}).items():
            if not isinstance(entry, dict):
                continue
            path = self._entry_path(entry)
            if not path or not os.path.exists(path):
                continue
            merged_runtimes[name] = entry
        for name, entry in (config_data.get("runtimes", {}) or {}).items():
            path = self._entry_path(entry)
            if not path or not os.path.exists(path):
                continue
            merged_runtimes[name] = entry
        config_data["runtimes"] = merged_runtimes

        # Assets: chiavi immutabili <name>@<version>.
        merged_assets = {}
        for key, entry in (existing.get("assets", {}) or {}).items():
            required_files = required_by_name.get(key)
            if not self._asset_entry_valid(entry, required_files):
                continue
            merged_assets[key] = entry
        for key, entry in (config_data.get("assets", {}) or {}).items():
            if not self._asset_entry_valid(entry, required_by_name.get(key)):
                continue
            merged_assets[key] = entry

        # Asset dichiarati in service_config presenti su disco ma mai registrati.
        for asset in service_assets:
            if not isinstance(asset, dict) or not asset.get("name"):
                continue
            key = f"{asset.get('name')}@{asset.get('version')}"
            if key in merged_assets:
                continue
            subfolder = asset.get("target_subfolder", asset.get("name"))
            candidate = os.path.abspath(os.path.join(global_target_dir, subfolder))
            if not ServiceValidator.asset_files_present(candidate, asset.get("required_files", [])):
                continue
            merged_assets[key] = {
                "name": asset.get("name"),
                "version": asset.get("version"),
                "type": asset.get("type"),
                "path": candidate,
                "signature": None,
                "files": ServiceValidator.collect_required_file_sizes(
                    candidate, asset.get("required_files", [])
                ),
            }
        config_data["assets"] = merged_assets

        # Consumers: preserva quelli di altri addon.
        merged_consumers = {}
        for prefix, entry in (existing.get("consumers", {}) or {}).items():
            if isinstance(entry, dict):
                merged_consumers[prefix] = entry
        for prefix, entry in (config_data.get("consumers", {}) or {}).items():
            if isinstance(entry, dict):
                merged_consumers[prefix] = entry
        config_data["consumers"] = merged_consumers

        return config_data

    @staticmethod
    def resync_from_disk(global_target_dir, use_lock=True):
        """Rebuild local_config.json from the current state of disk without any download.

        Intended as self-repair after a failed installation: keeps existing valid entries
        and service_config assets present on disk. Idempotent.
        """
        global_target_dir = os.path.abspath(global_target_dir)
        config_path = os.path.join(global_target_dir, "local_config.json")
        lock_path = os.path.join(global_target_dir, ".install.lock")

        def _do():
            existing = _read_json(config_path)
            empty_config = {
                "schema_version": SCHEMA_VERSION,
                "install_path": global_target_dir,
                "runtimes": {},
                "assets": {},
                "consumers": {},
            }
            config_data = LocalConfigWriter(
                {"global_target_dir": global_target_dir, "jobs": []}
            )._merge_existing_on_disk(global_target_dir, empty_config, existing=existing)
            config_data["consumers"] = existing.get("consumers", {}) or {}
            os.makedirs(global_target_dir, exist_ok=True)
            _atomic_write_json(config_path, config_data)
            return config_data

        if not use_lock:
            return _do()
        with file_lock(lock_path):
            return _do()
