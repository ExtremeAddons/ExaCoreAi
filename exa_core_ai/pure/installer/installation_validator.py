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

import hashlib
import json
import os
import re
import subprocess

from .dependency_registry import DependencyRegistry
from ..paths import get_core_dir, get_local_config_path, get_service_config_path


def compute_deps_hash(dependencies):
    """Impronta deterministica della lista dipendenze dichiarate in service_config.json."""
    items = sorted(str(dep).strip() for dep in (dependencies or []) if str(dep).strip())
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def _parse_version(value):
    parts = [int(part) for part in re.split(r'[^0-9]+', str(value or '')) if part.isdigit()]
    return tuple(parts) or (0,)


def is_newer_version(candidate, baseline):
    """True se candidate e una revisione piu recente di baseline."""
    if not candidate or not baseline:
        return False
    return _parse_version(candidate) > _parse_version(baseline)


def normalize_sha256(expected_sha):
    """Ripulisce il digest del manifest (rimuove il prefisso opzionale "sha256:")."""
    if not expected_sha:
        return None
    value = str(expected_sha).strip()
    if value.lower().startswith("sha256:"):
        value = value[7:]
    return value.lower() or None


def get_desired_signature(job):
    """Impronta deterministica della risorsa remota dichiarata dal job.

    - file singolo: sha256 del manifest;
    - multipart: sha256 composito degli sha256 delle parti (o degli url se mancano gli hash);
    - fallback: hash dell'url di download.
    Serve a rilevare aggiornamenti remoti senza riscaricare l'asset.
    """
    sha = normalize_sha256(job.get("sha256"))
    if sha:
        return sha
    parts = job.get("parts") or []
    if parts:
        part_hashes = [normalize_sha256(part.get("sha256")) for part in parts]
        if all(part_hashes):
            joined = "|".join(part_hashes)
            return "parts:" + hashlib.sha256(joined.encode("utf-8")).hexdigest()
        part_urls = [part.get("url") or "" for part in parts]
        return "parts-url:" + hashlib.sha256("|".join(part_urls).encode("utf-8")).hexdigest()
    url = job.get("download_url")
    if url:
        return "url:" + hashlib.sha256(url.encode("utf-8")).hexdigest()
    return None


class ServiceValidator:
    """
    Checks if all runtimes and assets defined in service_config.json
    are correctly present on the local disk without requiring network connection.
    """

    def __init__(self, base_path):
        self.base_path = base_path
        self.config_path = get_service_config_path()

    def get_resource_lists(self) -> dict:
        """
        Estrae le liste pure dei nomi per runtime, dipendenze e asset.
        Ottimo per popolare l interfaccia grafica di Blender nel metodo draw.
        """
        config = self._read_config()
        runtimes = []
        dependencies = []
        assets = []

        # Handle both formats: dict with dependencies (current writer) or plain path string (legacy on-disk entries preserved by the merge)
        for rt_name, rt in config.get("runtimes", {}).items():
            if rt_name:
                runtimes.append(rt_name)

            if not isinstance(rt, dict):
                continue

            for dep in rt.get("dependencies", []):
                # Estrae solo il nome pulito della dipendenza rimuovendo la versione se presente
                clean_name = dep.split("==")[0].split(">=")[0].strip()
                if clean_name:
                    dependencies.append(clean_name)

        # Handle both formats: list of dicts (service_config) or dict name->path (local_config)
        assets_raw = config.get("assets", [])
        if isinstance(assets_raw, dict):
            for ast_name in assets_raw.keys():
                if ast_name:
                    assets.append(ast_name)
        else:
            for ast in assets_raw:
                ast_name = ast.get("name")
                if ast_name:
                    assets.append(ast_name)

        return {
            "runtimes": runtimes,
            "dependencies": dependencies,
            "assets": assets
        }

    def _read_config(self):
        if not os.path.exists(self.config_path):
            return {}
        try:
            with open(self.config_path, "r", encoding="utf_8") as file:
                return json.load(file)
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # Validazione per singola unita (piano delta: salta cio che e gia valido)
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_runtime_executable(job):
        target_path = job.get("target_path")
        if not target_path or not os.path.isdir(target_path):
            return None
        candidates = []
        manifest_executable = job.get("executable")
        if manifest_executable:
            candidates.append(manifest_executable)
        if os.name == "nt":
            candidates.extend(["python.exe", "python"])
        else:
            candidates.extend(["bin/python3", "bin/python", "python3", "python"])
        for exe in candidates:
            candidate = os.path.normpath(os.path.join(target_path, exe))
            if os.path.isfile(candidate):
                return candidate
        return None

    @staticmethod
    def is_runtime_complete(job, stored_entry=None):
        """True se il profilo runtime e completo: eseguibile, versione e deps_hash combaciano."""
        if ServiceValidator.resolve_runtime_executable(job) is None:
            return False
        if not isinstance(stored_entry, dict):
            return False
        if stored_entry.get("version") != job.get("version"):
            return False
        if stored_entry.get("deps_hash") != job.get("deps_hash"):
            return False
        return True

    @staticmethod
    def _probe_runtime(executable_path, dependencies):
        """Interroga il runtime isolato: importabilita e versione (importlib.metadata) per dipendenza."""
        if not executable_path or not dependencies:
            return {}
        payload = []
        for dep in dependencies:
            payload.append({
                "dep": str(dep),
                "import": DependencyRegistry.get_import_name(dep),
                "dists": DependencyRegistry.get_distribution_candidates(dep),
            })
        probe_script = (
            "import importlib.util, importlib.metadata, json, sys\n"
            "payload = json.loads(sys.argv[1])\n"
            "out = {}\n"
            "for item in payload:\n"
            "    imp = item.get('import') or ''\n"
            "    try:\n"
            "        importable = importlib.util.find_spec(imp) is not None if imp else True\n"
            "    except Exception:\n"
            "        importable = False\n"
            "    version = None\n"
            "    for dist in item.get('dists') or []:\n"
            "        try:\n"
            "            version = importlib.metadata.version(dist)\n"
            "            break\n"
            "        except Exception:\n"
            "            continue\n"
            "    out[item['dep']] = {'importable': importable, 'version': version}\n"
            "sys.stdout.write('__EXA_PROBE__' + json.dumps(out))\n"
        )
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        kwargs = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "timeout": 30,
            "env": env,
            "cwd": os.path.expanduser("~"),
        }
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if creationflags:
                kwargs["creationflags"] = creationflags
        try:
            result = subprocess.run(
                [executable_path, "-c", probe_script, json.dumps(payload)],
                **kwargs
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        marker = "__EXA_PROBE__"
        output = result.stdout or ""
        index = output.rfind(marker)
        if index < 0:
            return None
        try:
            data = json.loads(output[index + len(marker):])
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def probe_installed_packages(executable_path, dependencies):
        """Mappa {nome_pacchetto: versione} delle dipendenze effettivamente installate nel runtime."""
        dependencies = list(dependencies or [])
        if not executable_path or not dependencies:
            return {}
        probe = ServiceValidator._probe_runtime(executable_path, dependencies)
        if not probe:
            return {}
        installed = {}
        for dep in dependencies:
            info = probe.get(str(dep)) or {}
            version = info.get("version")
            if version:
                installed[DependencyRegistry.get_package_key(dep)] = str(version)
        return installed

    @staticmethod
    def get_missing_dependencies(job):
        """Dipendenze dichiarate nel job mancanti o con versione diversa dal pin esatto.

        Ritorna None quando la sonda non puo essere eseguita (stato sconosciuto):
        il chiamante deve considerare il runtime installato per non riscaricare GB inutilmente.
        """
        dependencies = list(job.get("dependencies", []) or [])
        if not dependencies:
            return []
        executable_path = ServiceValidator.resolve_runtime_executable(job)
        if not executable_path:
            return dependencies

        probe = ServiceValidator._probe_runtime(executable_path, dependencies)
        if probe is None:
            return None
        missing = []
        for dep in dependencies:
            info = probe.get(str(dep)) or {}
            importable = bool(info.get("importable"))
            version = info.get("version")
            pinned = DependencyRegistry.get_pinned_version(dep)
            if not importable:
                missing.append(dep)
            elif pinned is not None and str(version) != str(pinned):
                missing.append(dep)
        return missing

    @staticmethod
    def asset_files_present(asset_path, required_files=None):
        if not asset_path:
            return False
        if os.path.isdir(asset_path):
            required_files = list(required_files or [])
            if required_files:
                return all(
                    os.path.isfile(os.path.join(asset_path, filename))
                    for filename in required_files
                )
            try:
                return len(os.listdir(asset_path)) > 0
            except OSError:
                return False
        return os.path.isfile(asset_path)

    @staticmethod
    def collect_required_file_sizes(asset_path, required_files=None):
        """Mappa {nome_file: dimensione} dei file richiesti (o dei file di primo livello)."""
        sizes = {}
        if not asset_path:
            return sizes
        if os.path.isfile(asset_path):
            try:
                return {os.path.basename(asset_path): os.path.getsize(asset_path)}
            except OSError:
                return sizes
        if not os.path.isdir(asset_path):
            return sizes
        required_files = list(required_files or [])
        if not required_files:
            try:
                required_files = [
                    name for name in os.listdir(asset_path)
                    if os.path.isfile(os.path.join(asset_path, name))
                ]
            except OSError:
                return sizes
        for filename in required_files:
            file_path = os.path.join(asset_path, filename)
            try:
                if os.path.isfile(file_path):
                    sizes[filename] = os.path.getsize(file_path)
            except OSError:
                continue
        return sizes

    @staticmethod
    def get_asset_job_status(job, state_entry=None):
        """Stato locale di un asset: dizionario {complete, reason}.

        reason: 'installed' | 'missing' | 'missing_files' | 'outdated' | 'corrupted'.
        """
        target_path = job.get("target_path")
        required_files = job.get("required_files", []) or []
        if not target_path or not os.path.exists(target_path):
            return {"complete": False, "reason": "missing"}
        if not ServiceValidator.asset_files_present(target_path, required_files):
            return {"complete": False, "reason": "missing_files"}

        if state_entry:
            stored_version = state_entry.get("version")
            job_version = job.get("version")
            if stored_version and job_version and str(stored_version) != str(job_version):
                return {"complete": False, "reason": "outdated"}
            desired_signature = get_desired_signature(job)
            stored_signature = state_entry.get("signature")
            if desired_signature and stored_signature and desired_signature != stored_signature:
                return {"complete": False, "reason": "outdated"}
            stored_files = state_entry.get("files") or {}
            if os.path.isdir(target_path):
                files_to_check = required_files or list(stored_files.keys())
                for filename in files_to_check:
                    expected_size = stored_files.get(filename)
                    if expected_size is None:
                        continue
                    try:
                        if os.path.getsize(os.path.join(target_path, filename)) != expected_size:
                            return {"complete": False, "reason": "corrupted"}
                    except OSError:
                        return {"complete": False, "reason": "missing_files"}

        return {"complete": True, "reason": "installed"}

    @staticmethod
    def is_asset_complete(job, state_entry=None):
        return ServiceValidator.get_asset_job_status(job, state_entry)["complete"]

    @staticmethod
    def find_newer_installed_asset(installed_assets, asset_name, version, required_files=None):
        """Cerca una revisione piu recente dello stesso asset gia installata (evita downgrade)."""
        if not isinstance(installed_assets, dict) or not asset_name:
            return None, None
        for key, entry in installed_assets.items():
            if not isinstance(entry, dict):
                continue
            if entry.get("name") != asset_name:
                continue
            stored_version = entry.get("version")
            if not is_newer_version(stored_version, version):
                continue
            path = entry.get("path")
            if path and ServiceValidator.asset_files_present(path, required_files):
                return key, entry
        return None, None

    @staticmethod
    def build_asset_job(asset, global_target_dir):
        """Costruisce un job asset dalla dichiarazione service_config."""
        name = asset.get("name")
        version = asset.get("version")
        subfolder = asset.get("target_subfolder", name)
        return {
            "type": "asset",
            "asset_type": asset.get("type"),
            "name": name,
            "version": version,
            "required_files": asset.get("required_files", []) or [],
            "target_path": os.path.normpath(os.path.join(global_target_dir, subfolder)),
        }

    def is_installed(self) -> bool:
        """Verifica solo il profilo runtime e gli asset dichiarati nel service_config dell'addon corrente."""
        config = self._read_config()
        if not config:
            return False

        target_folder_name = config.get("target_folder_name", "ExaCoreAi")
        global_target_dir = get_core_dir(self.base_path, target_folder_name)
        if not os.path.isdir(global_target_dir):
            return False

        local_config_path = get_local_config_path(self.base_path, target_folder_name)
        try:
            with open(local_config_path, "r", encoding="utf_8") as file:
                local_config = json.load(file)
        except (OSError, ValueError):
            return False
        if not isinstance(local_config, dict):
            return False

        installed_runtimes = local_config.get("runtimes", {}) or {}
        installed_assets = local_config.get("assets", {}) or {}

        for profile_id, runtime in config.get("runtimes", {}).items():
            if not isinstance(runtime, dict):
                continue
            stored = installed_runtimes.get(profile_id)
            subfolder = runtime.get("target_subfolder", f"runtimes/{profile_id}")
            dependencies = runtime.get("dependencies", []) or []
            job = {
                "type": "runtime",
                "name": profile_id,
                "version": runtime.get("version"),
                "dependencies": dependencies,
                "deps_hash": compute_deps_hash(dependencies),
                "target_path": os.path.normpath(os.path.join(global_target_dir, subfolder)),
                "executable": stored.get("executable") if isinstance(stored, dict) else None,
            }
            if not self.is_runtime_complete(job, stored if isinstance(stored, dict) else None):
                return False

        for asset in config.get("assets", []):
            if not isinstance(asset, dict) or not asset.get("name"):
                continue
            job = self.build_asset_job(asset, global_target_dir)
            key = f"{job['name']}@{job.get('version')}"
            stored = installed_assets.get(key)
            if isinstance(stored, dict) and stored.get("path"):
                job["target_path"] = stored.get("path")
                if self.get_asset_job_status(job, stored)["complete"]:
                    continue
            newer_key, _newer = self.find_newer_installed_asset(
                installed_assets, job["name"], job.get("version"), job.get("required_files")
            )
            if newer_key:
                continue
            return False

        return True
