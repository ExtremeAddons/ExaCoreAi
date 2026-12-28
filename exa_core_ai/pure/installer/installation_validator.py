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
import subprocess

from .dependency_registry import DependencyRegistry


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
        # If the passed path is a file (e.g. local_config.json), use it directly as config source.
        # Otherwise treat it as a base directory and default to service_config.json.
        if os.path.isfile(base_path):
            self.config_path = base_path
        else:
            self.config_path = os.path.join(os.path.dirname(__file__), "../../service_config.json")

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
    def is_runtime_complete(job):
        """True se la cartella runtime e il suo eseguibile esistono gia su disco."""
        return ServiceValidator.resolve_runtime_executable(job) is not None

    @staticmethod
    def get_missing_dependencies(job):
        """Dipendenze dichiarate nel job non importabili nel runtime di destinazione.

        Ritorna None quando la sonda non puo essere eseguita (stato sconosciuto):
        il chiamante deve considerare il runtime installato per non riscaricare GB inutilmente.
        """
        dependencies = list(job.get("dependencies", []) or [])
        if not dependencies:
            return []
        executable_path = ServiceValidator.resolve_runtime_executable(job)
        if not executable_path:
            return dependencies

        import_name_by_dep = {
            dep: DependencyRegistry.get_import_name(dep) for dep in dependencies
        }
        probe_names = sorted(set(import_name_by_dep.values()))
        probe_script = (
            "import importlib.util, sys\n"
            "missing = [n for n in sys.argv[1:] if importlib.util.find_spec(n) is None]\n"
            "sys.stdout.write('\\n'.join(missing))\n"
        )
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        try:
            result = subprocess.run(
                [executable_path, "-c", probe_script] + probe_names,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=20,
                env=env,
                cwd=os.path.expanduser("~"),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        missing_names = {line.strip() for line in result.stdout.splitlines() if line.strip()}
        return [dep for dep in dependencies if import_name_by_dep.get(dep) in missing_names]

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

    def is_installed(self) -> bool:
        """
        Checks the existence of all expected files and folders.
        Returns True if the installation is complete, False otherwise.
        """
        config = self._read_config()
        if not config:
            return False


        target_folder_name = config.get("target_folder_name", "ExaCoreAi")
        global_target_dir = os.path.join(self.base_path, target_folder_name)

        if not os.path.exists(global_target_dir):
            return False

        # 1. Check Runtimes
        runtimes = config.get("runtimes", {})
        for rt_name, runtime in runtimes.items():
            subfolder = runtime.get("target_subfolder", rt_name)
            runtime_path = os.path.normpath(os.path.join(global_target_dir, subfolder))

            if not os.path.exists(runtime_path) or not os.path.isdir(runtime_path):
                return False

            if os.name == "nt":
                executables = ["python.exe", "python"]
            else:
                executables = ["bin/python3", "bin/python", "python3", "python"]

            executable_found = any(
                os.path.exists(os.path.join(runtime_path, exe)) for exe in executables
            )

            if not executable_found:
                return False

        # 2. Check Assets
        assets = config.get("assets", [])
        for asset in assets:
            subfolder = asset.get("target_subfolder", asset.get("name", ""))
            asset_path = os.path.normpath(os.path.join(global_target_dir, subfolder))

            if not os.path.exists(asset_path):
                return False

            if os.path.isdir(asset_path):
                required_files = asset.get("required_files", [])
                if required_files:
                    for filename in required_files:
                        if not os.path.isfile(os.path.join(asset_path, filename)):
                            return False
                elif len(os.listdir(asset_path)) == 0:
                    return False
            elif not os.path.isfile(asset_path):
                return False

        return True
