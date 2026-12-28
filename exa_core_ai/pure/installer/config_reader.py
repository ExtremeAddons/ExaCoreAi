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
import urllib.request
import urllib.error

from .installation_validator import ServiceValidator
from .platform_detector import PlatformDetector


class ConfigReader:
    """
    Legge la configurazione e genera un piano di installazione universale ed estendibile.
    """
    def __init__(self, base_path):
        self.cancel_event = None
        self.base_path = base_path
        self.config_path = os.path.join(os.path.dirname(__file__), "../../service_config.json")
        self.local_config = self._read_local_config()
        self.manifest = self._fetch_remote_manifest(self.local_config.get("manifest_url"))

        self.os_name, self.arch_name = PlatformDetector.get_platform_keys()
        self.global_target_dir = os.path.join(
            self.base_path,
            self.local_config.get("target_folder_name", "ExaCoreAi")
        )
        self.installed_config = self._read_installed_config()


    def _read_local_config(self):
        with open(self.config_path, "r", encoding="utf_8") as file:
            return json.load(file)

    def _read_installed_config(self):
        """Legge local_config.json (stato installato) dalla cartella target, se esiste."""
        config_path = os.path.join(self.global_target_dir, "local_config.json")
        if not os.path.isfile(config_path):
            return {}
        try:
            with open(config_path, "r", encoding="utf_8") as file:
                data = json.load(file)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _fetch_remote_manifest(self, url):
        if not url:
            raise ValueError("Manca il manifest url nella configurazione")
        try:
            with urllib.request.urlopen(url) as response:
                return json.loads(response.read().decode("utf_8"))
        except urllib.error.URLError as error:
            raise RuntimeError(f"Errore nel download del manifest: {error}")

    def _resolve_resource(self, manifest_node, version):
        if not manifest_node:
            return {}
        if isinstance(manifest_node, dict) and ("url" in manifest_node or "parts" in manifest_node):
            return manifest_node

        target_node = manifest_node.get(version, {}) if version else manifest_node
        if not target_node:
            return {}

        if isinstance(target_node, dict) and ("url" in target_node or "parts" in target_node):
            return target_node

        try:
            return target_node[self.os_name][self.arch_name]
        except KeyError:
            pass
        try:
            return target_node["Universal"]["Universal"]
        except KeyError:
            pass
        try:
            return target_node["Universal"]
        except KeyError:
            return {}

    def get_installation_plan(self, force=False):
        """
        Restituisce il piano universale completo per il download e la gestione dei pacchetti.

        Con force=False (default) ogni job viene validato in locale (file richiesti, dimensioni
        registrate, firma remota) e marcato con i flag di delta:
        - pending=False / skip_download=True se gia installato e valido;
        - pending=True / skip_download=True se la sola parte mancante sono le dipendenze pip;
        - dependencies_to_install: solo le dipendenze effettivamente da installare.
        force=True forza il reinstall completo di tutte le unita.
        """
        plan = {
            "global_target_dir": self.global_target_dir,
            "jobs": []
        }

        installed_asset_state = self.installed_config.get("asset_state", {}) or {}

        local_runtimes = self.local_config.get("runtimes", {})
        manifest_runtimes = self.manifest.get("runtimes", {})

        for name, runtime in local_runtimes.items():
            version = runtime.get("version")
            subfolder = runtime.get("target_subfolder", name)

            engine_node = manifest_runtimes.get(name, {})
            versions_node = engine_node.get("versions", {})
            resource_info = self._resolve_resource(versions_node, version)

            job = {
                "type": "runtime",
                "name": name,
                "version": version,
                "download_url": resource_info.get("url"),
                "sha256": resource_info.get("sha256"),
                "executable": resource_info.get("executable"),
                "target_path": os.path.join(self.global_target_dir, subfolder),
                "package_manager": engine_node.get("package_manager"),
                "args": engine_node.get("args", []),
                "dependencies": runtime.get("dependencies", [])
            }

            runtime_complete = (not force) and ServiceValidator.is_runtime_complete(job)
            if runtime_complete:
                missing_dependencies = ServiceValidator.get_missing_dependencies(job)
                if missing_dependencies is None:
                    # Sonda non eseguibile: runtime considerato valido (evita riscarichi pesanti)
                    missing_dependencies = []
                job["skip_download"] = True
                job["dependencies_to_install"] = missing_dependencies
                job["skip_dependencies"] = not missing_dependencies
                job["pending"] = bool(missing_dependencies)
            else:
                job["skip_download"] = False
                job["dependencies_to_install"] = list(job["dependencies"])
                job["skip_dependencies"] = not job["dependencies_to_install"]
                job["pending"] = True

            plan["jobs"].append(job)

        local_assets = self.local_config.get("assets", [])
        manifest_assets = self.manifest.get("assets", {})

        for asset in local_assets:
            name = asset.get("name")
            version = asset.get("version")
            subfolder = asset.get("target_subfolder", name)

            asset_node = manifest_assets.get(name)
            resource_info = self._resolve_resource(asset_node, version)

            if not resource_info.get("url") and not resource_info.get("parts"):
                raise RuntimeError(
                    f"Asset '{name}' (versione {version}) non risolto nel manifest remoto: "
                    f"nessuna url o parti disponibili. Verificare che il manifest_url punti a un commit aggiornato."
                )

            job = {
                "type": "asset",
                "name": name,
                "version": version,
                "download_url": resource_info.get("url"),
                "sha256": resource_info.get("sha256"),
                "parts": resource_info.get("parts"),
                "required_files": asset.get("required_files", []),
                "target_path": os.path.join(self.global_target_dir, subfolder)
            }

            asset_complete = (not force) and ServiceValidator.is_asset_complete(
                job, installed_asset_state.get(name)
            )
            job["pending"] = not asset_complete
            job["skip_download"] = asset_complete

            plan["jobs"].append(job)

        return plan