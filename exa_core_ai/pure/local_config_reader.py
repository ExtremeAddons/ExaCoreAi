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

_TREE_DESC = "LocalConfigReader: lettore puro di local_config.json schema_version 1 (runtime profiles, asset versionati, consumer per addon)."

import json
import os

from .paths import load_service_config


class LocalConfigReader:
    """
    Legge il file local_config.json e restituisce in modo sicuro i percorsi
    dei runtime, degli asset e dei modelli installati sul disco locale.
    """

    SCHEMA_VERSION = 1

    def __init__(self, config_path=None):
        self._explicit_path = os.path.abspath(config_path) if config_path else None

    @property
    def config_path(self) -> str:
        if self._explicit_path is not None:
            return self._explicit_path
        from .paths import get_local_config_path
        return get_local_config_path()

    def is_available(self) -> bool:
        try:
            return os.path.isfile(self.config_path)
        except RuntimeError:
            return False

    def _load_data(self) -> dict:
        if not self.is_available():
            raise FileNotFoundError(
                f"Configurazione locale non trovata in {self.config_path}. Eseguire prima l'installazione."
            )
        with open(self.config_path, "r", encoding="utf_8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}

    def get_install_path(self) -> str:
        data = self._load_data()
        install_path = data.get("install_path")
        if not install_path:
            return os.path.dirname(self.config_path)
        return install_path

    def get_bridge_in_path(self) -> str:
        data = self._load_data()
        bridge_path = data.get("bridge_in_path")
        if not bridge_path:
            raise KeyError("Chiave 'bridge_in_path' mancante nella configurazione locale.")
        return bridge_path

    def get_runtime_entry(self, runtime_name: str) -> dict:
        data = self._load_data()
        entry = (data.get("runtimes", {}) or {}).get(runtime_name)
        if isinstance(entry, dict):
            return entry
        return {}

    def get_runtime(self, runtime_name: str) -> str:
        data = self._load_data()
        runtimes = data.get("runtimes", {}) or {}
        entry = runtimes.get(runtime_name)
        if not entry:
            raise KeyError(f"Runtime '{runtime_name}' non trovato nella configurazione locale.")

        if isinstance(entry, dict):
            executable_path = entry.get("executable")
        else:
            executable_path = entry

        if not executable_path:
            raise KeyError(f"Runtime '{runtime_name}' non ha un eseguibile definito.")
        return executable_path

    def get_runtime_dependencies(self, runtime_name: str) -> list:
        data = self._load_data()
        runtimes = data.get("runtimes", {}) or {}
        entry = runtimes.get(runtime_name)
        if not entry:
            raise KeyError(f"Runtime '{runtime_name}' non trovato nella configurazione locale.")
        if isinstance(entry, dict):
            dependencies = entry.get("dependencies")
            if dependencies is not None:
                return list(dependencies)
            packages = entry.get("installed_packages") or {}
            return [f"{name}=={version}" for name, version in packages.items()]
        return []

    @staticmethod
    def _asset_entry_path(entry):
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            return entry.get("path")
        return None

    def get_asset(self, asset_name: str) -> str:
        data = self._load_data()
        assets = data.get("assets", {}) or {}
        if asset_name in assets:
            asset_path = self._asset_entry_path(assets[asset_name])
            if asset_path:
                return asset_path
        for key, entry in assets.items():
            if isinstance(entry, dict):
                if entry.get("name") == asset_name:
                    asset_path = entry.get("path")
                    if asset_path:
                        return asset_path
            elif key.split("@")[0] == asset_name:
                return entry
        raise KeyError(f"Asset '{asset_name}' non trovato nella configurazione locale.")

    def get_all_runtimes(self) -> dict:
        return self._load_data().get("runtimes", {}) or {}

    def get_all_assets(self) -> dict:
        return self._load_data().get("assets", {}) or {}

    # ------------------------------------------------------------------
    # Model Path Provider
    # ------------------------------------------------------------------

    @staticmethod
    def _declared_service_assets():
        """Asset dichiarati nel service_config.json dell'addon corrente, in ordine."""
        declared = []
        for asset in (load_service_config().get("assets") or []):
            if isinstance(asset, dict) and asset.get("name"):
                declared.append(asset)
        return declared

    def get_models(self, model_type: str = None, model_format: str = None) -> list:
        """Modelli installati per il tipo richiesto, filtrati sugli asset dichiarati dall'addon.

        Il tipo e il percorso sono letti dall'entry in local_config.json (chiave ``<name>@<version>``);
        sono restituiti solo gli asset dichiarati nel service_config.json dell'addon corrente.
        """
        data = self._load_data()
        assets = data.get("assets", {}) or {}

        type_filter = model_type.lower().strip() if model_type else None
        if type_filter == "all":
            type_filter = None

        format_filter = model_format.lower().strip() if model_format else None
        if format_filter == "all":
            format_filter = None

        results = []
        seen = set()
        for declared in self._declared_service_assets():
            name = declared.get("name")
            version = declared.get("version")
            key = f"{name}@{version}"
            entry = assets.get(key)
            if entry is None:
                # Compatibilita: eventuale entry indicizzata per nome
                entry = assets.get(name)
            path = self._asset_entry_path(entry)
            if not path:
                continue

            asset_type = declared.get("type")
            if isinstance(entry, dict):
                asset_type = entry.get("type") or asset_type
                version = entry.get("version") or version
            current_type = str(asset_type or "").lower().strip()

            if type_filter is not None and current_type != type_filter:
                continue

            if format_filter is not None:
                ext = "." + format_filter
                if os.path.isdir(path):
                    try:
                        has_ext = any(
                            filename.lower().endswith(ext)
                            for filename in os.listdir(path)
                            if os.path.isfile(os.path.join(path, filename))
                        )
                    except OSError:
                        has_ext = False
                else:
                    has_ext = path.lower().endswith(ext)
                if not has_ext:
                    continue

            if key in seen:
                continue
            seen.add(key)
            results.append({
                "name": name,
                "path": path,
                "type": asset_type,
                "version": version,
            })

        return results
