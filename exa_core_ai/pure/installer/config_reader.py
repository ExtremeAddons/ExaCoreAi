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

import datetime
import json
import os

from .http_client import (
    DEFAULT_DNS_TIMEOUT,
    HttpClient,
    HttpStatusError,
    InstallerError,
    OperationCancelled,
    backoff_delay,
    raise_if_cancelled,
    sleep_with_cancel,
)
from .installation_validator import ServiceValidator, compute_deps_hash, get_desired_signature
from .local_config_writer import _atomic_write_json
from .platform_detector import PlatformDetector
from ..paths import (
    get_local_config_path,
    get_manifest_cache_path,
    get_op_prefix,
    get_service_config_path,
)

MANIFEST_FETCH_ATTEMPTS = 3
MANIFEST_CONNECT_TIMEOUT = 10.0
MANIFEST_READ_TIMEOUT = 15.0
MANIFEST_RETRY_BASE_DELAY = 1.0
MANIFEST_RETRY_MAX_DELAY = 10.0
RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


def _utc_now_label():
    """Return a short UTC timestamp used in logs and cached manifests."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class ConfigReader:
    """Reads configuration and builds the universal installation plan (zero bpy)."""

    def __init__(self, base_path, cancel_event=None, message_queue=None, log=None):
        self.cancel_event = cancel_event
        self.base_path = base_path
        self.message_queue = message_queue
        self.log = log
        self.warnings = []
        self.manifest_error = None
        self.manifest_http_status = None
        self.manifest_from_cache = False
        self.manifest_fetched_at = None

        self.config_path = get_service_config_path()
        self.local_config = self._read_local_config()
        self.target_folder_name = self.local_config.get("target_folder_name", "ExaCoreAi")
        self.global_target_dir = os.path.join(self.base_path, self.target_folder_name)
        self.manifest_cache_path = get_manifest_cache_path(self.base_path, self.target_folder_name)

        self.os_name, self.arch_name = PlatformDetector.get_platform_keys()
        self.installed_config = self._read_installed_config()
        self.op_prefix = get_op_prefix()

        self.manifest = self._fetch_remote_manifest(self.local_config.get("manifest_url"))

    def _log(self, message, level="INFO"):
        """Write a line to the shared installer log, if provided."""
        if self.log is not None:
            self.log.write("ConfigReader: {}".format(message), level)

    def _warn(self, message, log_level="WARNING"):
        """Record a user-visible warning, log it and show it in the installer UI."""
        self.warnings.append(message)
        self._log(message, log_level)
        if self.message_queue:
            self.message_queue.put(("RUNNING", message, -1.0))

    def _read_local_config(self):
        """Load the bundled service_config.json."""
        with open(self.config_path, "r", encoding="utf_8") as file:
            return json.load(file)

    def _read_installed_config(self):
        """Read local_config.json (installed state) from the target folder, if present."""
        config_path = get_local_config_path(self.base_path, self.target_folder_name)
        if not os.path.isfile(config_path):
            return {}
        try:
            with open(config_path, "r", encoding="utf_8") as file:
                data = json.load(file)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _load_manifest_cache(self):
        """Return the cached manifest entry dict, or None when missing/invalid."""
        try:
            with open(self.manifest_cache_path, "r", encoding="utf_8") as file:
                entry = json.load(file)
        except (OSError, ValueError):
            return None
        if not isinstance(entry, dict):
            return None
        if not isinstance(entry.get("manifest"), dict):
            return None
        return entry

    def _save_manifest_cache(self, url, manifest, etag, last_modified):
        """Persist the last valid manifest copy atomically for offline fallback."""
        payload = {
            "url": url,
            "etag": etag or "",
            "last_modified": last_modified or "",
            "fetched_at": _utc_now_label(),
            "manifest": manifest,
        }
        try:
            _atomic_write_json(self.manifest_cache_path, payload)
        except OSError as error:
            self._log("Impossibile salvare la copia locale del manifest: {}".format(error), "WARNING")

    def _fetch_remote_manifest(self, url):
        """Download the remote manifest with retries, conditional GET and offline cache."""
        if not url:
            raise ValueError("Manca il manifest url nella configurazione")

        cache_entry = self._load_manifest_cache()
        cache_matches_url = bool(cache_entry and cache_entry.get("url") == url)
        cached_manifest = cache_entry.get("manifest") if cache_matches_url else None
        cached_valid = cache_matches_url and isinstance(cached_manifest, dict)

        headers = {"Accept": "application/json"}
        if cached_valid and cache_entry.get("url") == url:
            if cache_entry.get("etag"):
                headers["If-None-Match"] = cache_entry["etag"]
            if cache_entry.get("last_modified"):
                headers["If-Modified-Since"] = cache_entry["last_modified"]

        client = HttpClient(
            cancel_event=self.cancel_event,
            connect_timeout=MANIFEST_CONNECT_TIMEOUT,
            read_timeout=MANIFEST_READ_TIMEOUT,
            dns_timeout=DEFAULT_DNS_TIMEOUT,
        )
        last_error = None
        try:
            for attempt in range(MANIFEST_FETCH_ATTEMPTS):
                raise_if_cancelled(self.cancel_event)
                if attempt > 0:
                    delay = backoff_delay(
                        attempt - 1, MANIFEST_RETRY_BASE_DELAY, MANIFEST_RETRY_MAX_DELAY
                    )
                    self._log(
                        "Retrying manifest download in {:.1f}s (attempt {}/{})".format(
                            delay, attempt + 1, MANIFEST_FETCH_ATTEMPTS
                        ),
                        "WARNING",
                    )
                    if self.message_queue:
                        self.message_queue.put((
                            "RUNNING",
                            "Update server unreachable, retrying in {:.0f}s...".format(delay),
                            -1.0,
                        ))
                    sleep_with_cancel(delay, self.cancel_event)
                try:
                    response = client.open(url, headers=headers, stream=False)
                    try:
                        status = response.status_code
                        if status == 304 and cached_valid:
                            self.manifest_from_cache = True
                            self.manifest_fetched_at = cache_entry.get("fetched_at")
                            self._log("Manifest not modified (HTTP 304); using cached copy.")
                            return cached_manifest
                        if status != 200:
                            raise HttpStatusError(url, status, "risposta inattesa")
                        payload = response.read_all()
                        etag = response.header("ETag", "") or ""
                        last_modified = response.header("Last-Modified", "") or ""
                    finally:
                        response.close()
                    try:
                        manifest = json.loads(payload.decode("utf_8"))
                    except (UnicodeDecodeError, ValueError) as error:
                        raise InstallerError(
                            "L'elenco aggiornamenti scaricato non è valido: {}".format(error),
                            category="manifest",
                        ) from error
                    if not isinstance(manifest, dict):
                        raise InstallerError(
                            "L'elenco aggiornamenti scaricato non è valido (formato inatteso).",
                            category="manifest",
                        )
                    self._save_manifest_cache(url, manifest, etag, last_modified)
                    self.manifest_from_cache = False
                    self.manifest_fetched_at = _utc_now_label()
                    self._log("Manifest downloaded from {}".format(url), "INFO")
                    return manifest
                except OperationCancelled:
                    raise
                except InstallerError as error:
                    last_error = error
                    if isinstance(error, HttpStatusError) and error.status_code not in RETRYABLE_HTTP_STATUS:
                        self._log(
                            "Manifest request failed with non retryable HTTP status {}.".format(
                                error.status_code
                            ),
                            "WARNING",
                        )
                        break
                    if attempt + 1 >= MANIFEST_FETCH_ATTEMPTS:
                        break
                    self._log(
                        "Manifest download failed (attempt {}/{}): {}".format(
                            attempt + 1, MANIFEST_FETCH_ATTEMPTS, error
                        ),
                        "WARNING",
                    )
        finally:
            client.close()

        self.manifest_error = str(last_error or "Errore sconosciuto durante il download dell'elenco aggiornamenti")
        self.manifest_http_status = getattr(last_error, "status_code", None)
        self._log("Manifest unavailable: {}".format(self.manifest_error), "ERROR")

        if cached_valid:
            self.manifest_from_cache = True
            self.manifest_fetched_at = cache_entry.get("fetched_at")
            if self.manifest_http_status:
                message = (
                    "Impossibile scaricare l'elenco aggiornamenti dal server (HTTP {}): "
                    "uso l'elenco salvato il {}.".format(self.manifest_http_status, self.manifest_fetched_at)
                )
            else:
                message = (
                    "Nessuna connessione a internet: uso l'elenco degli aggiornamenti "
                    "salvato il {}.".format(self.manifest_fetched_at)
                )
            self._warn(message)
            return cached_manifest

        return {}

    def _resolve_resource(self, manifest_node, version):
        """Resolve a runtime/asset node from the remote manifest to url/parts info."""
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

    def _missing_source_error(self, missing_names):
        """Build a clear, case-specific error when pending components have no URL."""
        names = ", ".join(str(name) for name in missing_names)
        if self.manifest_error:
            if self.manifest_http_status:
                return (
                    "Impossibile scaricare l'elenco aggiornamenti dal server (HTTP {}) e "
                    "nessuna copia locale è disponibile. Componenti mancanti: {}. "
                    "Riprova più tardi.".format(self.manifest_http_status, names)
                )
            return (
                "Nessuna connessione a internet e nessun elenco aggiornamenti salvato sul "
                "computer. Componenti mancanti: {}. Connettiti a internet e riprova.".format(names)
            )
        return (
            "Impossibile scaricare i componenti mancanti: nessun URL di download "
            "nell'elenco aggiornamenti per: {}.".format(names)
        )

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
            "op_prefix": self.op_prefix,
            "jobs": [],
            "manifest_from_cache": self.manifest_from_cache,
        }

        installed_runtimes = self.installed_config.get("runtimes", {}) or {}
        installed_assets = self.installed_config.get("assets", {}) or {}

        local_runtimes = self.local_config.get("runtimes", {})
        manifest_runtimes = self.manifest.get("runtimes", {}) or {}
        manifest_assets = self.manifest.get("assets", {}) or {}
        missing_without_source = []

        for name, runtime in local_runtimes.items():
            version = runtime.get("version")
            subfolder = runtime.get("target_subfolder", f"runtimes/{name}")
            engine = runtime.get("engine", name)
            dependencies = runtime.get("dependencies", []) or []

            engine_node = manifest_runtimes.get(engine, {})
            versions_node = engine_node.get("versions", {})
            resource_info = self._resolve_resource(versions_node, version) if self.manifest else {}

            job = {
                "type": "runtime",
                "name": name,
                "profile_id": name,
                "engine": engine,
                "version": version,
                "deps_hash": compute_deps_hash(dependencies),
                "download_url": resource_info.get("url"),
                "sha256": resource_info.get("sha256"),
                "executable": resource_info.get("executable"),
                "target_path": os.path.join(self.global_target_dir, subfolder),
                "package_manager": engine_node.get("package_manager") or "pip",
                "args": engine_node.get("args") or ["-m", "pip", "install"],
                "dependencies": dependencies
            }

            stored_runtime = installed_runtimes.get(name)
            runtime_complete = (not force) and ServiceValidator.is_runtime_complete(
                job, stored_runtime if isinstance(stored_runtime, dict) else None
            )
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
                if not resource_info.get("url"):
                    missing_without_source.append(name)
                job["skip_download"] = False
                job["dependencies_to_install"] = list(job["dependencies"])
                job["skip_dependencies"] = not job["dependencies_to_install"]
                job["pending"] = True

            plan["jobs"].append(job)

        local_assets = self.local_config.get("assets", [])

        for asset in local_assets:
            name = asset.get("name")
            version = asset.get("version")
            manifest_version = asset.get("manifest_version", version)
            subfolder = asset.get("target_subfolder", name)

            asset_node = manifest_assets.get(name)
            resource_info = self._resolve_resource(asset_node, manifest_version) if self.manifest else {}

            job = {
                "type": "asset",
                "asset_type": asset.get("type"),
                "name": name,
                "version": version,
                "manifest_version": manifest_version,
                "download_url": resource_info.get("url"),
                "sha256": resource_info.get("sha256"),
                "parts": resource_info.get("parts"),
                "required_files": asset.get("required_files", []),
                "target_path": os.path.join(self.global_target_dir, subfolder)
            }

            asset_key = f"{name}@{version}"
            stored_asset = installed_assets.get(asset_key)
            asset_complete = (not force) and ServiceValidator.is_asset_complete(
                job, stored_asset if isinstance(stored_asset, dict) else None
            )
            if not asset_complete:
                newer_key, _newer = ServiceValidator.find_newer_installed_asset(
                    installed_assets, name, version, job.get("required_files")
                )
                if newer_key:
                    # Newer immutable revision already present: never downgrade.
                    asset_complete = True
            if not asset_complete and not (resource_info.get("url") or resource_info.get("parts")):
                missing_without_source.append(name)
            job["pending"] = not asset_complete
            job["skip_download"] = asset_complete

            plan["jobs"].append(job)

        if missing_without_source:
            raise RuntimeError(self._missing_source_error(missing_without_source))

        if self.manifest_error and not missing_without_source:
            self._warn(
                "Nessuna connessione a internet: il controllo locale conferma che i "
                "componenti installati sono già aggiornati.",
                "INFO",
            )

        return plan