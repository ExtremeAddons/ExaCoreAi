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


import os
import re
import shutil
import tarfile
import uuid
import zipfile

from .http_client import OperationCancelled
from .installation_validator import ServiceValidator


class ResourceExtractor:
    """Extracts downloaded archives in a staging folder and promotes them atomically."""

    def __init__(self, plan, cancel_event=None, message_queue=None, log=None):
        self.plan = plan
        self.cancel_event = cancel_event
        self.message_queue = message_queue
        self.log = log

    def _log(self, message, level="INFO"):
        """Write a line to the shared installer log, if provided."""
        if self.log is not None:
            self.log.write("Extractor: {}".format(message), level)

    def _emit(self, message, progress=-1.0):
        """Publish an extraction progress message to the UI queue."""
        if self.message_queue:
            self.message_queue.put(("RUNNING", message, progress))

    def _check_cancel(self):
        """Raise OperationCancelled when the cancel event is set."""
        if self.cancel_event and self.cancel_event.is_set():
            raise OperationCancelled("Operation cancelled.")

    def execute_extractions(self):
        """Extract every job that was not already installed/valid."""
        jobs = self.plan.get("jobs", [])

        for job in jobs:
            self._check_cancel()
            if job.get("skip_download"):
                # Component already installed/valid: no extraction for this job
                continue
            self._extract_job(job)

    def _extract_job(self, job):
        """Extract one job archive into staging, verify it and promote it."""
        target_path = job.get("target_path")
        name = job.get("name") or "resource"
        if not target_path:
            return
        parent = os.path.dirname(os.path.abspath(target_path))
        safe_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(name))
        staging_dir = os.path.join(parent, f".staging_{safe_name}_{uuid.uuid4().hex[:8]}")
        os.makedirs(parent, exist_ok=True)
        os.makedirs(staging_dir, exist_ok=True)
        self._log("Extracting '{}' into staging folder.".format(name))
        try:
            archives = self._collect_archives(target_path)
            for archive_path in archives:
                self._check_cancel()
                self._process_file(archive_path, staging_dir, name)
            self._normalize_wrapper(staging_dir)
            staging_job = dict(job)
            staging_job["target_path"] = staging_dir
            self._verify_extracted(staging_job)
            self._promote_staging(staging_dir, target_path)
            self._log("Extraction completed for '{}'.".format(name))
        except OperationCancelled:
            if os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        except Exception as error:
            if os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            self._log("Extraction failed for '{}': {}".format(name, error), "ERROR")
            raise RuntimeError(f"Errore durante l estrazione della risorsa {name}: {error}")
        finally:
            if os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)

    @staticmethod
    def _collect_archives(target_path):
        """List archive files in target_path, ignoring temporary and partial files."""
        archives = []
        if os.path.isfile(target_path):
            if not target_path.endswith(".tmp") and not target_path.endswith(".part"):
                archives.append(target_path)
            return archives
        if not os.path.isdir(target_path):
            return archives
        for filename in sorted(os.listdir(target_path)):
            if filename.endswith(".tmp") or filename.endswith(".part"):
                continue
            file_path = os.path.join(target_path, filename)
            if os.path.isfile(file_path) and (tarfile.is_tarfile(file_path) or zipfile.is_zipfile(file_path)):
                archives.append(file_path)
        return archives

    @staticmethod
    def _is_within(base_dir, member_name):
        base = os.path.realpath(base_dir)
        candidate = os.path.realpath(os.path.join(base, member_name))
        return candidate == base or candidate.startswith(base + os.sep)

    def _validate_tar_members(self, archive, dest_dir):
        """Validate every tar member against path traversal and unsafe links."""
        for member in archive.getmembers():
            if not self._is_within(dest_dir, member.name):
                raise RuntimeError(f"Percorso non sicuro nell'archivio: {member.name}")
            if member.issym() or member.islnk():
                link_target = member.linkname
                if os.path.isabs(link_target):
                    raise RuntimeError(f"Link non sicuro nell'archivio: {member.name}")
                if member.issym():
                    resolved = os.path.join(os.path.dirname(member.name), link_target)
                else:
                    resolved = link_target
                if not self._is_within(dest_dir, resolved):
                    raise RuntimeError(f"Link non sicuro nell'archivio: {member.name}")

    def _extract_tar_members(self, archive, dest_dir, name):
        """Extract a tar archive member by member with progress and cancellation."""
        members = archive.getmembers()
        self._validate_tar_members(archive, dest_dir)
        total = len(members)
        for idx, member in enumerate(members):
            self._check_cancel()
            progress = (idx + 1) / total if total else 1.0
            self._emit("Extracting {} · file {}/{}".format(name, idx + 1, total), progress)
            try:
                archive.extract(member, dest_dir, filter='data')
            except TypeError:
                # Python < 3.12: manual validation above covers path traversal.
                archive.extract(member, dest_dir)

    def _validate_zip_members(self, archive, dest_dir):
        """Validate every zip member against path traversal."""
        for info in archive.infolist():
            if not self._is_within(dest_dir, info.filename):
                raise RuntimeError(f"Percorso non sicuro nell'archivio: {info.filename}")

    def _extract_zip_members(self, archive, dest_dir, name):
        """Extract a zip archive member by member with progress and cancellation."""
        infos = archive.infolist()
        self._validate_zip_members(archive, dest_dir)
        total = len(infos)
        for idx, info in enumerate(infos):
            self._check_cancel()
            progress = (idx + 1) / total if total else 1.0
            self._emit("Extracting {} · file {}/{}".format(name, idx + 1, total), progress)
            archive.extract(info, dest_dir)

    def _promote_staging(self, staging_dir, target_path):
        parent = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(parent, exist_ok=True)
        backup = None
        if os.path.exists(target_path):
            backup = f"{target_path}.old_{uuid.uuid4().hex[:8]}"
            os.replace(target_path, backup)
        try:
            os.replace(staging_dir, target_path)
        except Exception:
            if backup and not os.path.exists(target_path):
                try:
                    os.replace(backup, target_path)
                except OSError:
                    pass
            raise
        if backup and os.path.exists(backup):
            if os.path.isdir(backup):
                shutil.rmtree(backup, ignore_errors=True)
            else:
                try:
                    os.remove(backup)
                except OSError:
                    pass

    def _verify_extracted(self, job):
        """Controlla che l'estrazione abbia prodotto i file richiesti (asset) o l'eseguibile (runtime)."""
        target_path = job.get("target_path")
        job_type = job.get("type")
        if job_type == "asset":
            if not ServiceValidator.asset_files_present(target_path, job.get("required_files", [])):
                raise RuntimeError(
                    f"Estrazione incompleta per la risorsa {job.get('name')}: "
                    f"file richiesti mancanti in {target_path}"
                )
        elif job_type == "runtime":
            if ServiceValidator.resolve_runtime_executable(job) is None:
                raise RuntimeError(
                    f"Estrazione incompleta per il runtime {job.get('name')}: eseguibile non trovato in {target_path}"
                )

    def _normalize_wrapper(self, staging_dir):
        items = os.listdir(staging_dir)
        if len(items) != 1:
            return
        wrapper_path = os.path.join(staging_dir, items[0])
        if not os.path.isdir(wrapper_path):
            return
        for sub_item in os.listdir(wrapper_path):
            self._check_cancel()
            src_item = os.path.join(wrapper_path, sub_item)
            dst_item = os.path.join(staging_dir, sub_item)
            if os.path.exists(dst_item):
                if os.path.isdir(dst_item):
                    shutil.rmtree(dst_item)
                else:
                    os.remove(dst_item)
            shutil.move(src_item, dst_item)
        os.rmdir(wrapper_path)

    def _process_file(self, file_path, extract_dir, name):
        """Extract one archive file, then remove it after a successful extraction."""
        try:
            self._check_cancel()
            if file_path.endswith(".tmp") or file_path.endswith(".part"):
                return
            if tarfile.is_tarfile(file_path):
                with tarfile.open(file_path, "r:*") as archive:
                    self._extract_tar_members(archive, extract_dir, name)
                os.remove(file_path)
            elif zipfile.is_zipfile(file_path):
                with zipfile.ZipFile(file_path, "r") as archive:
                    self._extract_zip_members(archive, extract_dir, name)
                os.remove(file_path)
            else:
                return
            self._check_cancel()
        except OperationCancelled:
            raise
        except Exception as error:
            self._check_cancel()
            raise RuntimeError(f"Errore durante l estrazione della risorsa {name}: {error}")
