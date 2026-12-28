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
import os
import re
import threading
import time
from collections import deque

from ..size_format import speed_to_human
from .http_client import (
    DEFAULT_CHUNK_SIZE,
    DiskError,
    HttpStatusError,
    InstallerError,
    IntegrityError,
    NetworkError,
    OperationCancelled,
    HttpClient,
    backoff_delay,
    raise_if_cancelled,
    sleep_with_cancel,
)

DOWNLOAD_CHUNK_SIZE = DEFAULT_CHUNK_SIZE
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 10.0
DNS_TIMEOUT = 10.0
MAX_FILE_ATTEMPTS = 5
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 30.0
HEARTBEAT_INTERVAL = 0.75
RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


class _StatusHeartbeat(threading.Thread):
    """Daemon thread that keeps UI progress alive while the main thread is blocked."""

    def __init__(self, callback, interval=HEARTBEAT_INTERVAL):
        super().__init__(daemon=True)
        self._callback = callback
        self._interval = float(interval)
        self._stop_event = threading.Event()

    def run(self):
        """Publish status updates until stop() is requested."""
        while not self._stop_event.wait(self._interval):
            try:
                self._callback()
            except Exception:
                pass

    def stop(self):
        """Stop the heartbeat thread and wait for it to exit."""
        self._stop_event.set()
        self.join(timeout=1.0)


class ResourceDownloader:
    """Resumable, cancellable downloader for ExaCoreAi jobs (zero bpy)."""

    @staticmethod
    def _normalize_sha(expected_sha):
        """Normalize a manifest digest, stripping an optional 'sha256:' prefix."""
        if not expected_sha:
            return None
        value = str(expected_sha).strip()
        if value.lower().startswith("sha256:"):
            value = value[7:]
        return value.lower() or None

    def __init__(self, plan, cancel_event=None, message_queue=None, log=None):
        self.plan = plan
        self.cancel_event = cancel_event
        self.message_queue = message_queue
        self.log = log
        self._client = HttpClient(
            cancel_event=cancel_event,
            connect_timeout=CONNECT_TIMEOUT,
            read_timeout=READ_TIMEOUT,
            dns_timeout=DNS_TIMEOUT,
        )
        self._status_lock = threading.Lock()
        self._status_message = ""
        self._status_progress = -1.0
        self._status_detail = ""
        self._downloaded_bytes = 0
        self._speed_samples = deque()
        self._last_chunk_time = None
        self._last_emit_time = 0.0
        self._heartbeat = None

    def _log(self, message, level="INFO"):
        """Write a line to the shared installer log, if provided."""
        if self.log is not None:
            self.log.write(message, level)

    def _check_cancel(self):
        """Raise OperationCancelled when the cancel event is set."""
        raise_if_cancelled(self.cancel_event)

    def _reset_file_counters(self):
        """Reset per-file speed counters and the waiting clock."""
        now = time.monotonic()
        with self._status_lock:
            self._downloaded_bytes = 0
            self._speed_samples.clear()
            self._last_chunk_time = now

    def _accumulate_download(self, chunk_size):
        """Record a received chunk for the sliding-window speed calculation."""
        now = time.monotonic()
        with self._status_lock:
            self._downloaded_bytes += chunk_size
            self._speed_samples.append((now, self._downloaded_bytes))
            self._last_chunk_time = now
            while len(self._speed_samples) > 2 and (now - self._speed_samples[0][0]) > 2.0:
                self._speed_samples.popleft()

    def _current_speed_locked(self, now):
        """Return current bytes/second; requires _status_lock held."""
        last_time = self._last_chunk_time
        if last_time is None or (now - last_time) > 3.0:
            return 0.0
        if len(self._speed_samples) < 2:
            return 0.0
        first_time, first_bytes = self._speed_samples[0]
        last_sample_time, last_bytes = self._speed_samples[-1]
        elapsed = last_sample_time - first_time
        if elapsed <= 0:
            return 0.0
        return max(0.0, (last_bytes - first_bytes) / elapsed)

    def _build_detail_locked(self, now):
        """Return the UI detail string (speed, plus waiting time when stalled)."""
        detail = speed_to_human(self._current_speed_locked(now))
        last_time = self._last_chunk_time
        waiting = (now - last_time) if last_time is not None else 0.0
        if waiting >= 2.0:
            suffix = "waiting {}s".format(int(waiting))
            detail = suffix if not detail else "{} · {}".format(detail, suffix)
        return detail

    def _emit_status(self, force=False, min_interval=0.1):
        """Publish the current status to the UI queue (throttled unless forced)."""
        if not self.message_queue:
            return
        now = time.monotonic()
        with self._status_lock:
            message = self._status_message
            if not message:
                return
            if not force and (now - self._last_emit_time) < min_interval:
                return
            progress = self._status_progress
            detail = self._build_detail_locked(now)
            self._status_detail = detail
            self._last_emit_time = now
        self.message_queue.put(("RUNNING", message, progress, detail))

    def _emit_heartbeat(self):
        """Heartbeat callback: always publish even when no chunk arrived."""
        self._emit_status(force=True)

    def _begin_status(self, message, progress=-1.0):
        """Set a new status message and reset the per-file counters."""
        self._reset_file_counters()
        with self._status_lock:
            self._status_message = message
            self._status_progress = progress
            self._status_detail = ""
        self._emit_status(force=True)

    def _finish_status(self, message, progress=1.0):
        """Publish a completion message for the current job."""
        with self._status_lock:
            self._status_message = message
            self._status_progress = progress
            self._status_detail = ""
            self._last_chunk_time = time.monotonic()
        self._emit_status(force=True)

    @staticmethod
    def _content_length(response):
        """Return Content-Length as an int (0 when missing or invalid)."""
        raw = response.header("Content-Length")
        try:
            return max(0, int(raw)) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _parse_content_range(value):
        """Parse 'bytes start-end/total' returning (start, total or None)."""
        match = re.match(r"\s*bytes\s+(\d+)-(\d+)/(\d+|\*)", str(value or ""))
        if not match:
            return None, None
        start = int(match.group(1))
        total = None if match.group(3) == "*" else int(match.group(3))
        return start, total

    @staticmethod
    def _remove_file_quietly(path):
        """Delete a file ignoring missing-file and permission errors."""
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _hash_file(self, path, name):
        """Compute the SHA256 of an existing partial file, cancel aware."""
        hasher = hashlib.sha256()
        try:
            with open(path, "rb") as existing:
                while True:
                    self._check_cancel()
                    chunk = existing.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    hasher.update(chunk)
        except OSError as error:
            raise DiskError(f"Errore di lettura su disco per {name}: {error}") from error
        return hasher

    def _file_matches_sha(self, path, expected_sha):
        """Return True when path exists and matches the expected digest."""
        if not path or not os.path.isfile(path) or not expected_sha:
            return False
        try:
            hasher = self._hash_file(path, os.path.basename(path))
        except DiskError:
            return False
        return hasher.hexdigest() == expected_sha

    def _wait_before_retry(self, name, attempts, delay):
        """Sleep with backoff while keeping the UI informed and cancellable."""
        self._log(
            "Retrying {} in {:.1f}s (attempt {}/{})".format(name, delay, attempts + 1, MAX_FILE_ATTEMPTS),
            "WARNING",
        )
        message = "Retrying {} in {:.0f}s (attempt {}/{})".format(
            name, delay, attempts + 1, MAX_FILE_ATTEMPTS
        )
        with self._status_lock:
            self._status_message = message
            self._status_progress = -1.0
            self._status_detail = ""
            self._last_chunk_time = time.monotonic()
        self._emit_status(force=True)
        sleep_with_cancel(delay, self.cancel_event)

    def execute_downloads(self):
        """Run every pending download job sequentially with retries and resume."""
        global_dir = self.plan.get("global_target_dir")
        if global_dir and not os.path.exists(global_dir):
            os.makedirs(global_dir, exist_ok=True)

        jobs = [
            j for j in self.plan.get("jobs", [])
            if (j.get("download_url") or j.get("parts")) and not j.get("skip_download")
        ]
        total_jobs = len(jobs)

        if total_jobs == 0:
            return

        self._heartbeat = _StatusHeartbeat(self._emit_heartbeat)
        self._heartbeat.start()
        try:
            for index, job in enumerate(jobs):
                self._check_cancel()
                name = job.get("name")
                try:
                    self._execute_job(job, index + 1, total_jobs)
                except OperationCancelled:
                    raise
                except InstallerError as error:
                    message = "Download di '{}' non riuscito: {}".format(name, error)
                    self._log(message, "ERROR")
                    raise InstallerError(message, category=error.category) from error
        finally:
            if self._heartbeat is not None:
                self._heartbeat.stop()
                self._heartbeat = None
            self._client.close()

    def _execute_job(self, job, job_index, total_jobs):
        """Download a single plan job (single file or multipart archive)."""
        url = job.get("download_url")
        expected_sha = self._normalize_sha(job.get("sha256"))
        target_path = job.get("target_path")
        job_type = job.get("type")
        name = job.get("name")

        # Archive assets (or assets with required_files) download inside target_path and
        # let ResourceExtractor unpack them; everything else is a single destination file.
        url_lower = (url or "").lower()
        is_archive_asset = job_type == "asset" and (
            url_lower.endswith((".zip", ".tar.gz", ".tgz", ".tar.xz", ".tar"))
            or bool(job.get("required_files"))
        )
        if job_type == "asset" and not is_archive_asset:
            file_destination = target_path
            parent_dir = os.path.dirname(target_path)
        else:
            parent_dir = target_path
            file_destination = os.path.join(parent_dir, "{}.archive".format(name))

        try:
            if not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)
        except OSError as error:
            raise DiskError("Errore di creazione cartella {}: {}".format(parent_dir, error)) from error

        parts = job.get("parts")
        if parts:
            self._download_multipart(parts, target_path, name, job_index, total_jobs)
            return

        self._download_single(
            url,
            expected_sha,
            file_destination,
            name,
            "Downloading {} ({}/{})".format(name, job_index, total_jobs),
            "Downloaded {} ({}/{})".format(name, job_index, total_jobs),
            name,
        )

    def _download_single(self, url, expected_sha, destination, name, status_label, done_label, display_name):
        """Download url to destination with persistent .part resume and retries."""
        part_path = destination + ".part"
        attempts = 0
        while True:
            self._check_cancel()
            attempts += 1
            try:
                self._download_attempt(url, expected_sha, destination, part_path, name,
                                       status_label, done_label, display_name)
                return
            except OperationCancelled:
                raise
            except IntegrityError as error:
                self._remove_file_quietly(part_path)
                self._log("Integrity check failed for {}: {}".format(display_name, error), "WARNING")
                if attempts >= MAX_FILE_ATTEMPTS:
                    raise
                self._wait_before_retry(display_name, attempts, backoff_delay(attempts - 1, RETRY_BASE_DELAY, RETRY_MAX_DELAY))
            except HttpStatusError as error:
                self._log("HTTP error downloading {}: {}".format(display_name, error), "WARNING")
                if error.status_code not in RETRYABLE_HTTP_STATUS or attempts >= MAX_FILE_ATTEMPTS:
                    raise
                self._wait_before_retry(display_name, attempts, backoff_delay(attempts - 1, RETRY_BASE_DELAY, RETRY_MAX_DELAY))
            except NetworkError as error:
                self._log(
                    "Network error downloading {} (attempt {}/{}): {}".format(
                        display_name, attempts, MAX_FILE_ATTEMPTS, error
                    ),
                    "WARNING",
                )
                if attempts >= MAX_FILE_ATTEMPTS:
                    raise
                self._wait_before_retry(display_name, attempts, backoff_delay(attempts - 1, RETRY_BASE_DELAY, RETRY_MAX_DELAY))

    def _download_attempt(self, url, expected_sha, destination, part_path, name,
                          status_label, done_label, display_name):
        """Perform one download attempt, resuming from an existing .part file."""
        raise_if_cancelled(self.cancel_event)
        part_offset = 0
        if os.path.exists(part_path):
            try:
                part_offset = os.path.getsize(part_path)
            except OSError as error:
                raise DiskError("Errore di lettura su disco per {}: {}".format(display_name, error)) from error

        headers = {}
        if part_offset > 0:
            headers["Range"] = "bytes={}-".format(part_offset)

        self._log(
            "Downloading {} from {} (resume offset {})".format(display_name, url, part_offset),
            "INFO",
        )
        self._begin_status(status_label, -1.0)

        try:
            response = self._client.open(url, headers=headers, stream=True)
        except HttpStatusError as error:
            if error.status_code == 416 and part_offset > 0:
                self._remove_file_quietly(part_path)
                raise NetworkError(
                    "Intervallo richiesto non valido per {}: riavvio del download".format(display_name)
                ) from error
            raise

        try:
            status_code = response.status_code
            if part_offset > 0 and status_code == 206:
                content_range = response.header("Content-Range", "")
                start, total = self._parse_content_range(content_range)
                if start is not None and start != part_offset:
                    self._remove_file_quietly(part_path)
                    raise NetworkError(
                        "Content-Range inatteso per {} ({}): riavvio del download".format(
                            display_name, content_range
                        )
                    )
                if total is not None:
                    total_size = total
                else:
                    remaining = self._content_length(response)
                    total_size = (part_offset + remaining) if remaining else 0
                mode = "ab"
            elif status_code == 200:
                part_offset = 0
                mode = "wb"
                total_size = self._content_length(response)
            else:
                raise HttpStatusError(url, status_code, "risposta inattesa")

            hasher = self._hash_file(part_path, display_name) if (mode == "ab" and part_offset > 0) else hashlib.sha256()
            downloaded_new = 0
            try:
                out_file = open(part_path, mode)
            except OSError as error:
                raise DiskError(
                    "Errore di scrittura su disco per {}: {}".format(display_name, error)
                ) from error

            try:
                with out_file:
                    for chunk in response.iter_chunks(DOWNLOAD_CHUNK_SIZE):
                        self._check_cancel()
                        try:
                            out_file.write(chunk)
                        except OSError as error:
                            raise DiskError(
                                "Errore di scrittura su disco per {}: {}".format(display_name, error)
                            ) from error
                        hasher.update(chunk)
                        downloaded_new += len(chunk)
                        self._accumulate_download(len(chunk))
                        downloaded_total = part_offset + downloaded_new
                        progress = (downloaded_total / total_size) if total_size > 0 else -1.0
                        if progress >= 0.0:
                            progress = min(progress, 1.0)
                        with self._status_lock:
                            self._status_progress = progress
                        self._emit_status()
            except OSError as error:
                raise DiskError(
                    "Errore di scrittura su disco per {}: {}".format(display_name, error)
                ) from error
        finally:
            try:
                response.close()
            except Exception:
                pass

        downloaded_total = part_offset + downloaded_new
        if total_size > 0 and downloaded_total != total_size:
            raise NetworkError(
                "Download incompleto per {}: ricevuti {} byte su {}".format(
                    display_name, downloaded_total, total_size
                )
            )

        calculated_sha = hasher.hexdigest()
        if expected_sha and calculated_sha != expected_sha:
            raise IntegrityError("Controllo integrità fallito per la risorsa {}".format(display_name))

        try:
            os.replace(part_path, destination)
        except OSError as error:
            raise DiskError(
                "Errore di scrittura su disco per {}: {}".format(display_name, error)
            ) from error

        self._finish_status(done_label, 1.0)
        self._log(
            "Downloaded {} -> {} ({} bytes)".format(display_name, destination, downloaded_total),
            "INFO",
        )

    def _download_multipart(self, parts, target_dir, name, job_index, total_jobs):
        """Download multipart archives one part at a time, keeping completed parts."""
        try:
            os.makedirs(target_dir, exist_ok=True)
        except OSError as error:
            raise DiskError("Errore di creazione cartella {}: {}".format(target_dir, error)) from error

        archive_path = os.path.join(target_dir, "{}.archive".format(name))
        if os.path.isfile(archive_path) and os.path.getsize(archive_path) > 0:
            self._log("Archive {} already exists; skipping multipart download.".format(archive_path), "INFO")
            return

        total_parts = len(parts)
        part_files = []
        for p_idx, part in enumerate(parts):
            self._check_cancel()
            part_path = os.path.join(target_dir, "{}.part{:02d}".format(name, p_idx))
            part_files.append(part_path)
            expected_sha = self._normalize_sha(part.get("sha256"))
            url = part.get("url")

            if expected_sha and self._file_matches_sha(part_path, expected_sha):
                self._log(
                    "Part {}/{} of {} already complete; skipping.".format(p_idx + 1, total_parts, name),
                    "INFO",
                )
                continue
            if os.path.exists(part_path):
                self._remove_file_quietly(part_path)

            display_name = "{} part {}/{}".format(name, p_idx + 1, total_parts)
            status_label = "Downloading {} · part {}/{} ({}/{})".format(
                name, p_idx + 1, total_parts, job_index, total_jobs
            )
            done_label = "Downloaded {} · part {}/{}".format(name, p_idx + 1, total_parts)
            self._download_single(
                url, expected_sha, part_path, name, status_label, done_label, display_name
            )

        self._assemble_multipart(part_files, archive_path, name, job_index, total_jobs)
        for part_path in part_files:
            self._remove_file_quietly(part_path)

    def _assemble_multipart(self, part_files, archive_path, name, job_index, total_jobs):
        """Concatenate completed parts into the final archive atomically."""
        archive_tmp = archive_path + ".tmp"
        self._begin_status("Assembling {} ({}/{})".format(name, job_index, total_jobs), -1.0)
        try:
            with open(archive_tmp, "wb") as archive_out:
                for part_path in part_files:
                    try:
                        part_file = open(part_path, "rb")
                    except OSError as error:
                        raise DiskError(
                            "Errore di lettura su disco per {}: {}".format(name, error)
                        ) from error
                    with part_file:
                        while True:
                            self._check_cancel()
                            chunk = part_file.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            try:
                                archive_out.write(chunk)
                            except OSError as error:
                                raise DiskError(
                                    "Errore di scrittura su disco per {}: {}".format(name, error)
                                ) from error
                            self._accumulate_download(len(chunk))
            os.replace(archive_tmp, archive_path)
        except OSError as error:
            raise DiskError(
                "Errore di scrittura su disco per {}: {}".format(name, error)
            ) from error
        finally:
            self._remove_file_quietly(archive_tmp)
        self._finish_status(
            "Downloaded {} ({}/{})".format(name, job_index, total_jobs), 1.0
        )
        self._log("Assembled {} from {} parts -> {}".format(name, len(part_files), archive_path), "INFO")