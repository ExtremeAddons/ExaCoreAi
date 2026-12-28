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
import time
import urllib.error
import urllib.request
from collections import deque

from ..size_format import speed_to_human


class ResourceDownloader:

    @staticmethod
    def _normalize_sha(expected_sha):
        # I manifest possono riportare il digest con prefisso "sha256:" (es. "sha256:ab12...")
        if not expected_sha:
            return None
        value = str(expected_sha).strip()
        if value.lower().startswith("sha256:"):
            value = value[7:]
        return value.lower() or None

    def __init__(self, plan, cancel_event=None, message_queue=None):
        self.plan = plan
        self.cancel_event = cancel_event
        self.message_queue = message_queue

        # Contatori per l'UI: scaricato fin ora (per file) e finestra mobile per la velocità
        self._downloaded_bytes = 0
        self._speed_samples = deque()

    def _check_cancel(self):
        if self.cancel_event and self.cancel_event.is_set():
            raise RuntimeError("Operation cancelled.")

    def _reset_file_counters(self):
        self._downloaded_bytes = 0
        self._speed_samples.clear()

    def _accumulate_download(self, chunk_size):
        now = time.monotonic()
        self._downloaded_bytes += chunk_size
        self._speed_samples.append((now, self._downloaded_bytes))
        while len(self._speed_samples) > 2 and (now - self._speed_samples[0][0]) > 2.0:
            self._speed_samples.popleft()

    def _current_speed(self):
        if len(self._speed_samples) < 2:
            return 0.0
        first_time, first_bytes = self._speed_samples[0]
        last_time, last_bytes = self._speed_samples[-1]
        elapsed = last_time - first_time
        if elapsed <= 0:
            return 0.0
        return max(0.0, (last_bytes - first_bytes) / elapsed)

    def _build_detail(self):
        # Solo la velocità: niente contatori MB totali (best practice: evitare lo shock dei GB)
        return speed_to_human(self._current_speed())

    def _probe_file_size(self, url):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=10) as resp:
                return int(resp.headers.get("Content-Length", 0))
        except Exception:
            return 0

    def execute_downloads(self):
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

        for index, job in enumerate(jobs):
            self._check_cancel()

            url = job.get("download_url")
            expected_sha = self._normalize_sha(job.get("sha256"))
            target_path = job.get("target_path")
            job_type = job.get("type")
            name = job.get("name")

            # Asset distribuito come archivio (.zip/.tar...) o con required_files: scarica
            # dentro target_path e lascia a ResourceExtractor l'estrazione (come runtime/multipart).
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
                file_destination = os.path.join(parent_dir, f"{name}.archive")

            if not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)

            parts = job.get("parts")
            if parts:
                self._download_multipart(parts, target_path, name, index + 1, total_jobs)
                continue

            tmp_destination = file_destination + ".tmp"
            try:
                hasher = hashlib.sha256()

                file_size = self._probe_file_size(url)
                self._reset_file_counters()

                downloaded_bytes = 0

                with urllib.request.urlopen(url, timeout=30) as response, open(tmp_destination, "wb") as out_file:
                    while True:
                        self._check_cancel()
                        chunk = response.read(1048576)
                        if not chunk:
                            break
                        out_file.write(chunk)
                        hasher.update(chunk)

                        downloaded_bytes += len(chunk)
                        self._accumulate_download(len(chunk))

                        if self.message_queue:
                            # Barra per-pacchetto (0→1); -1.0 = indeterminata se la dimensione è sconosciuta
                            progress = (downloaded_bytes / file_size) if file_size > 0 else -1.0
                            message = f"Downloading {name} ({index + 1}/{total_jobs})"
                            self.message_queue.put(("RUNNING", message, progress, self._build_detail()))

                calculated_sha = hasher.hexdigest()
                if expected_sha and calculated_sha != expected_sha:
                    raise ValueError(f"Controllo integrita fallito per la risorsa {name}")

                # Sostituzione atomica: il file definitivo compare solo dopo verifica riuscita
                os.replace(tmp_destination, file_destination)

                if self.message_queue:
                    self.message_queue.put(("RUNNING", f"Downloaded {name} ({index + 1}/{total_jobs})", 1.0))

            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as error:
                self._check_cancel()
                raise RuntimeError(f"Errore di rete durante il download di {name}: {error}")
            except (IOError, OSError) as error:
                self._check_cancel()
                raise RuntimeError(f"Errore di scrittura su disco per {name}: {error}")
            finally:
                # Pulisce sempre il temporaneo: su errore, integrita fallita o cancellazione
                if os.path.exists(tmp_destination):
                    try:
                        os.remove(tmp_destination)
                    except OSError:
                        pass

    def _download_multipart(self, parts, target_dir, name, job_index, total_jobs):
        os.makedirs(target_dir, exist_ok=True)

        archive_path = os.path.join(target_dir, f"{name}.archive")
        # Archivio assemblato in un temporaneo: compare in definitivo solo a verifica completata
        archive_tmp = archive_path + ".tmp"

        total_parts = len(parts)
        current_part_tmp = None

        # Pre-probe delle dimensioni per la barra per-file; 0 = indeterminata
        part_sizes = [self._probe_file_size(part.get("url")) for part in parts]
        self._reset_file_counters()

        try:
            with open(archive_tmp, "wb") as archive_out:
                for p_idx, part in enumerate(parts):
                    self._check_cancel()

                    url = part.get("url")
                    expected_sha = self._normalize_sha(part.get("sha256"))
                    current_part_tmp = os.path.join(target_dir, f"{name}.part{p_idx:02d}")

                    file_size = part_sizes[p_idx]

                    hasher = hashlib.sha256()
                    downloaded_bytes = 0

                    with urllib.request.urlopen(url, timeout=60) as response, open(current_part_tmp, "wb") as out_file:
                        while True:
                            self._check_cancel()
                            chunk = response.read(1048576)
                            if not chunk:
                                break
                            out_file.write(chunk)
                            hasher.update(chunk)
                            downloaded_bytes += len(chunk)
                            self._accumulate_download(len(chunk))

                            if self.message_queue:
                                progress = (downloaded_bytes / file_size) if file_size > 0 else -1.0
                                message = f"Downloading {name} · part {p_idx + 1}/{total_parts} ({job_index}/{total_jobs})"
                                self.message_queue.put(("RUNNING", message, progress, self._build_detail()))

                    if expected_sha and hasher.hexdigest() != expected_sha:
                        raise ValueError(f"Controllo integrita fallito per la risorsa {name} (parte {p_idx + 1}/{total_parts})")

                    with open(current_part_tmp, "rb") as part_file:
                        while True:
                            self._check_cancel()
                            chunk = part_file.read(4194304)
                            if not chunk:
                                break
                            archive_out.write(chunk)

                    os.remove(current_part_tmp)
                    current_part_tmp = None

            os.replace(archive_tmp, archive_path)

            if self.message_queue:
                self.message_queue.put(("RUNNING", f"Downloaded {name} ({job_index}/{total_jobs})", 1.0))

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as error:
            self._check_cancel()
            raise RuntimeError(f"Errore di rete durante il download di {name}: {error}")
        except (IOError, OSError) as error:
            self._check_cancel()
            raise RuntimeError(f"Errore di scrittura su disco per {name}: {error}")
        finally:
            # Pulisce sempre temporanei: su errore, integrita fallita o cancellazione
            for leftover in (current_part_tmp, archive_tmp):
                if leftover and os.path.exists(leftover):
                    try:
                        os.remove(leftover)
                    except OSError:
                        pass