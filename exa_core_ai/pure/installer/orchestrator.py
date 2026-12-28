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
import queue
import threading

from .config_reader import ConfigReader
from .downloader import ResourceDownloader
from .extractor import ResourceExtractor
from .dependency_manager import DependencyManager
from ..file_lock import FileLockTimeout, file_lock
from ..paths import get_core_dir, get_install_lock_path


class Orchestrator:
    def __init__(self, base_path):
        self.base_path = base_path
        self.message_queue = queue.Queue()
        self._cancel_event = threading.Event()
        self.thread = None

    def start_installation_async(self):
        self.thread = threading.Thread(target=self._run_pipeline)
        self.thread.daemon = True
        self.thread.start()

    def request_cancel(self):
        self._cancel_event.set()
        self.message_queue.put(("CANCELLED", "Cancellation requested by user.", 0.0))

    def _run_pipeline(self):
        lock_path = get_install_lock_path(self.base_path)
        try:
            with file_lock(lock_path, timeout=0.0):
                self._execute_pipeline()
        except FileLockTimeout:
            self.message_queue.put((
                "ERROR",
                "Another ExaCoreAi installation is already in progress.",
                0.0,
            ))
        except Exception as error:
            # Self-repair: also on failure, register on local_config.json what actually
            # exists on disk (assets downloaded before the failure) without any download.
            try:
                with file_lock(lock_path, timeout=0.0):
                    target_dir = get_core_dir(self.base_path)
                    if os.path.isdir(target_dir):
                        from .local_config_writer import LocalConfigWriter
                        LocalConfigWriter.resync_from_disk(target_dir, use_lock=False)
            except Exception:
                # The resync must never mask the original installation error
                pass
            self.message_queue.put(("ERROR", str(error), 0.0))

    def _execute_pipeline(self):
        # -1.0 = barra indeterminata (attività a tempo sconosciuto); la UI oscilla
        self.message_queue.put(("RUNNING", "Reading configuration...", -1.0))

        if self._cancel_event.is_set():
            return

        reader = ConfigReader(self.base_path)
        plan = reader.get_installation_plan()
        jobs = plan.get("jobs", [])
        if not jobs:
            self.message_queue.put(("FINISHED", "No work to execute.", 1.0))
            return

        pending_jobs = [job for job in jobs if job.get("pending")]
        skipped_jobs = len(jobs) - len(pending_jobs)

        if not pending_jobs:
            # Tutto gia installato e valido: riconcilia solo lo stato su disco (nessun download)
            from .local_config_writer import LocalConfigWriter
            LocalConfigWriter(plan).write_config()
            self.message_queue.put(("FINISHED", "Everything is already installed.", 1.0))
            return

        if skipped_jobs:
            self.message_queue.put((
                "RUNNING",
                f"{skipped_jobs} components already installed, skipping...",
                -1.0
            ))

        self.message_queue.put(("RUNNING", "Starting downloads...", -1.0))

        # Passa self.message_queue al Downloader in modo che possa parlare con l'interfaccia
        downloader = ResourceDownloader(
            plan,
            cancel_event=self._cancel_event,
            message_queue=self.message_queue
        )
        downloader.execute_downloads()

        if self._cancel_event.is_set():
            return

        self.message_queue.put(("RUNNING", "Extracting archives...", -1.0))
        extractor = ResourceExtractor(plan, self._cancel_event)
        extractor.execute_extractions()

        if self._cancel_event.is_set():
            return

        # La fase parte da 0 e avanza monotona: un passo per dipendenza completata
        self.message_queue.put(("RUNNING", "Installing dependencies...", 0.0))
        manager = DependencyManager(
            plan,
            cancel_event=self._cancel_event,
            message_queue=self.message_queue
        )
        manager.execute_installations()

        if self._cancel_event.is_set():
            return

        from .local_config_writer import LocalConfigWriter
        writer = LocalConfigWriter(plan)
        writer.write_config()

        self.message_queue.put(("FINISHED", "Installation completed successfully!", 1.0))
