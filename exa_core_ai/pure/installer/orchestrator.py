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
import traceback

from .config_reader import ConfigReader
from .dependency_manager import DependencyManager
from .downloader import ResourceDownloader
from .extractor import ResourceExtractor
from .http_client import OperationCancelled, raise_if_cancelled
from .installer_log import InstallerLog
from ..file_lock import FileLockTimeout, file_lock
from ..paths import get_core_dir, get_install_lock_path


class Orchestrator:
    """Runs the installation pipeline in a background thread with cancellable phases."""

    def __init__(self, base_path):
        self.base_path = base_path
        self.message_queue = queue.Queue()
        self._cancel_event = threading.Event()
        self.thread = None
        self.log = InstallerLog.for_base_path(base_path)

    def start_installation_async(self):
        """Start the pipeline in a daemon thread."""
        self.thread = threading.Thread(target=self._run_pipeline)
        self.thread.daemon = True
        self.thread.start()

    def is_alive(self):
        """Return True while the pipeline thread is still running."""
        return self.thread is not None and self.thread.is_alive()

    def request_cancel(self):
        """Request cancellation; the pipeline emits the final CANCELLED status."""
        self._cancel_event.set()
        self.log.write("Cancellation requested by user.", "WARNING")

    def _emit(self, status, message, progress=0.0):
        """Push one status tuple to the UI queue."""
        self.message_queue.put((status, message, progress))

    def _check_cancel(self):
        """Raise OperationCancelled when cancellation was requested."""
        raise_if_cancelled(self._cancel_event)

    def _run_pipeline(self):
        """Thread entry point: acquire the install lock and run all phases."""
        lock_path = get_install_lock_path(self.base_path)
        try:
            with file_lock(lock_path, timeout=0.0):
                self._execute_pipeline()
        except OperationCancelled:
            self.log.write("Installation cancelled.", "WARNING")
            self._emit("CANCELLED", "Operation cancelled.", 0.0)
        except FileLockTimeout:
            message = "Another ExaCoreAi installation is already in progress."
            self.log.write(message, "ERROR")
            self._emit("ERROR", message, 0.0)
        except Exception as error:
            self.log.write(
                "Installation failed: {}\n{}".format(error, traceback.format_exc()),
                "ERROR",
            )
            # Self-repair: also on failure, register on local_config.json what actually
            # exists on disk (assets downloaded before the failure) without any download.
            try:
                with file_lock(lock_path, timeout=0.0):
                    target_dir = get_core_dir(self.base_path)
                    if os.path.isdir(target_dir):
                        from .local_config_writer import LocalConfigWriter
                        LocalConfigWriter.resync_from_disk(target_dir, use_lock=False)
            except Exception as resync_error:
                # The resync must never mask the original installation error
                self.log.write(
                    "Post-failure resync failed: {}".format(resync_error),
                    "WARNING",
                )
            self._emit("ERROR", str(error), 0.0)

    def _execute_pipeline(self):
        """Run manifest fetch, downloads, extraction, pip install and config write."""
        self.log.write("Installation pipeline started (base_path={})".format(self.base_path))
        # -1.0 = indeterminate progress bar
        self._emit("RUNNING", "Reading configuration...", -1.0)
        self._check_cancel()

        reader = ConfigReader(
            self.base_path,
            cancel_event=self._cancel_event,
            message_queue=self.message_queue,
            log=self.log,
        )
        plan = reader.get_installation_plan()
        jobs = plan.get("jobs", [])
        if not jobs:
            self.log.write("No work to execute.", "INFO")
            self._emit("FINISHED", "No work to execute.", 1.0)
            return

        pending_jobs = [job for job in jobs if job.get("pending")]
        skipped_jobs = len(jobs) - len(pending_jobs)

        if not pending_jobs:
            # Everything already installed and valid: reconcile disk state only (no download)
            from .local_config_writer import LocalConfigWriter
            LocalConfigWriter(plan).write_config()
            self.log.write("All components already installed and valid.", "INFO")
            self._emit("FINISHED", "Everything is already installed.", 1.0)
            return

        if skipped_jobs:
            self._emit(
                "RUNNING",
                "{} components already installed, skipping...".format(skipped_jobs),
                -1.0,
            )
        self._check_cancel()

        self._emit("RUNNING", "Starting downloads...", -1.0)
        downloader = ResourceDownloader(
            plan,
            cancel_event=self._cancel_event,
            message_queue=self.message_queue,
            log=self.log,
        )
        downloader.execute_downloads()
        self._check_cancel()
        self.log.write("Downloads complete.", "INFO")

        self._emit("RUNNING", "Extracting archives...", -1.0)
        extractor = ResourceExtractor(
            plan,
            self._cancel_event,
            message_queue=self.message_queue,
            log=self.log,
        )
        extractor.execute_extractions()
        self._check_cancel()
        self.log.write("Extraction complete.", "INFO")

        # The phase starts at 0 and advances monotonically: one step per completed dependency
        self._emit("RUNNING", "Installing dependencies...", 0.0)
        manager = DependencyManager(
            plan,
            cancel_event=self._cancel_event,
            message_queue=self.message_queue,
            log=self.log,
        )
        manager.execute_installations()
        self._check_cancel()
        self.log.write("Dependencies installed.", "INFO")

        from .local_config_writer import LocalConfigWriter
        LocalConfigWriter(plan).write_config()
        self.log.write("Installation completed successfully.", "INFO")
        self._emit("FINISHED", "Installation completed successfully!", 1.0)
