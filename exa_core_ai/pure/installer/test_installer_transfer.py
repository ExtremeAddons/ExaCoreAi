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

_TREE_DESC = "test_installer_transfer: test puri (zero bpy) di download riprendibile, errori, cache manifest ed extractor."

"""Pure Python tests for the ExaCoreAi installer transfer layer.

Run from the Blender addon root:
    python3 -m unittest exa_core_ai.pure.installer.test_installer_transfer -v
"""

import hashlib
import io
import json
import os
import queue
import socket
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

_CORE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PARENT_ROOT = os.path.dirname(_CORE_ROOT)
if _PARENT_ROOT not in sys.path:
    sys.path.insert(0, _PARENT_ROOT)

from exa_core_ai.pure.installer import (  # noqa: E402
    config_reader,
    dependency_manager,
    dependency_registry,
    downloader,
    extractor,
    graphic_scanner,
    http_client,
    local_config_writer,
    orchestrator,
)
from exa_core_ai.pure.installer.graphic_scanner import (  # noqa: E402
    HardwareProfile,
    ProGraphicScanner,
    resolve_execution_policy,
)
from exa_core_ai.pure.installer.http_client import (  # noqa: E402
    DnsResolutionError,
    HttpClient,
    InstallerError,
    NetworkTimeoutError,
    OperationCancelled,
    sleep_with_cancel,
    resolve_host,
)
from exa_core_ai.pure.installer.installation_validator import compute_deps_hash  # noqa: E402

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Threaded test server that silences expected broken-pipe errors."""

    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False

    def handle_error(self, request, client_address):
        pass


class _ListLog:
    """Minimal installer-log stub collecting every written line."""

    def __init__(self):
        self.entries = []

    def write(self, message, level="INFO"):
        self.entries.append((level, str(message)))


def _closed_local_url():
    """Reserve then release a localhost port and return its now-dead base URL."""
    reserve = _ServerContext(_NoOpHandler)
    base_url = reserve.base_url
    reserve.server.server_close()
    return base_url


def _single_job_plan(tmp_dir, url, payload, sha=None, name="asset.bin"):
    """Build a one-job asset plan and return (plan, destination path)."""
    destination = os.path.join(tmp_dir, name)
    job = {
        "type": "asset",
        "name": name,
        "download_url": url,
        "sha256": sha if sha is not None else hashlib.sha256(payload).hexdigest(),
        "required_files": [],
        "target_path": destination,
    }
    return {"global_target_dir": tmp_dir, "jobs": [job]}, destination


def _write_service_config(base_dir, manifest_url, runtimes=None, assets=None):
    """Write a minimal service_config.json in base_dir and return its path."""
    path = os.path.join(base_dir, "service_config.json")
    with open(path, "w", encoding="utf-8") as config_file:
        json.dump({
            "manifest_url": manifest_url,
            "target_folder_name": "ExaCoreAi",
            "runtimes": runtimes or {},
            "assets": assets or [],
        }, config_file)
    return path


class _NoOpHandler(BaseHTTPRequestHandler):
    """Minimal handler class used only to reserve then close a local port."""

    def log_message(self, *args):
        pass


class _ServerContext:
    """Context manager running a handler class on an ephemeral localhost port."""

    def __init__(self, handler_class):
        self.server = _QuietThreadingHTTPServer(("127.0.0.1", 0), handler_class)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        host, port = self.server.server_address[:2]
        return "http://{}:{}".format(host, port)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)
        return False


class DownloaderResumeTests(unittest.TestCase):
    """Tests for resumable downloads, retries, integrity and cancellation."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self._saved = {
            "MAX_FILE_ATTEMPTS": downloader.MAX_FILE_ATTEMPTS,
            "RETRY_BASE_DELAY": downloader.RETRY_BASE_DELAY,
            "RETRY_MAX_DELAY": downloader.RETRY_MAX_DELAY,
            "READ_TIMEOUT": downloader.READ_TIMEOUT,
            "DOWNLOAD_CHUNK_SIZE": downloader.DOWNLOAD_CHUNK_SIZE,
        }
        downloader.MAX_FILE_ATTEMPTS = 3
        downloader.RETRY_BASE_DELAY = 0.05
        downloader.RETRY_MAX_DELAY = 0.1
        downloader.READ_TIMEOUT = 2.0

    def tearDown(self):
        for key, value in self._saved.items():
            setattr(downloader, key, value)
        self._tmp.cleanup()

    def _single_job_plan(self, url, payload, sha=None, name="asset.bin"):
        destination = os.path.join(self.tmp_dir, name)
        job = {
            "type": "asset",
            "name": name,
            "download_url": url,
            "sha256": sha if sha is not None else hashlib.sha256(payload).hexdigest(),
            "required_files": [],
            "target_path": destination,
        }
        return {"global_target_dir": self.tmp_dir, "jobs": [job]}, destination

    def test_resume_after_connection_drop(self):
        payload = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 90000
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            dropped = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                range_header = self.headers.get("Range")
                requests_seen.append(range_header)
                if range_header:
                    start = int(range_header.split("=")[1].split("-")[0])
                    body = payload[start:]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        "bytes {}-{}/{}".format(start, len(payload) - 1, len(payload)),
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                if not Handler.dropped:
                    Handler.dropped = True
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    half = len(payload) // 2
                    self.wfile.write(payload[:half])
                    self.wfile.flush()
                    try:
                        self.connection.close()
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        messages = queue.Queue()
        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            downloader.ResourceDownloader(plan, message_queue=messages).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertIsNone(requests_seen[0])
        self.assertTrue(any(header and header.startswith("bytes=") for header in requests_seen))

    def test_partial_file_is_kept_after_final_failure(self):
        payload = b"0123456789" * 300000

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                range_header = self.headers.get("Range")
                start = int(range_header.split("=")[1].split("-")[0]) if range_header else 0
                remaining = len(payload) - start
                if range_header:
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        "bytes {}-{}/{}".format(start, len(payload) - 1, len(payload)),
                    )
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(remaining))
                self.end_headers()
                if range_header:
                    self.wfile.write(payload[start:start + 512])
                else:
                    self.wfile.write(payload[:1500000])
                self.wfile.flush()
                try:
                    self.connection.close()
                except OSError:
                    pass
                self.close_connection = True

        downloader.MAX_FILE_ATTEMPTS = 2
        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with self.assertRaises(InstallerError) as context:
                downloader.ResourceDownloader(plan).execute_downloads()
        self.assertIn("asset.bin", str(context.exception))
        part_path = destination + ".part"
        self.assertTrue(os.path.exists(part_path))
        self.assertGreater(os.path.getsize(part_path), 0)
        self.assertFalse(os.path.exists(destination))

    def test_integrity_failure_removes_part_and_raises(self):
        payload = b"integrity-test-payload" * 100

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        downloader.MAX_FILE_ATTEMPTS = 2
        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(
                server.base_url + "/asset.bin", payload, sha="0" * 64
            )
            with self.assertRaises(InstallerError) as context:
                downloader.ResourceDownloader(plan).execute_downloads()
        self.assertEqual(context.exception.category, "integrity")
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertFalse(os.path.exists(destination))

    def test_download_works_with_urllib_fallback(self):
        payload = b"urllib-fallback-payload" * 500

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with mock.patch.object(http_client, "requests", None):
                downloader.ResourceDownloader(plan).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)

    def test_cancel_prevents_download_and_backoff_is_cancellable(self):
        cancel_event = threading.Event()
        cancel_event.set()
        plan, _destination = self._single_job_plan("http://127.0.0.1:1/x", b"data")
        with self.assertRaises(OperationCancelled):
            downloader.ResourceDownloader(plan, cancel_event=cancel_event).execute_downloads()

        cancel_event = threading.Event()
        timer = threading.Timer(0.1, cancel_event.set)
        timer.start()
        started = time.monotonic()
        with self.assertRaises(OperationCancelled):
            sleep_with_cancel(5.0, cancel_event)
        elapsed = time.monotonic() - started
        timer.cancel()
        self.assertLess(elapsed, 1.5)

    def test_blackhole_stall_times_out_with_range_resume(self):
        payload = bytes(range(256)) * 2000
        downloader.READ_TIMEOUT = 0.4
        downloader.DOWNLOAD_CHUNK_SIZE = 4096
        requests_seen = []
        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            first_stall_done = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                range_header = self.headers.get("Range")
                requests_seen.append(range_header)
                start = int(range_header.split("=")[1].split("-")[0]) if range_header else 0
                body = payload[start:]
                if not Handler.first_stall_done:
                    Handler.first_stall_done = True
                    self.send_response(206 if range_header else 200)
                    if range_header:
                        self.send_header(
                            "Content-Range",
                            "bytes {}-{}/{}".format(start, len(payload) - 1, len(payload)),
                        )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        self.wfile.write(body[:20000])
                        self.wfile.flush()
                        release.wait(5.0)
                        self.wfile.write(body[20000:])
                        self.wfile.flush()
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                self.send_response(206 if range_header else 200)
                if range_header:
                    self.send_header(
                        "Content-Range",
                        "bytes {}-{}/{}".format(start, len(payload) - 1, len(payload)),
                    )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            try:
                downloader.ResourceDownloader(plan).execute_downloads()
            finally:
                release.set()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertEqual(len(requests_seen), 2)
        self.assertIsNone(requests_seen[0])
        self.assertTrue(requests_seen[1].startswith("bytes="))

    def test_heartbeat_emits_waiting_detail_during_stall(self):
        payload = b"H" * 8192
        downloader.READ_TIMEOUT = 6.0
        downloader.DOWNLOAD_CHUNK_SIZE = 4096
        messages = queue.Queue()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload[:4096])
                    self.wfile.flush()
                    time.sleep(3.0)
                    self.wfile.write(payload[4096:])
                    self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            downloader.ResourceDownloader(plan, message_queue=messages).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        emitted = []
        while not messages.empty():
            emitted.append(messages.get_nowait())
        self.assertTrue(emitted)
        self.assertTrue(all(len(item) == 4 and item[0] == "RUNNING" for item in emitted))
        self.assertTrue(any("waiting" in item[3] for item in emitted))

    def test_cancel_during_active_download_raises_quickly(self):
        downloader.READ_TIMEOUT = 2.0
        downloader.DOWNLOAD_CHUNK_SIZE = 64
        stop_server = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(1024 * 1024))
                self.end_headers()
                chunk = b"c" * 64
                try:
                    while not stop_server.is_set():
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        stop_server.wait(0.15)
                except OSError:
                    pass
                self.close_connection = True

        cancel_event = threading.Event()
        errors = []
        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", b"x" * 100)
            worker = threading.Thread(
                target=lambda: self._run_download_expecting_error(plan, cancel_event, errors)
            )
            worker.start()
            try:
                part_path = destination + ".part"
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if os.path.exists(part_path):
                        break
                    time.sleep(0.02)
                self.assertTrue(os.path.exists(part_path))
                time.sleep(0.4)

                started = time.monotonic()
                cancel_event.set()
                worker.join(timeout=3.0)
                elapsed = time.monotonic() - started
            finally:
                stop_server.set()

        self.assertFalse(worker.is_alive())
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], OperationCancelled)
        self.assertFalse(os.path.exists(destination))
        self.assertTrue(os.path.exists(destination + ".part"))
        self.assertGreater(os.path.getsize(destination + ".part"), 0)

    @staticmethod
    def _run_download_expecting_error(plan, cancel_event, errors):
        try:
            downloader.ResourceDownloader(plan, cancel_event=cancel_event).execute_downloads()
        except BaseException as error:  # recorded for the main thread
            errors.append(error)

    def test_http_403_and_404_are_not_retried(self):
        for status in (403, 404):
            with self.subTest(status=status):
                requests_seen = []

                class Handler(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, *args):
                        pass

                    def do_GET(self):
                        requests_seen.append(self.path)
                        self.send_response(status)
                        self.send_header("Content-Length", "0")
                        self.end_headers()

                with _ServerContext(Handler) as server:
                    plan, destination = self._single_job_plan(
                        server.base_url + "/asset.bin",
                        b"irrelevant",
                        name="asset_{}.bin".format(status),
                    )
                    with self.assertRaises(InstallerError) as context:
                        downloader.ResourceDownloader(plan).execute_downloads()
                self.assertEqual(len(requests_seen), 1)
                self.assertEqual(context.exception.category, "http")
                self.assertIn(str(status), str(context.exception))
                self.assertIn("Check your internet connection", str(context.exception))
                self.assertFalse(os.path.exists(destination))

    def test_retryable_http_statuses_are_retried(self):
        payload = b"retry-payload" * 100
        for status in (408, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                state = {"count": 0}

                class Handler(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, *args):
                        pass

                    def do_GET(self):
                        state["count"] += 1
                        if state["count"] == 1:
                            self.send_response(status)
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        self.wfile.flush()

                with _ServerContext(Handler) as server:
                    plan, destination = self._single_job_plan(
                        server.base_url + "/asset.bin",
                        payload,
                        name="retry_{}.bin".format(status),
                    )
                    downloader.ResourceDownloader(plan).execute_downloads()
                self.assertEqual(state["count"], 2)
                with open(destination, "rb") as result_file:
                    self.assertEqual(result_file.read(), payload)

    def test_416_on_range_removes_part_and_downloads_from_zero(self):
        payload = b"fresh-payload" * 200
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                range_header = self.headers.get("Range")
                requests_seen.append(range_header)
                if range_header:
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with open(destination + ".part", "wb") as part_file:
                part_file.write(b"garbage" * 10)
            downloader.ResourceDownloader(plan).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertEqual(len(requests_seen), 2)
        self.assertTrue(requests_seen[0].startswith("bytes="))
        self.assertIsNone(requests_seen[1])

    def test_206_wrong_content_range_start_restarts_clean(self):
        payload = b"content-range-test" * 300
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                range_header = self.headers.get("Range")
                requests_seen.append(range_header)
                if range_header and len(requests_seen) == 1:
                    body = payload[123:]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        "bytes 123-{}/{}".format(len(payload) - 1, len(payload)),
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with open(destination + ".part", "wb") as part_file:
                part_file.write(b"z" * 50)
            downloader.ResourceDownloader(plan).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertEqual(len(requests_seen), 2)
        self.assertTrue(requests_seen[0].startswith("bytes=50"))
        self.assertIsNone(requests_seen[1])

    def test_200_ignoring_range_restarts_clean(self):
        payload = b"full-body-ignoring-range" * 200
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.headers.get("Range"))
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with open(destination + ".part", "wb") as part_file:
                part_file.write(b"stale-content")
            downloader.ResourceDownloader(plan).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertEqual(len(requests_seen), 1)
        self.assertTrue(requests_seen[0].startswith("bytes="))

    def test_disk_error_when_parent_path_is_a_file(self):
        payload = b"disk-error-payload"
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        blocker = os.path.join(self.tmp_dir, "blocker")
        with open(blocker, "w", encoding="utf-8") as handle:
            handle.write("not a directory")
        destination = os.path.join(blocker, "asset.bin")
        with _ServerContext(Handler) as server:
            plan = {
                "global_target_dir": self.tmp_dir,
                "jobs": [{
                    "type": "asset",
                    "name": "asset.bin",
                    "download_url": server.base_url + "/asset.bin",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "required_files": [],
                    "target_path": destination,
                }],
            }
            with self.assertRaises(InstallerError) as context:
                downloader.ResourceDownloader(plan).execute_downloads()
        self.assertEqual(len(requests_seen), 1)
        self.assertEqual(context.exception.category, "disk")
        self.assertIn("asset.bin", str(context.exception))
        self.assertFalse(os.path.exists(destination))

    def test_disk_error_on_replace_is_not_retried(self):
        payload = b"replace-failure" * 100
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with mock.patch.object(
                downloader.os, "replace", side_effect=OSError("disk full")
            ):
                with self.assertRaises(InstallerError) as context:
                    downloader.ResourceDownloader(plan).execute_downloads()
        self.assertEqual(len(requests_seen), 1)
        self.assertEqual(context.exception.category, "disk")
        self.assertFalse(os.path.exists(destination))

    def test_resume_after_connection_drop_with_urllib_fallback(self):
        payload = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 90000
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            dropped = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                range_header = self.headers.get("Range")
                requests_seen.append(range_header)
                if range_header:
                    start = int(range_header.split("=")[1].split("-")[0])
                    body = payload[start:]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        "bytes {}-{}/{}".format(start, len(payload) - 1, len(payload)),
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                if not Handler.dropped:
                    Handler.dropped = True
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    half = len(payload) // 2
                    self.wfile.write(payload[:half])
                    self.wfile.flush()
                    try:
                        self.connection.close()
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            plan, destination = self._single_job_plan(server.base_url + "/asset.bin", payload)
            with mock.patch.object(http_client, "requests", None):
                downloader.ResourceDownloader(plan).execute_downloads()

        with open(destination, "rb") as result_file:
            self.assertEqual(result_file.read(), payload)
        self.assertFalse(os.path.exists(destination + ".part"))
        self.assertTrue(any(header and header.startswith("bytes=") for header in requests_seen))


class MultipartDownloadTests(unittest.TestCase):
    """Tests for multipart downloads that keep completed parts."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name
        self._saved = {
            "MAX_FILE_ATTEMPTS": downloader.MAX_FILE_ATTEMPTS,
            "RETRY_BASE_DELAY": downloader.RETRY_BASE_DELAY,
            "RETRY_MAX_DELAY": downloader.RETRY_MAX_DELAY,
            "READ_TIMEOUT": downloader.READ_TIMEOUT,
        }
        downloader.MAX_FILE_ATTEMPTS = 3
        downloader.RETRY_BASE_DELAY = 0.05
        downloader.RETRY_MAX_DELAY = 0.1
        downloader.READ_TIMEOUT = 2.0

    def tearDown(self):
        for key, value in self._saved.items():
            setattr(downloader, key, value)
        self._tmp.cleanup()

    def test_multipart_keeps_parts_and_resumes(self):
        part0 = b"PART-ZERO-" * 250000
        part1 = b"PART-ONE-" * 250000
        parts = {"part00": part0, "part01": part1}
        seen_ranges = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            dropped_part1 = False

            def log_message(self, *args):
                pass

            def do_GET(self):
                name = self.path.rsplit(".", 1)[-1]
                payload = parts.get(name)
                if payload is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                range_header = self.headers.get("Range")
                seen_ranges.append((name, range_header))
                if name == "part01" and range_header is None and not Handler.dropped_part1:
                    Handler.dropped_part1 = True
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload[:1500000])
                    self.wfile.flush()
                    try:
                        self.connection.close()
                    except OSError:
                        pass
                    self.close_connection = True
                    return
                start = int(range_header.split("=")[1].split("-")[0]) if range_header else 0
                body = payload[start:]
                self.send_response(206 if range_header else 200)
                if range_header:
                    self.send_header(
                        "Content-Range",
                        "bytes {}-{}/{}".format(start, len(payload) - 1, len(payload)),
                    )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            target_dir = os.path.join(self.tmp_dir, "bundle")
            os.makedirs(target_dir, exist_ok=True)
            plan = {
                "global_target_dir": self.tmp_dir,
                "jobs": [{
                    "type": "asset",
                    "name": "bundle",
                    "required_files": ["a.txt"],
                    "target_path": target_dir,
                    "parts": [
                        {
                            "url": server.base_url + "/bundle.tar.part00",
                            "sha256": "sha256:" + hashlib.sha256(part0).hexdigest(),
                        },
                        {
                            "url": server.base_url + "/bundle.tar.part01",
                            "sha256": hashlib.sha256(part1).hexdigest(),
                        },
                    ],
                }],
            }
            downloader.ResourceDownloader(plan).execute_downloads()

        archive_path = os.path.join(target_dir, "bundle.archive")
        with open(archive_path, "rb") as archive_file:
            self.assertEqual(archive_file.read(), part0 + part1)
        self.assertFalse(os.path.exists(os.path.join(target_dir, "bundle.part00")))
        self.assertFalse(os.path.exists(os.path.join(target_dir, "bundle.part01")))
        self.assertTrue(any(name == "part01" and header for name, header in seen_ranges))

    def _multipart_plan(self, base_url, target_dir, part0, part1):
        return {
            "global_target_dir": self.tmp_dir,
            "jobs": [{
                "type": "asset",
                "name": "bundle",
                "required_files": ["a.txt"],
                "target_path": target_dir,
                "parts": [
                    {
                        "url": base_url + "/bundle.tar.part00",
                        "sha256": hashlib.sha256(part0).hexdigest(),
                    },
                    {
                        "url": base_url + "/bundle.tar.part01",
                        "sha256": hashlib.sha256(part1).hexdigest(),
                    },
                ],
            }],
        }

    def test_all_parts_already_valid_skips_http_and_assembles(self):
        part0 = b"P0" * 500
        part1 = b"P1" * 500
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        with _ServerContext(Handler) as server:
            target_dir = os.path.join(self.tmp_dir, "bundle_valid")
            os.makedirs(target_dir, exist_ok=True)
            with open(os.path.join(target_dir, "bundle.part00"), "wb") as handle:
                handle.write(part0)
            with open(os.path.join(target_dir, "bundle.part01"), "wb") as handle:
                handle.write(part1)
            plan = self._multipart_plan(server.base_url, target_dir, part0, part1)
            downloader.ResourceDownloader(plan).execute_downloads()

        self.assertEqual(requests_seen, [])
        with open(os.path.join(target_dir, "bundle.archive"), "rb") as archive_file:
            self.assertEqual(archive_file.read(), part0 + part1)
        self.assertFalse(os.path.exists(os.path.join(target_dir, "bundle.part00")))
        self.assertFalse(os.path.exists(os.path.join(target_dir, "bundle.part01")))

    def test_part_with_wrong_sha_is_redownloaded(self):
        part0 = b"GOOD0" * 500
        part1 = b"GOOD1" * 500
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                payload = part0 if self.path.endswith("part00") else part1
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            target_dir = os.path.join(self.tmp_dir, "bundle_redownload")
            os.makedirs(target_dir, exist_ok=True)
            with open(os.path.join(target_dir, "bundle.part00"), "wb") as handle:
                handle.write(b"WRONG" * 100)
            with open(os.path.join(target_dir, "bundle.part01"), "wb") as handle:
                handle.write(part1)
            plan = self._multipart_plan(server.base_url, target_dir, part0, part1)
            downloader.ResourceDownloader(plan).execute_downloads()

        self.assertEqual(requests_seen, ["/bundle.tar.part00"])
        with open(os.path.join(target_dir, "bundle.archive"), "rb") as archive_file:
            self.assertEqual(archive_file.read(), part0 + part1)

    def test_existing_archive_skips_multipart(self):
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        with _ServerContext(Handler) as server:
            target_dir = os.path.join(self.tmp_dir, "bundle_existing")
            os.makedirs(target_dir, exist_ok=True)
            archive_path = os.path.join(target_dir, "bundle.archive")
            with open(archive_path, "wb") as archive_file:
                archive_file.write(b"existing-archive")
            plan = self._multipart_plan(server.base_url, target_dir, b"P0", b"P1")
            downloader.ResourceDownloader(plan).execute_downloads()

        self.assertEqual(requests_seen, [])
        with open(archive_path, "rb") as archive_file:
            self.assertEqual(archive_file.read(), b"existing-archive")
        self.assertFalse(os.path.exists(os.path.join(target_dir, "bundle.part00")))


class HttpClientDnsTests(unittest.TestCase):
    """Tests for DNS timeout and cancellation."""

    def test_resolve_host_timeout(self):
        def slow_getaddrinfo(*args, **kwargs):
            time.sleep(2.0)
            return []

        with mock.patch.object(http_client.socket, "getaddrinfo", side_effect=slow_getaddrinfo):
            started = time.monotonic()
            with self.assertRaises(DnsResolutionError) as context:
                resolve_host("slow.invalid", timeout=0.15)
            self.assertLess(time.monotonic() - started, 1.0)
        self.assertIn("Check your internet connection", str(context.exception))

    def test_resolve_host_cancel(self):
        def slow_getaddrinfo(*args, **kwargs):
            time.sleep(2.0)
            return []

        cancel_event = threading.Event()
        cancel_event.set()
        with mock.patch.object(http_client.socket, "getaddrinfo", side_effect=slow_getaddrinfo):
            started = time.monotonic()
            with self.assertRaises(OperationCancelled):
                resolve_host("slow.invalid", timeout=2.0, cancel_event=cancel_event)
            self.assertLess(time.monotonic() - started, 0.5)


class ManifestCacheTests(unittest.TestCase):
    """Tests for manifest conditional GET, cache and offline fallback."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        self._saved = {
            "MANIFEST_FETCH_ATTEMPTS": config_reader.MANIFEST_FETCH_ATTEMPTS,
            "MANIFEST_RETRY_BASE_DELAY": config_reader.MANIFEST_RETRY_BASE_DELAY,
            "MANIFEST_RETRY_MAX_DELAY": config_reader.MANIFEST_RETRY_MAX_DELAY,
            "MANIFEST_READ_TIMEOUT": config_reader.MANIFEST_READ_TIMEOUT,
        }
        config_reader.MANIFEST_FETCH_ATTEMPTS = 2
        config_reader.MANIFEST_RETRY_BASE_DELAY = 0.05
        config_reader.MANIFEST_RETRY_MAX_DELAY = 0.1

    def tearDown(self):
        for key, value in self._saved.items():
            setattr(config_reader, key, value)
        self._tmp.cleanup()

    def _write_service_config(self, manifest_url, assets=None):
        path = os.path.join(self.base_dir, "service_config.json")
        with open(path, "w", encoding="utf-8") as config_file:
            json.dump({
                "manifest_url": manifest_url,
                "target_folder_name": "ExaCoreAi",
                "runtimes": {},
                "assets": assets or [],
            }, config_file)
        return path

    def test_conditional_get_and_offline_fallback(self):
        manifest_payload = {
            "runtimes": {},
            "assets": {
                "demo": {"Universal": {"Universal": {"url": "http://example.invalid/demo", "sha256": "a" * 64}}}
            },
        }
        etag = '"manifest-etag-1"'
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                request_etag = self.headers.get("If-None-Match")
                requests_seen.append(request_etag)
                if request_etag == etag:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return
                body = json.dumps(manifest_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("ETag", etag)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        server = _ServerContext(Handler)
        with server:
            config_path = self._write_service_config(server.base_url + "/exa_manifest.json")
            with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                first = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(first.manifest, manifest_payload)
                self.assertFalse(first.manifest_from_cache)
                self.assertTrue(os.path.isfile(first.manifest_cache_path))

                second = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(second.manifest, manifest_payload)
                self.assertTrue(second.manifest_from_cache)
                self.assertEqual(second.warnings, [])

        # Server stopped: offline fallback must use the cached manifest with a clear message
        with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
            offline = config_reader.ConfigReader(self.base_dir)
            self.assertEqual(offline.manifest, manifest_payload)
            self.assertTrue(offline.manifest_from_cache)
            self.assertIsNotNone(offline.manifest_error)
            self.assertTrue(any("No internet connection" in warning for warning in offline.warnings))

        self.assertEqual(requests_seen, [None, etag])

    def test_offline_without_cache_and_missing_component_raises_clear_error(self):
        closed_server = _ServerContext(_NoOpHandler)
        dead_url = closed_server.base_url + "/exa_manifest.json"
        closed_server.server.server_close()

        config_path = self._write_service_config(
            dead_url,
            assets=[{
                "name": "missing_asset",
                "version": "1.0.0",
                "target_subfolder": "models/missing_asset",
                "required_files": ["model.onnx"],
            }],
        )
        with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
            reader = config_reader.ConfigReader(self.base_dir)
            self.assertEqual(reader.manifest, {})
            self.assertIsNotNone(reader.manifest_error)
            with self.assertRaises(RuntimeError) as context:
                reader.get_installation_plan()
            message = str(context.exception)
            self.assertIn("No internet connection", message)
            self.assertIn("missing_asset", message)

    def test_conditional_get_and_offline_fallback_with_urllib(self):
        manifest_payload = {
            "runtimes": {},
            "assets": {
                "demo": {"Universal": {"Universal": {"url": "http://example.invalid/demo", "sha256": "a" * 64}}}
            },
        }
        etag = '"urllib-etag"'
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                request_etag = self.headers.get("If-None-Match")
                requests_seen.append(request_etag)
                if request_etag == etag:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return
                body = json.dumps(manifest_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("ETag", etag)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            config_path = self._write_service_config(server.base_url + "/exa_manifest.json")
            with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path), \
                    mock.patch.object(http_client, "requests", None):
                first = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(first.manifest, manifest_payload)
                self.assertFalse(first.manifest_from_cache)
                self.assertTrue(os.path.isfile(first.manifest_cache_path))
                second = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(second.manifest, manifest_payload)
                self.assertTrue(second.manifest_from_cache)
                self.assertEqual(second.warnings, [])
        self.assertEqual(requests_seen, [None, etag])

    def test_cancel_during_manifest_fetch_raises_operation_cancelled(self):
        config_reader.MANIFEST_READ_TIMEOUT = 0.4
        config_reader.MANIFEST_FETCH_ATTEMPTS = 3
        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                release.wait(3.0)

        cancel_event = threading.Event()
        timer = threading.Timer(0.1, cancel_event.set)
        timer.start()
        try:
            with _ServerContext(Handler) as server:
                config_path = self._write_service_config(server.base_url + "/exa_manifest.json")
                with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                    started = time.monotonic()
                    with self.assertRaises(OperationCancelled):
                        config_reader.ConfigReader(self.base_dir, cancel_event=cancel_event)
                    elapsed = time.monotonic() - started
        finally:
            timer.cancel()
            release.set()
        self.assertLess(elapsed, 2.0)

    def test_cancel_during_manifest_retry_backoff(self):
        config_reader.MANIFEST_FETCH_ATTEMPTS = 3
        config_reader.MANIFEST_RETRY_BASE_DELAY = 5.0
        config_reader.MANIFEST_RETRY_MAX_DELAY = 5.0
        config_reader.MANIFEST_READ_TIMEOUT = 2.0

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()

        cancel_event = threading.Event()
        timer = threading.Timer(0.2, cancel_event.set)
        timer.start()
        try:
            with _ServerContext(Handler) as server:
                config_path = self._write_service_config(server.base_url + "/exa_manifest.json")
                with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                    started = time.monotonic()
                    with self.assertRaises(OperationCancelled):
                        config_reader.ConfigReader(self.base_dir, cancel_event=cancel_event)
                    elapsed = time.monotonic() - started
        finally:
            timer.cancel()
        self.assertLess(elapsed, 1.5)


class ConfigReaderOfflinePlanTests(unittest.TestCase):
    """Tests for offline plans from cached manifests, local completion and HTTP failures."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base_dir = self._tmp.name
        self._saved = {
            "MANIFEST_FETCH_ATTEMPTS": config_reader.MANIFEST_FETCH_ATTEMPTS,
            "MANIFEST_RETRY_BASE_DELAY": config_reader.MANIFEST_RETRY_BASE_DELAY,
            "MANIFEST_RETRY_MAX_DELAY": config_reader.MANIFEST_RETRY_MAX_DELAY,
            "MANIFEST_READ_TIMEOUT": config_reader.MANIFEST_READ_TIMEOUT,
        }
        config_reader.MANIFEST_FETCH_ATTEMPTS = 2
        config_reader.MANIFEST_RETRY_BASE_DELAY = 0.05
        config_reader.MANIFEST_RETRY_MAX_DELAY = 0.1
        config_reader.MANIFEST_READ_TIMEOUT = 0.5

    def tearDown(self):
        for key, value in self._saved.items():
            setattr(config_reader, key, value)
        self._tmp.cleanup()

    def _asset_declaration(self):
        return [{
            "name": "demo_asset",
            "version": "1.0.0",
            "manifest_version": "Universal",
            "type": "inpainting",
            "target_subfolder": "models/demo_asset",
            "required_files": ["model.bin"],
        }]

    def _write_local_config(self, data):
        core_dir = os.path.join(self.base_dir, "ExaCoreAi")
        os.makedirs(core_dir, exist_ok=True)
        path = os.path.join(core_dir, "local_config.json")
        with open(path, "w", encoding="utf-8") as config_file:
            json.dump(data, config_file)
        return path

    def test_offline_with_cache_returns_pending_job_and_downloader_fails_clearly(self):
        payload = b"cached-manifest-asset"
        manifest_payload = {
            "runtimes": {},
            "assets": {
                "demo_asset": {
                    "Universal": {
                        "url": "",
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                }
            },
        }
        state = {"requests": 0}

        class ManifestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                state["requests"] += 1
                body = json.dumps(manifest_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        with _ServerContext(ManifestHandler) as server:
            dead_download_base = _closed_local_url()
            manifest_payload["assets"]["demo_asset"]["Universal"]["url"] = (
                dead_download_base + "/demo_asset.tar"
            )
            config_path = _write_service_config(
                self.base_dir,
                server.base_url + "/exa_manifest.json",
                assets=self._asset_declaration(),
            )
            with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                online = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(online.manifest, manifest_payload)
                self.assertFalse(online.manifest_from_cache)
                self.assertEqual(state["requests"], 1)

        with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
            offline = config_reader.ConfigReader(self.base_dir)
            self.assertEqual(offline.manifest, manifest_payload)
            self.assertTrue(offline.manifest_from_cache)
            self.assertTrue(any(
                "No internet connection: using the saved update list" in warning
                for warning in offline.warnings
            ))
            plan = offline.get_installation_plan()

        self.assertTrue(plan["manifest_from_cache"])
        asset_jobs = [job for job in plan["jobs"] if job["type"] == "asset"]
        self.assertEqual(len(asset_jobs), 1)
        job = asset_jobs[0]
        self.assertTrue(job["pending"])
        self.assertEqual(job["download_url"], dead_download_base + "/demo_asset.tar")

        with mock.patch.multiple(
            downloader,
            MAX_FILE_ATTEMPTS=1,
            RETRY_BASE_DELAY=0.05,
            RETRY_MAX_DELAY=0.1,
            READ_TIMEOUT=0.5,
        ):
            with self.assertRaises(InstallerError) as context:
                downloader.ResourceDownloader(plan).execute_downloads()
        self.assertEqual(context.exception.category, "network")
        self.assertIn("demo_asset", str(context.exception))
        self.assertIn("Download failed", str(context.exception))
        self.assertIn("Check your internet connection", str(context.exception))
        self.assertFalse(os.path.exists(
            os.path.join(job["target_path"], "demo_asset.archive")
        ))

    def test_offline_without_cache_all_complete_warns_and_uses_runtime_defaults(self):
        dead_base = _closed_local_url()
        config_path = _write_service_config(
            self.base_dir,
            dead_base + "/exa_manifest.json",
            runtimes={
                "py": {
                    "engine": "python",
                    "version": "3.11.1",
                    "target_subfolder": "runtimes/py",
                    "dependencies": [],
                }
            },
            assets=self._asset_declaration(),
        )
        core_dir = os.path.join(self.base_dir, "ExaCoreAi")
        runtime_dir = os.path.join(core_dir, "runtimes", "py")
        bin_dir = os.path.join(runtime_dir, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        stub_python = os.path.join(bin_dir, "python3")
        with open(stub_python, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\nexit 0\n")
        asset_dir = os.path.join(core_dir, "models", "demo_asset")
        os.makedirs(asset_dir, exist_ok=True)
        with open(os.path.join(asset_dir, "model.bin"), "wb") as handle:
            handle.write(b"installed-model")
        self._write_local_config({
            "schema_version": 1,
            "install_path": core_dir,
            "runtimes": {
                "py": {
                    "version": "3.11.1",
                    "executable": stub_python,
                    "deps_hash": compute_deps_hash([]),
                    "dependencies": [],
                    "installed_packages": {},
                }
            },
            "assets": {},
            "consumers": {},
        })

        with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
            reader = config_reader.ConfigReader(self.base_dir)
            self.assertEqual(reader.manifest, {})
            self.assertIsNotNone(reader.manifest_error)
            self.assertFalse(reader.manifest_from_cache)
            plan = reader.get_installation_plan()

        self.assertTrue(plan["jobs"])
        self.assertTrue(all(job["pending"] is False for job in plan["jobs"]))
        self.assertTrue(all(job["skip_download"] is True for job in plan["jobs"]))
        self.assertTrue(any(
            "No internet connection: the local check confirms" in warning
            for warning in reader.warnings
        ))
        runtime_job = [job for job in plan["jobs"] if job["type"] == "runtime"][0]
        self.assertEqual(runtime_job["args"], ["-m", "pip", "install"])
        self.assertEqual(runtime_job["package_manager"], "pip")
        self.assertIsNone(runtime_job["download_url"])

    def test_manifest_404_not_retried_without_cache(self):
        request_count = {"n": 0}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                request_count["n"] += 1
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        with _ServerContext(Handler) as server:
            config_path = _write_service_config(
                self.base_dir,
                server.base_url + "/exa_manifest.json",
                assets=self._asset_declaration(),
            )
            with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                reader = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(request_count["n"], 1)
                self.assertEqual(reader.manifest, {})
                self.assertEqual(reader.manifest_http_status, 404)
                self.assertFalse(reader.manifest_from_cache)
                self.assertEqual(reader.warnings, [])
                with self.assertRaises(RuntimeError) as context:
                    reader.get_installation_plan()
            message = str(context.exception)
            self.assertIn("HTTP 404", message)
            self.assertIn("demo_asset", message)

    def test_manifest_404_with_cache_uses_cache_and_reports_http_status(self):
        manifest_payload = {"runtimes": {}, "assets": {}}
        state = {"mode": "ok", "requests": 0}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                state["requests"] += 1
                if state["mode"] == "404":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps(manifest_payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("ETag", '"manifest-v1"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            config_path = _write_service_config(
                self.base_dir,
                server.base_url + "/exa_manifest.json",
            )
            with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                first = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(first.manifest, manifest_payload)
                self.assertEqual(state["requests"], 1)
                state["mode"] = "404"
                second = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(state["requests"], 2)
                self.assertEqual(second.manifest, manifest_payload)
                self.assertTrue(second.manifest_from_cache)
                self.assertEqual(second.manifest_http_status, 404)
                warnings = "\n".join(second.warnings)
                self.assertIn("HTTP 404", warnings)
                self.assertIn("using the saved list", warnings)

    def test_manifest_malformed_json_with_single_attempt_reports_error(self):
        request_count = {"n": 0}
        config_reader.MANIFEST_FETCH_ATTEMPTS = 1

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                request_count["n"] += 1
                body = b"{not valid json"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        with _ServerContext(Handler) as server:
            config_path = _write_service_config(
                self.base_dir,
                server.base_url + "/exa_manifest.json",
                assets=self._asset_declaration(),
            )
            with mock.patch.object(config_reader, "get_service_config_path", lambda: config_path):
                reader = config_reader.ConfigReader(self.base_dir)
                self.assertEqual(request_count["n"], 1)
                self.assertEqual(reader.manifest, {})
                self.assertIsNotNone(reader.manifest_error)
                self.assertIn("not valid", reader.manifest_error)
                self.assertIsNone(reader.manifest_http_status)
                with self.assertRaises(RuntimeError) as context:
                    reader.get_installation_plan()
            message = str(context.exception)
            self.assertIn("No internet connection and no saved update list", message)
            self.assertIn("demo_asset", message)


class OrchestratorTests(unittest.TestCase):
    """Tests for terminal status semantics, lock release and logging."""

    def _drain(self, instance):
        items = []
        while not instance.message_queue.empty():
            items.append(instance.message_queue.get_nowait())
        return items

    def test_finished_status_and_lock_release(self):
        class StubReader:
            def __init__(self, base_path, cancel_event=None, message_queue=None, log=None):
                self.base_path = base_path

            def get_installation_plan(self, force=False):
                return {
                    "global_target_dir": os.path.join(self.base_path, "ExaCoreAi"),
                    "op_prefix": "test",
                    "jobs": [],
                }

        with tempfile.TemporaryDirectory() as tmp:
            instance = orchestrator.Orchestrator(tmp)
            with mock.patch.object(orchestrator, "ConfigReader", StubReader):
                instance._run_pipeline()
            items = self._drain(instance)
            self.assertEqual(items[-1][0], "FINISHED")
            self.assertTrue(os.path.isfile(instance.log.path))
            from exa_core_ai.pure.file_lock import is_lock_acquired
            from exa_core_ai.pure.paths import get_install_lock_path
            self.assertFalse(is_lock_acquired(get_install_lock_path(tmp)))

    def test_cancel_emits_single_cancelled_status(self):
        class CancelReader:
            def __init__(self, base_path, cancel_event=None, message_queue=None, log=None):
                pass

            def get_installation_plan(self, force=False):
                raise OperationCancelled("Operation cancelled.")

        with tempfile.TemporaryDirectory() as tmp:
            instance = orchestrator.Orchestrator(tmp)
            with mock.patch.object(orchestrator, "ConfigReader", CancelReader):
                instance._run_pipeline()
            items = self._drain(instance)
            cancelled = [item for item in items if item[0] == "CANCELLED"]
            self.assertEqual(len(cancelled), 1)
            self.assertEqual(cancelled[0][1], "Operation cancelled.")
            self.assertFalse(any(item[0] == "ERROR" for item in items))

    def test_unexpected_error_is_logged_and_reported(self):
        class ErrorReader:
            def __init__(self, base_path, cancel_event=None, message_queue=None, log=None):
                pass

            def get_installation_plan(self, force=False):
                raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as tmp:
            instance = orchestrator.Orchestrator(tmp)
            with mock.patch.object(orchestrator, "ConfigReader", ErrorReader):
                instance._run_pipeline()
            items = self._drain(instance)
            self.assertEqual(items[-1][0], "ERROR")
            self.assertEqual(items[-1][1], "boom")
            with open(instance.log.path, "r", encoding="utf-8") as log_file:
                self.assertIn("boom", log_file.read())

    def test_cancel_before_start_emits_single_cancelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            instance = orchestrator.Orchestrator(tmp)
            instance.request_cancel()
            self.assertEqual(self._drain(instance), [])
            with mock.patch.object(orchestrator, "ConfigReader") as reader_class:
                instance._run_pipeline()
            reader_class.assert_not_called()
            items = self._drain(instance)
            cancelled = [item for item in items if item[0] == "CANCELLED"]
            self.assertEqual(len(cancelled), 1)
            self.assertEqual(cancelled[0][1], "Operation cancelled.")
            self.assertFalse(any(item[0] == "ERROR" for item in items))

    def test_cancel_during_manifest_fetch_emits_single_cancelled(self):
        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                release.wait(3.0)

        saved = {
            "MANIFEST_READ_TIMEOUT": config_reader.MANIFEST_READ_TIMEOUT,
            "MANIFEST_FETCH_ATTEMPTS": config_reader.MANIFEST_FETCH_ATTEMPTS,
            "MANIFEST_RETRY_BASE_DELAY": config_reader.MANIFEST_RETRY_BASE_DELAY,
            "MANIFEST_RETRY_MAX_DELAY": config_reader.MANIFEST_RETRY_MAX_DELAY,
        }
        config_reader.MANIFEST_READ_TIMEOUT = 0.4
        config_reader.MANIFEST_FETCH_ATTEMPTS = 3
        config_reader.MANIFEST_RETRY_BASE_DELAY = 0.05
        config_reader.MANIFEST_RETRY_MAX_DELAY = 0.1
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with _ServerContext(Handler) as server:
                    config_path = _write_service_config(
                        tmp,
                        server.base_url + "/exa_manifest.json",
                    )
                    with mock.patch.object(
                        config_reader, "get_service_config_path", lambda: config_path
                    ):
                        instance = orchestrator.Orchestrator(tmp)
                        instance.start_installation_async()
                        time.sleep(0.15)
                        instance.request_cancel()
                        instance.thread.join(timeout=5.0)
                        items = self._drain(instance)
        finally:
            release.set()
            for key, value in saved.items():
                setattr(config_reader, key, value)
        self.assertFalse(instance.is_alive())
        cancelled = [item for item in items if item[0] == "CANCELLED"]
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0][1], "Operation cancelled.")
        self.assertFalse(any(item[0] == "ERROR" for item in items))

    def test_lock_occupied_emits_error(self):
        if os.name == "nt":
            self.skipTest("fcntl-based lock test")
        import fcntl

        from exa_core_ai.pure.paths import get_install_lock_path

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = get_install_lock_path(tmp)
            os.makedirs(os.path.dirname(lock_path), exist_ok=True)
            descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                instance = orchestrator.Orchestrator(tmp)
                instance._run_pipeline()
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)
            items = self._drain(instance)
            with open(instance.log.path, "r", encoding="utf-8") as log_file:
                log_text = log_file.read()
        self.assertEqual(items[-1][0], "ERROR")
        self.assertEqual(
            items[-1][1],
            "Another ExaCoreAi installation is already in progress.",
        )
        self.assertIn(
            "Another ExaCoreAi installation is already in progress.",
            log_text,
        )

    def test_resync_failure_does_not_mask_original_error(self):
        class ErrorReader:
            def __init__(self, base_path, cancel_event=None, message_queue=None, log=None):
                pass

            def get_installation_plan(self, force=False):
                raise RuntimeError("original failure")

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "ExaCoreAi"), exist_ok=True)
            instance = orchestrator.Orchestrator(tmp)
            with mock.patch.object(orchestrator, "ConfigReader", ErrorReader), \
                    mock.patch.object(
                        local_config_writer.LocalConfigWriter,
                        "resync_from_disk",
                        side_effect=RuntimeError("resync boom"),
                    ):
                instance._run_pipeline()
            items = self._drain(instance)
            with open(instance.log.path, "r", encoding="utf-8") as log_file:
                log_text = log_file.read()
        self.assertEqual(items[-1][0], "ERROR")
        self.assertEqual(items[-1][1], "original failure")
        self.assertIn("original failure", log_text)
        self.assertIn("Traceback (most recent call last)", log_text)
        self.assertIn("Post-failure resync failed: resync boom", log_text)


class DependencyManagerTests(unittest.TestCase):
    """Tests for pip subprocess reading, cancellation and stall watchdog."""

    def _make_manager(self, cancel_event=None, message_queue=None, log=None):
        profile = mock.Mock(os_type="linux", compute_backend="cpu")
        with mock.patch.object(
            dependency_manager.ProGraphicScanner, "get_system_profile", return_value=profile
        ):
            return dependency_manager.DependencyManager(
                {"jobs": []},
                cancel_event=cancel_event,
                message_queue=message_queue,
                log=log,
            )

    def test_pip_output_is_read_and_mapped(self):
        messages = queue.Queue()
        manager = self._make_manager(message_queue=messages)
        returncode, recent_logs = manager._run_pip_install(
            sys.executable,
            ["-c", "print('Collecting demo-pkg'); print('Downloading demo-pkg-1.0.whl')"],
            [],
            ["ignored_package_arg"],
            dict(os.environ, PYTHONIOENCODING="utf-8"),
            "demo-pkg",
            1,
            1,
            0.0,
        )
        self.assertEqual(returncode, 0)
        self.assertTrue(any("Collecting demo-pkg" in line for line in recent_logs))
        emitted = []
        while not messages.empty():
            emitted.append(messages.get_nowait())
        self.assertTrue(any("downloading demo-pkg" in item[1] for item in emitted))

    def test_pip_cancel_terminates_process(self):
        cancel_event = threading.Event()
        manager = self._make_manager(cancel_event=cancel_event)
        timer = threading.Timer(0.2, cancel_event.set)
        timer.start()
        started = time.monotonic()
        try:
            with self.assertRaises(OperationCancelled):
                manager._run_pip_install(
                    sys.executable,
                    ["-c", "import time; time.sleep(30)"],
                    [],
                    [],
                    dict(os.environ, PYTHONIOENCODING="utf-8"),
                    "demo",
                    1,
                    1,
                    0.0,
                )
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - started, 5.0)

    def test_pip_stall_watchdog_raises(self):
        manager = self._make_manager()
        saved_timeout = dependency_manager.PIP_STALL_TIMEOUT
        dependency_manager.PIP_STALL_TIMEOUT = 0.5
        try:
            started = time.monotonic()
            with self.assertRaises(NetworkTimeoutError):
                manager._run_pip_install(
                    sys.executable,
                    ["-c", "import time; time.sleep(30)"],
                    [],
                    [],
                    dict(os.environ, PYTHONIOENCODING="utf-8"),
                    "demo",
                    1,
                    1,
                    0.0,
                )
            self.assertLess(time.monotonic() - started, 5.0)
        finally:
            dependency_manager.PIP_STALL_TIMEOUT = saved_timeout

    def test_pip_failure_returns_code_and_logs_all_lines(self):
        log = _ListLog()
        manager = self._make_manager(log=log)
        script = (
            "import sys; print('first-line'); print('second-line'); sys.exit(3)"
        )
        returncode, recent_logs = manager._run_pip_install(
            sys.executable,
            ["-c", script],
            [],
            [],
            dict(os.environ, PYTHONIOENCODING="utf-8"),
            "demo-pkg",
            1,
            1,
            0.0,
        )
        self.assertEqual(returncode, 3)
        self.assertIn("first-line", recent_logs)
        self.assertIn("second-line", recent_logs)
        logged_text = "\n".join(message for _level, message in log.entries)
        self.assertIn("first-line", logged_text)
        self.assertIn("second-line", logged_text)
        self.assertTrue(any("demo-pkg" in message for _level, message in log.entries))

    def test_pip_network_args_are_forwarded_to_pip(self):
        manager = self._make_manager()
        script = "import sys; print('ARGV::' + '|'.join(sys.argv[1:]))"
        returncode, recent_logs = manager._run_pip_install(
            sys.executable,
            ["-c", script],
            ["--extra-flag"],
            ["demo-pkg"],
            dict(os.environ, PYTHONIOENCODING="utf-8"),
            "demo-pkg",
            1,
            1,
            0.0,
        )
        self.assertEqual(returncode, 0)
        argv_lines = [line for line in recent_logs if line.startswith("ARGV::")]
        self.assertEqual(len(argv_lines), 1)
        expected_tail = dependency_manager.PIP_NETWORK_ARGS + ["--extra-flag", "demo-pkg"]
        self.assertEqual(argv_lines[0], "ARGV::" + "|".join(expected_tail))

    def test_execute_installations_resolves_local_executable_without_manifest_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime_dir = os.path.join(tmp, "runtimes", "py")
            bin_dir = os.path.join(runtime_dir, "bin")
            os.makedirs(bin_dir, exist_ok=True)
            stub_executable = os.path.join(bin_dir, "python3")
            with open(stub_executable, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\nexit 0\n")
            plan = {
                "jobs": [{
                    "type": "runtime",
                    "name": "py",
                    "profile_id": "py",
                    "engine": "python",
                    "version": "3.11.1",
                    "target_path": runtime_dir,
                    "executable": None,
                    "args": ["-m", "pip", "install"],
                    "package_manager": "pip",
                    "dependencies": ["demo-pkg"],
                    "dependencies_to_install": ["demo-pkg"],
                    "skip_dependencies": False,
                    "pending": True,
                }]
            }
            profile = mock.Mock(os_type="linux", compute_backend="cpu")
            with mock.patch.object(
                dependency_manager.ProGraphicScanner,
                "get_system_profile",
                return_value=profile,
            ):
                manager = dependency_manager.DependencyManager(plan)
                fake_run = mock.Mock(return_value=(0, []))
                manager._run_pip_install = fake_run
                manager.execute_installations()
            self.assertEqual(fake_run.call_count, 1)
            call_args = fake_run.call_args.args
            self.assertEqual(
                os.path.normpath(call_args[0]),
                os.path.normpath(stub_executable),
            )
            self.assertEqual(call_args[1], ["-m", "pip", "install"])
            self.assertEqual(call_args[3], ["demo-pkg"])
            self.assertEqual(plan["resolved_dependencies"]["py"], ["demo-pkg"])


class ExtractorTests(unittest.TestCase):
    """Tests for file-by-file extraction progress and cancellation."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _make_archive(self, target_dir):
        os.makedirs(target_dir, exist_ok=True)
        source_dir = os.path.join(self.tmp_dir, "source_files")
        os.makedirs(source_dir, exist_ok=True)
        for name in ("a.txt", "b.txt"):
            with open(os.path.join(source_dir, name), "w", encoding="utf-8") as handle:
                handle.write(name)
        archive_path = os.path.join(target_dir, "bundle.tar")
        with tarfile.open(archive_path, "w") as archive:
            for name in ("a.txt", "b.txt"):
                archive.add(os.path.join(source_dir, name), arcname=name)
        return archive_path

    def test_extraction_emits_progress_and_ignores_part_files(self):
        target_dir = os.path.join(self.tmp_dir, "bundle_target")
        archive_path = self._make_archive(target_dir)
        with open(archive_path + ".part", "wb") as part_file:
            part_file.write(b"partial")
        self.assertEqual(extractor.ResourceExtractor._collect_archives(target_dir), [archive_path])

        messages = queue.Queue()
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["a.txt", "b.txt"],
            "skip_download": False,
        }]}
        extractor.ResourceExtractor(plan, message_queue=messages).execute_extractions()

        for name in ("a.txt", "b.txt"):
            self.assertTrue(os.path.isfile(os.path.join(target_dir, name)))
        collected = []
        while not messages.empty():
            collected.append(messages.get_nowait())
        self.assertTrue(any("Extracting bundle" in item[1] for item in collected))
        self.assertTrue(any(isinstance(item[2], float) and 0.0 <= item[2] <= 1.0 for item in collected))

    def test_extraction_cancel_raises_operation_cancelled(self):
        target_dir = os.path.join(self.tmp_dir, "bundle_cancelled")
        self._make_archive(target_dir)
        cancel_event = threading.Event()
        cancel_event.set()
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["a.txt"],
            "skip_download": False,
        }]}
        with self.assertRaises(OperationCancelled):
            extractor.ResourceExtractor(plan, cancel_event=cancel_event).execute_extractions()
        self.assertFalse(os.path.isfile(os.path.join(target_dir, "a.txt")))

    def test_zip_extraction_normalizes_wrapper_and_emits_progress(self):
        target_dir = os.path.join(self.tmp_dir, "zip_bundle")
        os.makedirs(target_dir, exist_ok=True)
        archive_path = os.path.join(target_dir, "bundle.zip")
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("wrapper/a.txt", "a")
            archive.writestr("wrapper/b.txt", "b")
        messages = queue.Queue()
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["a.txt", "b.txt"],
            "skip_download": False,
        }]}
        extractor.ResourceExtractor(plan, message_queue=messages).execute_extractions()

        for name in ("a.txt", "b.txt"):
            self.assertTrue(os.path.isfile(os.path.join(target_dir, name)))
        self.assertFalse(os.path.exists(os.path.join(target_dir, "wrapper")))
        self.assertFalse(os.path.exists(archive_path))
        collected = []
        while not messages.empty():
            collected.append(messages.get_nowait())
        self.assertTrue(any("Extracting bundle" in item[1] for item in collected))
        self.assertTrue(any(isinstance(item[2], float) and 0.0 <= item[2] <= 1.0 for item in collected))

    def test_tar_path_traversal_is_rejected(self):
        target_dir = os.path.join(self.tmp_dir, "tar_traversal")
        os.makedirs(target_dir, exist_ok=True)
        archive_path = os.path.join(target_dir, "evil.tar")
        with tarfile.open(archive_path, "w") as archive:
            info = tarfile.TarInfo("../escaped.txt")
            payload = b"evil"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["escaped.txt"],
            "skip_download": False,
        }]}
        with self.assertRaises(RuntimeError) as context:
            extractor.ResourceExtractor(plan).execute_extractions()
        self.assertIn("Unsafe path in archive", str(context.exception))
        self.assertFalse(os.path.exists(os.path.join(self.tmp_dir, "escaped.txt")))
        self.assertFalse(any(
            name.startswith(".staging_") for name in os.listdir(self.tmp_dir)
        ))

    def test_tar_symlink_escape_is_rejected(self):
        target_dir = os.path.join(self.tmp_dir, "tar_symlink")
        os.makedirs(target_dir, exist_ok=True)
        archive_path = os.path.join(target_dir, "evil_link.tar")
        with tarfile.open(archive_path, "w") as archive:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../outside_file"
            archive.addfile(info)
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["link"],
            "skip_download": False,
        }]}
        with self.assertRaises(RuntimeError) as context:
            extractor.ResourceExtractor(plan).execute_extractions()
        self.assertIn("Unsafe link in archive", str(context.exception))
        self.assertFalse(os.path.exists(os.path.join(target_dir, "link")))

    def test_zip_path_traversal_is_rejected(self):
        target_dir = os.path.join(self.tmp_dir, "zip_traversal")
        os.makedirs(target_dir, exist_ok=True)
        archive_path = os.path.join(target_dir, "evil.zip")
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("../escaped_zip.txt", "evil")
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["escaped_zip.txt"],
            "skip_download": False,
        }]}
        with self.assertRaises(RuntimeError) as context:
            extractor.ResourceExtractor(plan).execute_extractions()
        self.assertIn("Unsafe path in archive", str(context.exception))
        self.assertFalse(os.path.exists(os.path.join(self.tmp_dir, "escaped_zip.txt")))

    def test_cancel_between_members_cleans_staging(self):
        target_dir = os.path.join(self.tmp_dir, "cancel_mid")
        self._make_archive(target_dir)
        cancel_event = threading.Event()
        plan = {"jobs": [{
            "type": "asset",
            "name": "bundle",
            "target_path": target_dir,
            "required_files": ["a.txt"],
            "skip_download": False,
        }]}
        instance = extractor.ResourceExtractor(plan, cancel_event=cancel_event)
        original_emit = instance._emit

        def emit_and_cancel(message, progress=-1.0):
            original_emit(message, progress)
            if str(message).startswith("Extracting bundle"):
                cancel_event.set()

        instance._emit = emit_and_cancel
        with self.assertRaises(OperationCancelled):
            instance.execute_extractions()
        self.assertFalse(os.path.isfile(os.path.join(target_dir, "a.txt")))
        self.assertFalse(os.path.isfile(os.path.join(target_dir, "b.txt")))
        self.assertEqual(
            [name for name in os.listdir(self.tmp_dir) if name.startswith(".staging_")],
            [],
        )


class HardwareScannerPolicyTests(unittest.TestCase):
    """Profilo hardware multipiattaforma, ExecutionPolicy e pin dipendenze per piattaforma."""

    def setUp(self):
        ProGraphicScanner.clear_cache()

    def tearDown(self):
        ProGraphicScanner.clear_cache()

    def test_hardware_profile_positional_backcompat_and_to_dict(self):
        profile = HardwareProfile('linux', 'cpu')
        self.assertEqual(profile.os_type, 'linux')
        self.assertEqual(profile.compute_backend, 'cpu')
        data = profile.to_dict()
        self.assertEqual(data['arch'], 'unknown')
        self.assertFalse(data['unified_memory'])
        self.assertEqual(data['device_id'], 0)

    def test_windows_registry_vram_map_qword_and_binary(self):
        import types

        subkeys = ['Properties', '0000', '0001', '0002', '0003']
        values = {
            ('0000', 'DriverDesc'): 'Intel(R) UHD Graphics',
            ('0000', 'HardwareInformation.qwMemorySize'): 1073741824,
            ('0001', 'DriverDesc'): 'AMD Radeon RX 6800 XT',
            ('0001', 'HardwareInformation.qwMemorySize'): (16384 * 1024 * 1024).to_bytes(8, 'little'),
            ('0002', 'DriverDesc'): 'Zero VRAM GPU',
            ('0002', 'HardwareInformation.qwMemorySize'): 0,
            ('0003', 'DriverDesc'): 'No Size GPU',
        }
        fake = types.ModuleType('winreg')
        fake.HKEY_LOCAL_MACHINE = object()
        fake.KEY_READ = 1
        fake.OpenKey = lambda key, sub, reserved=0, access=0: (key, sub)
        fake.CloseKey = lambda key: None

        def _enum_key(key, index):
            if index >= len(subkeys):
                raise OSError('no more subkeys')
            return subkeys[index]

        def _query_value(key, name):
            sub = key[1].split('\\')[-1]
            if (sub, name) in values:
                return values[(sub, name)], 1
            raise OSError('missing value')

        fake.EnumKey = _enum_key
        fake.QueryValueEx = _query_value
        with mock.patch.dict(sys.modules, {'winreg': fake}):
            vram_map = ProGraphicScanner._windows_registry_vram_map()
        self.assertEqual(vram_map, {
            'intel(r) uhd graphics': 1024,
            'amd radeon rx 6800 xt': 16384,
        })

    def test_windows_powershell_json_multigpu_selects_discrete(self):
        payload = json.dumps([
            {'Name': 'Intel(R) UHD Graphics 620', 'AdapterRAM': 1073741824},
            {'Name': 'AMD Radeon RX 6600', 'AdapterRAM': 8 * 1024 * 1024 * 1024},
            {'Name': 'Microsoft Basic Display Adapter', 'AdapterRAM': 0},
        ])
        gpus = ProGraphicScanner._parse_windows_gpu_json(payload)
        self.assertEqual([g['name'] for g in gpus], [
            'Intel(R) UHD Graphics 620',
            'AMD Radeon RX 6600',
        ])
        self.assertEqual(gpus[1]['vram_mb'], 8192)
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='AMD64'), \
             mock.patch.object(ProGraphicScanner, '_windows_ram_mb', return_value=16384), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=0), \
             mock.patch.object(ProGraphicScanner, '_windows_registry_vram_map', return_value={}), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', return_value=payload):
            profile = ProGraphicScanner._scan_windows()
        self.assertEqual(profile.os_type, 'windows')
        self.assertEqual(profile.compute_backend, 'directml')
        self.assertEqual(profile.device_id, 1)
        self.assertEqual(profile.vram_total_mb, 8192)
        self.assertEqual(profile.ram_total_mb, 16384)
        self.assertIn('Radeon', profile.primary_gpu_name)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'DmlExecutionProvider')
        self.assertEqual(policy.device_id, 1)
        self.assertTrue(policy.disable_mem_pattern)
        self.assertFalse(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 2048)

        # AMD 16 GB con AdapterRAM troncato a 4095 MB: la VRAM reale arriva dal registro.
        payload_truncated = json.dumps([
            {'Name': 'Intel(R) UHD Graphics 620', 'AdapterRAM': 1073741824},
            {'Name': 'AMD Radeon RX 6800 XT', 'AdapterRAM': 4095 * 1024 * 1024},
        ])
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='AMD64'), \
             mock.patch.object(ProGraphicScanner, '_windows_ram_mb', return_value=32768), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=0), \
             mock.patch.object(ProGraphicScanner, '_windows_registry_vram_map',
                               return_value={'amd radeon rx 6800': 16384}), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', return_value=payload_truncated):
            profile = ProGraphicScanner._scan_windows()
        self.assertEqual(profile.compute_backend, 'directml')
        self.assertEqual(profile.device_id, 1)
        self.assertEqual(profile.vram_total_mb, 16384)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.max_tangent_size, 4096)

    def test_windows_cuda_valid_parses_vram_and_prefers_nvidia(self):
        # AdapterRAM uint32 troncato a 4095 MB; Intel a indice 0, NVIDIA RTX a indice 1.
        payload = json.dumps([
            {'Name': 'Intel(R) UHD Graphics', 'AdapterRAM': 1073741824},
            {'Name': 'NVIDIA GeForce RTX 4080', 'AdapterRAM': 4095 * 1024 * 1024},
        ])
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='AMD64'), \
             mock.patch.object(ProGraphicScanner, '_windows_ram_mb', return_value=32768), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=13000), \
             mock.patch.object(ProGraphicScanner, '_windows_registry_vram_map', return_value={}), \
             mock.patch.object(ProGraphicScanner, '_query_nvidia_vram_mb', return_value=16384), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', return_value=payload):
            profile = ProGraphicScanner._scan_windows()
        self.assertEqual(profile.compute_backend, 'cuda13')
        self.assertEqual(profile.arch, 'x86_64')
        self.assertEqual(profile.device_id, 0)
        self.assertEqual(profile.vram_total_mb, 16384)
        self.assertIn('RTX', profile.primary_gpu_name)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'CUDAExecutionProvider')
        self.assertTrue(policy.persistent_stage_worker)
        self.assertFalse(policy.arena_shrinkage)
        self.assertEqual(policy.max_tangent_size, 4096)

        # Stessa GPU senza nvidia-smi ma con VRAM dal registro di Windows.
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='AMD64'), \
             mock.patch.object(ProGraphicScanner, '_windows_ram_mb', return_value=32768), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=13000), \
             mock.patch.object(ProGraphicScanner, '_windows_registry_vram_map',
                               return_value={'nvidia geforce rtx 4080': 16384}), \
             mock.patch.object(ProGraphicScanner, '_query_nvidia_vram_mb', return_value=0), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', return_value=payload):
            profile = ProGraphicScanner._scan_windows()
        self.assertEqual(profile.device_id, 0)
        self.assertEqual(profile.vram_total_mb, 16384)
        self.assertEqual(resolve_execution_policy(profile).max_tangent_size, 4096)

    @staticmethod
    def _mac_query(rosetta='0', mem_bytes=0, displays_json=''):
        def query(cmd, timeout=4.0):
            joined = ' '.join(str(part) for part in cmd)
            if 'sysctl.proc_translated' in joined:
                return rosetta + '\n'
            if 'hw.memsize' in joined:
                return str(mem_bytes) + '\n'
            if 'SPDisplaysDataType' in joined:
                return displays_json
            return ''
        return query

    def test_macos_apple_silicon_profile_and_policy(self):
        displays = json.dumps({'SPDisplaysDataType': [
            {'sppci_model': 'Apple M2 Pro', 'sppci_vendor': 'Apple'},
        ]})
        query = self._mac_query('0', 32 * 1024 * 1024 * 1024, displays)
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='arm64'), \
             mock.patch.object(graphic_scanner.platform, 'mac_ver',
                               return_value=('14.5', ('', '', ''), '')), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', side_effect=query):
            profile = ProGraphicScanner._scan_macos()
        self.assertEqual(profile.compute_backend, 'silicon')
        self.assertEqual(profile.arch, 'arm64')
        self.assertTrue(profile.unified_memory)
        self.assertFalse(profile.is_rosetta)
        self.assertEqual(profile.ram_total_mb, 32 * 1024)
        self.assertEqual(profile.vram_total_mb, int(32 * 1024 * 0.65))
        self.assertIn('Apple', profile.primary_gpu_name)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'CoreMLExecutionProvider')
        self.assertEqual(policy.coreml_compute_units, 'CPUAndGPU')
        self.assertTrue(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 4096)
        self.assertEqual((policy.upscaler_tile_2x, policy.upscaler_tile_4x), (384, 256))

    def test_macos_rosetta_reports_arm64_silicon(self):
        displays = json.dumps({'SPDisplaysDataType': [
            {'sppci_model': 'Apple M1', 'sppci_vendor': 'Apple'},
        ]})
        query = self._mac_query('1', 16 * 1024 * 1024 * 1024, displays)
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(graphic_scanner.platform, 'mac_ver',
                               return_value=('14.0', ('', '', ''), '')), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', side_effect=query):
            profile = ProGraphicScanner._scan_macos()
        self.assertEqual(profile.compute_backend, 'silicon')
        self.assertEqual(profile.arch, 'arm64')
        self.assertTrue(profile.is_rosetta)
        self.assertTrue(profile.unified_memory)
        self.assertEqual(profile.ram_total_mb, 16 * 1024)
        self.assertEqual(profile.vram_total_mb, int(16 * 1024 * 0.65))
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'CoreMLExecutionProvider')
        self.assertFalse(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 2048)
        self.assertEqual((policy.upscaler_tile_2x, policy.upscaler_tile_4x), (256, 192))

    def test_macos_intel_amd_coreml_and_nvidia_cpu(self):
        amd_displays = json.dumps({'SPDisplaysDataType': [
            {'sppci_model': 'AMD Radeon Pro 5500M', 'sppci_vendor': 'AMD', 'spdisplays_vram': '4 GB'},
        ]})
        query = self._mac_query('0', 16 * 1024 * 1024 * 1024, amd_displays)
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(graphic_scanner.platform, 'mac_ver',
                               return_value=('13.6', ('', '', ''), '')), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', side_effect=query):
            profile = ProGraphicScanner._scan_macos()
        self.assertEqual(profile.compute_backend, 'coreml')
        self.assertEqual(profile.arch, 'x86_64')
        self.assertFalse(profile.unified_memory)
        self.assertEqual(profile.vram_total_mb, 4096)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'CoreMLExecutionProvider')
        self.assertEqual(policy.coreml_compute_units, 'CPUAndGPU')
        self.assertFalse(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 2048)

        nvidia_displays = json.dumps({'SPDisplaysDataType': [
            {'sppci_model': 'NVIDIA GeForce GT 750M', 'sppci_vendor': 'NVIDIA'},
        ]})
        query = self._mac_query('0', 8 * 1024 * 1024 * 1024, nvidia_displays)
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(graphic_scanner.platform, 'mac_ver',
                               return_value=('13.6', ('', '', ''), '')), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', side_effect=query):
            profile = ProGraphicScanner._scan_macos()
        self.assertEqual(profile.compute_backend, 'cpu')
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers, ['CPUExecutionProvider'])
        self.assertFalse(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 2048)
        self.assertEqual((policy.upscaler_tile_2x, policy.upscaler_tile_4x), (256, 192))

        # AMD su macOS < 12: niente CoreML, si ricade su CPU.
        query = self._mac_query('0', 16 * 1024 * 1024 * 1024, amd_displays)
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(graphic_scanner.platform, 'mac_ver',
                               return_value=('11.7', ('', '', ''), '')), \
             mock.patch.object(ProGraphicScanner, '_run_system_query', side_effect=query):
            profile = ProGraphicScanner._scan_macos()
        self.assertEqual(profile.compute_backend, 'cpu')

    def test_linux_nvidia_cuda_vram(self):
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(ProGraphicScanner, '_linux_ram_mb', return_value=32768), \
             mock.patch.object(ProGraphicScanner, '_linux_gpus', return_value=[
                 {'name': 'Intel', 'vendor': 'intel', 'vram_mb': 0},
                 {'name': 'Nvidia', 'vendor': 'nvidia', 'vram_mb': 0}]), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=12000), \
             mock.patch.object(ProGraphicScanner, '_query_nvidia_vram_mb', return_value=24576):
            profile = ProGraphicScanner._scan_linux()
        self.assertEqual(profile.os_type, 'linux')
        self.assertEqual(profile.compute_backend, 'cuda12')
        self.assertEqual(profile.device_id, 0)  # indice ordinale tra le sole GPU NVIDIA
        self.assertEqual(profile.vram_total_mb, 24576)
        self.assertEqual(profile.ram_total_mb, 32768)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'CUDAExecutionProvider')
        self.assertTrue(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 4096)

        with mock.patch.object(ProGraphicScanner, '_run_system_query', return_value=''):
            self.assertEqual(ProGraphicScanner._linux_nvidia_vram_mb(), 0)
        with mock.patch.object(ProGraphicScanner, '_run_system_query', return_value='16384\n'):
            self.assertEqual(ProGraphicScanner._linux_nvidia_vram_mb(), 16384)

    def test_linux_rocm_and_openvino(self):
        gpus = [
            {'name': 'Intel', 'vendor': 'intel', 'vram_mb': 512},
            {'name': 'AMD', 'vendor': 'amd', 'vram_mb': 16384},
        ]
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(ProGraphicScanner, '_linux_ram_mb', return_value=32768), \
             mock.patch.object(ProGraphicScanner, '_linux_gpus', return_value=gpus), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=0), \
             mock.patch.object(ProGraphicScanner, '_has_linux_rocm', return_value=True):
            profile = ProGraphicScanner._scan_linux()
        self.assertEqual(profile.compute_backend, 'rocm')
        self.assertEqual(profile.device_id, 0)
        self.assertEqual(profile.vram_total_mb, 16384)
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'ROCMExecutionProvider')
        self.assertEqual(policy.device_id, 0)
        self.assertTrue(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 4096)

        # Due AMD: sceglie quella con piu' VRAM; device_id e' l'indice ordinale tra le AMD.
        two_amd = [
            {'name': 'Intel', 'vendor': 'intel', 'vram_mb': 512},
            {'name': 'AMD', 'vendor': 'amd', 'vram_mb': 8192},
            {'name': 'AMD', 'vendor': 'amd', 'vram_mb': 16384},
        ]
        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(ProGraphicScanner, '_linux_ram_mb', return_value=32768), \
             mock.patch.object(ProGraphicScanner, '_linux_gpus', return_value=two_amd), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=0), \
             mock.patch.object(ProGraphicScanner, '_has_linux_rocm', return_value=True):
            profile = ProGraphicScanner._scan_linux()
        self.assertEqual(profile.compute_backend, 'rocm')
        self.assertEqual(profile.device_id, 1)
        self.assertEqual(profile.vram_total_mb, 16384)

        with mock.patch.object(graphic_scanner.platform, 'machine', return_value='aarch64'), \
             mock.patch.object(ProGraphicScanner, '_linux_ram_mb', return_value=8192), \
             mock.patch.object(ProGraphicScanner, '_linux_gpus', return_value=[
                 {'name': 'Intel', 'vendor': 'intel', 'vram_mb': 512}]), \
             mock.patch.object(ProGraphicScanner, '_get_cuda_driver_version', return_value=0):
            profile = ProGraphicScanner._scan_linux()
        self.assertEqual(profile.compute_backend, 'openvino')
        self.assertEqual(profile.arch, 'arm64')
        policy = resolve_execution_policy(profile)
        self.assertEqual(policy.preferred_providers[0], 'OpenVINOExecutionProvider')
        self.assertFalse(policy.persistent_stage_worker)
        self.assertEqual(policy.max_tangent_size, 2048)

    def test_execution_policy_matrix(self):
        cuda_high = resolve_execution_policy(
            HardwareProfile('windows', 'cuda12', vram_total_mb=12288, device_id=1))
        self.assertEqual(cuda_high.preferred_providers[0], 'CUDAExecutionProvider')
        self.assertEqual(cuda_high.device_id, 1)
        self.assertTrue(cuda_high.persistent_stage_worker)
        self.assertFalse(cuda_high.arena_shrinkage)
        self.assertEqual(cuda_high.max_tangent_size, 4096)
        self.assertEqual((cuda_high.upscaler_tile_2x, cuda_high.upscaler_tile_4x), (384, 256))

        cuda_unknown = resolve_execution_policy(HardwareProfile('linux', 'cuda13', vram_total_mb=0))
        self.assertTrue(cuda_unknown.persistent_stage_worker)
        self.assertEqual(cuda_unknown.max_tangent_size, 4096)

        cuda_low = resolve_execution_policy(
            HardwareProfile('windows', 'cuda12', vram_total_mb=6144, device_id=1))
        self.assertFalse(cuda_low.persistent_stage_worker)
        self.assertTrue(cuda_low.arena_shrinkage)
        self.assertEqual(cuda_low.max_tangent_size, 2048)
        self.assertEqual((cuda_low.upscaler_tile_2x, cuda_low.upscaler_tile_4x), (256, 192))

        dml_high = resolve_execution_policy(
            HardwareProfile('windows', 'directml', vram_total_mb=12000, device_id=2))
        self.assertEqual(dml_high.preferred_providers[0], 'DmlExecutionProvider')
        self.assertEqual(dml_high.device_id, 2)
        self.assertTrue(dml_high.disable_mem_pattern)
        self.assertFalse(dml_high.persistent_stage_worker)
        self.assertEqual(dml_high.max_tangent_size, 4096)
        dml_low = resolve_execution_policy(
            HardwareProfile('windows', 'directml', vram_total_mb=4096, device_id=2))
        self.assertEqual(dml_low.max_tangent_size, 2048)
        self.assertEqual((dml_low.upscaler_tile_2x, dml_low.upscaler_tile_4x), (256, 192))

        coreml = resolve_execution_policy(HardwareProfile('macos', 'coreml', ram_total_mb=32768))
        self.assertEqual(coreml.preferred_providers[0], 'CoreMLExecutionProvider')
        self.assertEqual(coreml.coreml_compute_units, 'CPUAndGPU')
        self.assertFalse(coreml.persistent_stage_worker)
        self.assertEqual(coreml.max_tangent_size, 2048)
        self.assertEqual((coreml.upscaler_tile_2x, coreml.upscaler_tile_4x), (256, 192))

        rocm_low = resolve_execution_policy(
            HardwareProfile('linux', 'rocm', vram_total_mb=8192, device_id=1))
        self.assertEqual(rocm_low.preferred_providers[0], 'ROCMExecutionProvider')
        self.assertEqual(rocm_low.device_id, 1)
        self.assertFalse(rocm_low.persistent_stage_worker)
        self.assertEqual(rocm_low.max_tangent_size, 2048)

        openvino = resolve_execution_policy(HardwareProfile('linux', 'openvino', device_id=1))
        self.assertEqual(openvino.preferred_providers, [
            'OpenVINOExecutionProvider', 'CPUExecutionProvider'])
        self.assertFalse(openvino.persistent_stage_worker)
        self.assertEqual(openvino.max_tangent_size, 2048)

        cpu = resolve_execution_policy(HardwareProfile('macos', 'cpu'))
        self.assertEqual(cpu.preferred_providers, ['CPUExecutionProvider'])
        self.assertFalse(cpu.persistent_stage_worker)
        self.assertEqual(cpu.max_tangent_size, 2048)
        self.assertEqual((cpu.upscaler_tile_2x, cpu.upscaler_tile_4x), (256, 192))

    def test_dependency_registry_platform_specific_onnxruntime(self):
        registry = dependency_registry.DependencyRegistry
        mac_intel = HardwareProfile('macos', 'coreml', arch='x86_64', is_rosetta=False)
        self.assertEqual(
            registry.get_install_instructions(mac_intel, 'onnxruntime')['pkg'],
            'onnxruntime<=1.19.2',
        )
        mac_intel_cpu = HardwareProfile('macos', 'cpu', arch='x86_64', is_rosetta=False)
        self.assertEqual(
            registry.get_install_instructions(mac_intel_cpu, 'onnxruntime')['pkg'],
            'onnxruntime<=1.19.2',
        )
        mac_rosetta = HardwareProfile('macos', 'silicon', arch='arm64', is_rosetta=True)
        self.assertEqual(
            registry.get_install_instructions(mac_rosetta, 'onnxruntime')['pkg'],
            'onnxruntime',
        )
        mac_arm = HardwareProfile('macos', 'silicon', arch='arm64', is_rosetta=False)
        self.assertEqual(
            registry.get_install_instructions(mac_arm, 'onnxruntime')['pkg'],
            'onnxruntime',
        )
        mac_coreml_key = HardwareProfile('macos', 'coreml', arch='arm64', is_rosetta=True)
        self.assertEqual(
            registry.get_install_instructions(mac_coreml_key, 'onnxruntime')['pkg'],
            'onnxruntime',
        )

        win_arm_cuda = HardwareProfile('windows', 'cuda12', arch='arm64')
        self.assertEqual(
            registry.get_install_instructions(win_arm_cuda, 'onnxruntime')['pkg'],
            'onnxruntime',
        )
        win_arm_dml = HardwareProfile('windows', 'directml', arch='arm64')
        self.assertEqual(
            registry.get_install_instructions(win_arm_dml, 'onnxruntime')['pkg'],
            'onnxruntime-directml',
        )
        win_x64_cuda = HardwareProfile('windows', 'cuda12', arch='x86_64')
        self.assertTrue(
            registry.get_install_instructions(win_x64_cuda, 'onnxruntime')['pkg']
            .startswith('onnxruntime-gpu'),
        )

    def test_scanner_profile_cache_and_clear(self):
        with mock.patch.object(graphic_scanner.platform, 'system', return_value='Linux'), \
             mock.patch.object(graphic_scanner.platform, 'machine', return_value='x86_64'), \
             mock.patch.object(ProGraphicScanner, '_scan_linux',
                               return_value=HardwareProfile('linux', 'cpu')) as scan:
            first = ProGraphicScanner.get_system_profile()
            second = ProGraphicScanner.get_system_profile()
            self.assertIs(first, second)
            self.assertEqual(scan.call_count, 1)
            forced = ProGraphicScanner.get_system_profile(force_preference='directml')
            self.assertEqual(forced.compute_backend, 'directml')
            self.assertEqual(scan.call_count, 1)
            graphic_scanner.clear_cache()
            ProGraphicScanner.get_system_profile()
            self.assertEqual(scan.call_count, 2)


if __name__ == "__main__":
    unittest.main()
