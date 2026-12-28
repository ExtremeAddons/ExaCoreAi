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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

_CORE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PARENT_ROOT = os.path.dirname(_CORE_ROOT)
if _PARENT_ROOT not in sys.path:
    sys.path.insert(0, _PARENT_ROOT)

from exa_core_ai.pure.installer import config_reader, dependency_manager, downloader, extractor, http_client, orchestrator  # noqa: E402
from exa_core_ai.pure.installer.http_client import (  # noqa: E402
    DnsResolutionError,
    HttpClient,
    InstallerError,
    NetworkTimeoutError,
    OperationCancelled,
    sleep_with_cancel,
    resolve_host,
)

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Threaded test server that silences expected broken-pipe errors."""

    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        pass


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


class HttpClientDnsTests(unittest.TestCase):
    """Tests for DNS timeout and cancellation."""

    def test_resolve_host_timeout(self):
        def slow_getaddrinfo(*args, **kwargs):
            time.sleep(2.0)
            return []

        with mock.patch.object(http_client.socket, "getaddrinfo", side_effect=slow_getaddrinfo):
            started = time.monotonic()
            with self.assertRaises(DnsResolutionError):
                resolve_host("slow.invalid", timeout=0.15)
            self.assertLess(time.monotonic() - started, 1.0)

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
            self.assertTrue(any("Nessuna connessione" in warning for warning in offline.warnings))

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
            self.assertIn("Nessuna connessione a internet", message)
            self.assertIn("missing_asset", message)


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


class DependencyManagerTests(unittest.TestCase):
    """Tests for pip subprocess reading, cancellation and stall watchdog."""

    def _make_manager(self, cancel_event=None, message_queue=None):
        profile = mock.Mock(os_type="linux", compute_backend="cpu")
        with mock.patch.object(
            dependency_manager.ProGraphicScanner, "get_system_profile", return_value=profile
        ):
            return dependency_manager.DependencyManager(
                {"jobs": []}, cancel_event=cancel_event, message_queue=message_queue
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


if __name__ == "__main__":
    unittest.main()
