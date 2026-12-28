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

_TREE_DESC = "http_client: livello HTTP unico (requests con ripiego urllib), timeout DNS, tassonomia errori, heartbeat e sleep cancellabile."

"""Unified, cancellable HTTP layer for the ExaCoreAi installer.

The module is pure Python (zero bpy) and stays importable out of Blender:
it prefers ``requests`` when available and falls back to the standard
library ``urllib`` otherwise.  It provides:

* DNS resolution bounded by a timeout (``socket.getaddrinfo`` has none);
* a small error taxonomy shared by manifest fetch and asset downloads;
* cancellable sleeps used by retry/backoff loops;
* response wrappers that raise classified errors while streaming chunks.
"""

import ipaddress
import random
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import requests
except Exception:  # pragma: no cover - requests is optional in pure environments
    requests = None


DEFAULT_USER_AGENT = "ExaCoreAi-Installer/1.0"
DEFAULT_CONNECT_TIMEOUT = 15.0
DEFAULT_READ_TIMEOUT = 15.0
DEFAULT_DNS_TIMEOUT = 10.0
DEFAULT_CHUNK_SIZE = 1024 * 1024


class InstallerError(RuntimeError):
    """Base class for every classified installer failure."""

    category = "error"

    def __init__(self, message, category=None):
        super().__init__(message)
        if category:
            self.category = category


class OperationCancelled(InstallerError):
    """Raised when the user cancels an in-flight installation."""

    category = "cancelled"


class NetworkError(InstallerError):
    """Generic network failure (connection refused/reset, stream broken, TLS)."""

    category = "network"


class DnsResolutionError(NetworkError):
    """Host name resolution failed or exceeded the DNS timeout."""

    category = "dns"


class NetworkTimeoutError(NetworkError):
    """Connect/read timeout while talking to the remote server."""

    category = "timeout"


class HttpStatusError(NetworkError):
    """Remote server answered with an HTTP error status code."""

    category = "http"

    def __init__(self, url, status_code, reason=""):
        self.url = url
        self.status_code = int(status_code)
        self.reason = reason or ""
        detail = f"HTTP {self.status_code}"
        if self.reason:
            detail = f"{detail} {self.reason}"
        super().__init__(
            f"The update server returned an error ({detail}) for {url}. "
            "Check your internet connection and try again later."
        )
        self.category = "http"


class IntegrityError(InstallerError):
    """Downloaded content does not match size or SHA256 declared in the manifest."""

    category = "integrity"


class DiskError(InstallerError):
    """Failure while reading/writing local files."""

    category = "disk"


def raise_if_cancelled(cancel_event):
    """Raise OperationCancelled when the given event is set."""
    if cancel_event is not None and cancel_event.is_set():
        raise OperationCancelled("Operation cancelled.")


def sleep_with_cancel(delay, cancel_event=None, poll_interval=0.1):
    """Sleep for delay seconds in small steps, aborting promptly on cancel."""
    if delay is None or delay <= 0:
        raise_if_cancelled(cancel_event)
        return
    deadline = time.monotonic() + float(delay)
    while True:
        raise_if_cancelled(cancel_event)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(poll_interval, remaining))


def backoff_delay(attempt, base=1.0, cap=30.0):
    """Exponential backoff with jitter for retry attempt (0-based)."""
    raw = min(float(cap), float(base) * (2 ** max(0, int(attempt))))
    return raw * random.uniform(0.5, 1.0)


def _is_ip_literal(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _proxy_host_for_url(scheme, host):
    """Return the host name that actually gets resolved (proxy aware)."""
    try:
        if host and urllib.request.proxy_bypass(host):
            return host
    except Exception:
        pass
    try:
        proxies = urllib.request.getproxies()
    except Exception:
        proxies = {}
    proxy = proxies.get(scheme) or proxies.get("all")
    if not proxy:
        return host
    if "://" not in proxy:
        proxy = "http://" + proxy
    try:
        parsed = urllib.parse.urlsplit(proxy)
        return parsed.hostname or host
    except ValueError:
        return host


def resolve_host(host, port=None, timeout=DEFAULT_DNS_TIMEOUT, cancel_event=None):
    """Resolve host with a hard timeout (socket.getaddrinfo has none).

    Runs getaddrinfo in a daemon thread and waits for it in small slices so
    cancellation is honoured.  Raises DnsResolutionError on timeout/failure.
    """
    raise_if_cancelled(cancel_event)
    if not host or host == "localhost" or _is_ip_literal(host):
        return host

    result = {"error": None}

    def _worker():
        try:
            socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        except Exception as error:  # recorded and raised in the caller thread
            result["error"] = error

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    deadline = time.monotonic() + float(timeout)
    while thread.is_alive():
        raise_if_cancelled(cancel_event)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DnsResolutionError(
                f"Could not reach the update server: timed out resolving the server name "
                f"'{host}' ({timeout}s). Check your internet connection and try again."
            )
        thread.join(min(0.1, remaining))
    if result["error"] is not None:
        raise DnsResolutionError(
            f"Could not reach the update server: unable to resolve the server name "
            f"'{host}' ({result['error']}). Check your internet connection and try again."
        )
    return host


def _looks_like_timeout(error):
    """Detect timeout exceptions across requests/urllib3/urllib/socket."""
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (socket.timeout, TimeoutError)):
            return True
        name = type(current).__name__.lower()
        if "timeout" in name:
            return True
        text = str(current).lower()
        if "timed out" in text or "read timeout" in text or "connect timeout" in text:
            return True
        current = getattr(current, "__cause__", None) or (
            current.args[0] if current.args and isinstance(current.args[0], BaseException) else None
        )
    return False


def _looks_like_dns(error):
    """Detect DNS resolution failures across libraries."""
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, socket.gaierror):
            return True
        name = type(current).__name__.lower()
        if "nameresolution" in name:
            return True
        text = str(current).lower()
        if "name or service not known" in text or "getaddrinfo" in text or "failed to resolve" in text:
            return True
        current = getattr(current, "__cause__", None) or (
            current.args[0] if current.args and isinstance(current.args[0], BaseException) else None
        )
    return False


def _looks_like_tls(error):
    """Detect TLS/SSL/certificate failures."""
    text = str(error).lower()
    name = type(error).__name__.lower()
    return "ssl" in name or "certificate" in text or "ssl" in text


def classify_exception(error, url=""):
    """Map a library exception to the installer error taxonomy."""
    if isinstance(error, InstallerError):
        return error
    if _looks_like_timeout(error):
        return NetworkTimeoutError(
            f"The connection to the update server timed out ({url}). "
            "Check your internet connection and try again."
        )
    if _looks_like_dns(error):
        return DnsResolutionError(
            f"Could not reach the update server: unable to resolve the server name for {url}. "
            "Check your internet connection and try again."
        )
    if _looks_like_tls(error):
        return NetworkError(
            f"TLS/certificate error while connecting to {url}: {error}. "
            "Check your internet connection or system date and try again."
        )
    return NetworkError(
        f"Network error while contacting {url}: {error}. "
        "Check your internet connection and try again."
    )


class HttpResponse:
    """Minimal response interface shared by the requests and urllib backends."""

    status_code = 200
    headers = {}
    url = ""

    def iter_chunks(self, chunk_size=DEFAULT_CHUNK_SIZE):
        """Yield response body chunks of up to chunk_size bytes."""
        raise NotImplementedError

    def read_all(self):
        """Read the entire response body."""
        raise NotImplementedError

    def close(self):
        """Release the underlying connection."""
        raise NotImplementedError

    def header(self, name, default=None):
        """Case-insensitive header lookup."""
        headers = self.headers
        if headers is None:
            return default
        try:
            value = headers.get(name)
        except Exception:
            value = None
        if value is not None:
            return value
        target = name.lower()
        try:
            for key, val in headers.items():
                if str(key).lower() == target:
                    return val
        except Exception:
            pass
        return default


class _RequestsResponse(HttpResponse):
    """HttpResponse backed by a requests.Response stream."""

    def __init__(self, response, url):
        self._response = response
        self.status_code = int(response.status_code)
        self.headers = response.headers
        self.url = response.url or url

    def iter_chunks(self, chunk_size=DEFAULT_CHUNK_SIZE):
        try:
            for chunk in self._response.iter_content(chunk_size=chunk_size, decode_unicode=False):
                if chunk:
                    yield chunk
        except Exception as error:
            raise classify_exception(error, self.url) from error

    def read_all(self):
        try:
            return self._response.content
        except Exception as error:
            raise classify_exception(error, self.url) from error

    def close(self):
        try:
            self._response.close()
        except Exception:
            pass


class _UrllibResponse(HttpResponse):
    """HttpResponse backed by the object returned from urllib.request.urlopen."""

    def __init__(self, response, url):
        self._response = response
        self.status_code = int(getattr(response, "status", None) or getattr(response, "code", 200) or 200)
        self.headers = getattr(response, "headers", {})
        self.url = url

    def iter_chunks(self, chunk_size=DEFAULT_CHUNK_SIZE):
        while True:
            try:
                chunk = self._response.read(chunk_size)
            except Exception as error:
                raise classify_exception(error, self.url) from error
            if not chunk:
                break
            yield chunk

    def read_all(self):
        try:
            return self._response.read()
        except Exception as error:
            raise classify_exception(error, self.url) from error

    def close(self):
        try:
            self._response.close()
        except Exception:
            pass


class HttpClient:
    """Cancellable HTTP client with requests preferred and urllib fallback."""

    def __init__(self, cancel_event=None, connect_timeout=DEFAULT_CONNECT_TIMEOUT,
                 read_timeout=DEFAULT_READ_TIMEOUT, dns_timeout=DEFAULT_DNS_TIMEOUT,
                 user_agent=DEFAULT_USER_AGENT):
        self.cancel_event = cancel_event
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.dns_timeout = float(dns_timeout)
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self._session = None
        if requests is not None:
            try:
                self._session = requests.Session()
            except Exception:
                self._session = None

    @property
    def backend_name(self):
        """Return the active transport backend ('requests' or 'urllib')."""
        return "requests" if self._session is not None else "urllib"

    def _default_headers(self, extra_headers=None):
        headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "identity",
        }
        if extra_headers:
            headers.update({str(key): str(value) for key, value in extra_headers.items()})
        return headers

    def _preflight_dns(self, url):
        """Resolve the destination host with a hard timeout before connecting."""
        parsed = urllib.parse.urlsplit(url)
        scheme = (parsed.scheme or "https").lower()
        if scheme not in ("http", "https"):
            raise NetworkError(f"Unsupported protocol for {url}")
        host = _proxy_host_for_url(scheme, parsed.hostname)
        if not host:
            raise NetworkError(f"Invalid URL: {url}")
        default_port = 443 if scheme == "https" else 80
        resolve_host(host, parsed.port or default_port, self.dns_timeout, self.cancel_event)

    def open(self, url, headers=None, stream=False):
        """Open a GET request and return a classified HttpResponse."""
        raise_if_cancelled(self.cancel_event)
        self._preflight_dns(url)
        raise_if_cancelled(self.cancel_event)
        merged_headers = self._default_headers(headers)
        if self._session is not None:
            return self._open_requests(url, merged_headers, stream)
        return self._open_urllib(url, merged_headers)

    def _open_requests(self, url, headers, stream):
        try:
            response = self._session.get(
                url,
                headers=headers,
                stream=stream,
                timeout=(self.connect_timeout, self.read_timeout),
                verify=True,
                allow_redirects=True,
            )
        except Exception as error:
            raise classify_exception(error, url) from error
        if response.status_code >= 400:
            reason = getattr(response, "reason", "") or ""
            status_code = response.status_code
            try:
                response.close()
            except Exception:
                pass
            raise HttpStatusError(url, status_code, reason)
        return _RequestsResponse(response, url)

    def _open_urllib(self, url, headers):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            response = urllib.request.urlopen(request, timeout=self.read_timeout)
        except urllib.error.HTTPError as error:
            if error.code == 304:
                return _UrllibResponse(error, url)
            reason = getattr(error, "reason", "") or ""
            status_code = error.code
            try:
                error.close()
            except Exception:
                pass
            raise HttpStatusError(url, status_code, reason) from error
        except urllib.error.URLError as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, socket.gaierror):
                raise DnsResolutionError(
                    f"Could not reach the update server: unable to resolve the server name "
                    f"for {url} ({reason}). Check your internet connection and try again."
                ) from error
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise NetworkTimeoutError(
                    f"Connection to the update server timed out ({url}). "
                    "Check your internet connection and try again."
                ) from error
            raise NetworkError(
                f"Network error while connecting to {url}: {reason}. "
                "Check your internet connection and try again."
            ) from error
        except Exception as error:
            raise classify_exception(error, url) from error
        status_code = int(getattr(response, "status", 200) or 200)
        if status_code >= 400:
            try:
                response.close()
            except Exception:
                pass
            raise HttpStatusError(url, status_code, "")
        return _UrllibResponse(response, url)

    def close(self):
        """Close the underlying session, if any."""
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                pass
            self._session = None
