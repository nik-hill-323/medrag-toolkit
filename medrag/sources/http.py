"""A small, polite HTTP helper.

Uses only the standard library so the toolkit installs without pulling a
request stack, and rate limits itself because NCBI will start refusing calls
otherwise.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_lock = threading.Lock()
_last_call: dict[str, float] = {}


class SourceUnavailable(RuntimeError):
    """Raised when an upstream API cannot be reached or returns an error.

    Callers are expected to carry on with whatever other sources responded,
    rather than failing the whole query.
    """


def _throttle(host: str, min_interval: float) -> None:
    with _lock:
        now = time.monotonic()
        wait = min_interval - (now - _last_call.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.monotonic()


def get_json(
    url: str,
    params: dict | None = None,
    *,
    timeout: float = 15.0,
    min_interval: float = 0.34,
    retries: int = 2,
) -> dict:
    """GET a JSON endpoint, throttled per host, with a couple of retries."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    host = urllib.parse.urlparse(url).netloc
    last: Exception | None = None

    for attempt in range(retries + 1):
        _throttle(host, min_interval)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "medrag-toolkit/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.6 * (attempt + 1))

    raise SourceUnavailable(f"{host} did not respond: {last}") from last


def get_text(
    url: str,
    params: dict | None = None,
    *,
    timeout: float = 15.0,
    min_interval: float = 0.34,
    retries: int = 2,
) -> str:
    """GET a text or XML endpoint, same throttling and retry policy."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    host = urllib.parse.urlparse(url).netloc
    last: Exception | None = None

    for attempt in range(retries + 1):
        _throttle(host, min_interval)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "medrag-toolkit/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.6 * (attempt + 1))

    raise SourceUnavailable(f"{host} did not respond: {last}") from last
