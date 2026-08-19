"""HTTP client with timeouts, retry, exponential backoff and jitter."""
from __future__ import annotations

import random
import time

import requests

TRANSIENT_STATUSES = {429, 500, 502, 503, 504}


class FetchError(RuntimeError):
    pass


def get_json(
    url: str,
    *,
    connect_timeout: float = 5,
    read_timeout: float = 20,
    retries: int = 3,
    backoff_base: float = 0.5,
    headers: dict | None = None,
) -> tuple[object, int]:
    """GET a JSON endpoint. Returns (payload, http_status). Raises FetchError."""
    hdrs = {"User-Agent": "fplq/0.1 (draft engine)"}
    if headers:
        hdrs.update(headers)
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, timeout=(connect_timeout, read_timeout), headers=hdrs)
            if resp.status_code in TRANSIENT_STATUSES:
                raise FetchError(f"transient status {resp.status_code}")
            resp.raise_for_status()
            return resp.json(), resp.status_code
        except (requests.RequestException, FetchError, ValueError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff_base * (2 ** attempt) + random.uniform(0, 0.25))
    raise FetchError(f"failed to fetch {url}: {last_exc}")
