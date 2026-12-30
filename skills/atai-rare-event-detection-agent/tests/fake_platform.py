"""A fake platform under the real client: `requests` is faked, so the tests check what is sent."""
import contextlib
import json
import os
import sys
from unittest import mock
from urllib.parse import urlencode

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references", "red_lifecycle"))
import atai_api  # noqa: E402


class Refused(Exception):
    """Raised by a fake to answer with an HTTP error."""

    def __init__(self, status, code="refused"):
        self.status, self.code = status, code


def response(status, body):
    r = requests.Response()
    r.status_code, r._content = status, body if isinstance(body, bytes) else json.dumps(body).encode()
    return r


@contextlib.contextmanager
def platform(fake, endpoint="https://x"):
    """Every request the client makes becomes fake(method, url with its query, body); yields the
    requests as (method, url, headers). Waits are skipped."""
    sent = []

    def method(name):
        def send(url, params=None, data=None, headers=None, timeout=None):
            query = urlencode(params or {})
            sent.append((name, url, headers or {}))
            body = json.loads(data) if isinstance(data, str) else data
            try:
                return response(200, fake(name, url + (f"?{query}" if query else ""), body))
            except Refused as e:
                return response(e.status, {"errors": [{"code": e.code}]})
        return send
    with mock.patch.dict(os.environ, {"ATAI_API_KEY": "k", "ATAI_API_ENDPOINT": endpoint}), \
            mock.patch.object(atai_api, "_CLIENT", None), \
            mock.patch.multiple(requests, get=method("GET"), post=method("POST"), delete=method("DELETE")), \
            mock.patch("time.sleep", lambda s: None):
        yield sent
