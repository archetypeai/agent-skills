"""The Agent Lifecycle 2.0 calls the Interpretation Agent scripts make, on the official Archetype AI
python client (https://github.com/archetypeai/python-client, `pip install archetypeai`).

project -> copy of `interpretation-agent` -> package -> serving deployment -> one session ->
a query per detection. Every object lives in the project.

Credentials: ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, else from the nearest
.env, looking upwards from the current directory, as the other agent skills read them: a
variable already set in the shell wins. Keys are per deployment, and one exported for another
deployment is the usual reason a first call fails, so every script prints the endpoint, the
key's last 4 characters and where each came from.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from archetypeai import ApiError, ArchetypeAI

_LOADED = False
_CLIENT: ArchetypeAI | None = None


def find_dotenv(start: Path | None = None) -> Path | None:
    for d in [start or Path.cwd(), *(start or Path.cwd()).parents]:
        if (d / ".env").is_file():
            return d / ".env"
    return None


def load_dotenv() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    source, path = "the shell", find_dotenv()
    if path:
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(ATAI_API_KEY|ATAI_API_ENDPOINT)\s*=\s*(.*)", line)
            if m and not os.environ.get(m[1]):          # the shell wins
                os.environ[m[1]] = m[2].strip().strip("'\"")
                source = str(path)
    key = os.environ.get("ATAI_API_KEY", "")
    print(f"using {os.environ.get('ATAI_API_ENDPOINT')} with key …{key[-4:]} (from {source})", flush=True)


def root() -> str:
    """The deployment root, whether ATAI_API_ENDPOINT ends in /api (or /vX.Y) or not."""
    load_dotenv()
    ep = os.environ.get("ATAI_API_ENDPOINT", "").rstrip("/")
    key = os.environ.get("ATAI_API_KEY", "")
    if not ep or not key or key.startswith("<"):
        raise SystemExit("set ATAI_API_KEY and ATAI_API_ENDPOINT in .env (see .env.example)")
    return re.sub(r"/(api|v\d+\.\d+)$", "", ep)


def api() -> str:
    return root() + "/api"


def client() -> ArchetypeAI:
    """One client per run, tagged `agent_skills` so the platform attributes these calls to the skills.

    The first call checks the key with one cheap request, so a wrong key, endpoint or deployment
    says so plainly."""
    global _CLIENT
    if _CLIENT is None:
        endpoint = api()                                 # loads .env first, so the key is set below
        c = ArchetypeAI(os.environ["ATAI_API_KEY"], api_endpoint=endpoint, client="agent_skills")
        try:
            c.agents.sessions.list(limit=1)
        except ApiError as e:
            raise SystemExit(f"{root()}: {e}. The key is not accepted there (a wrong key, a key for another "
                             "deployment, or an expired trial). Check ATAI_API_KEY and ATAI_API_ENDPOINT in .env.")
        _CLIENT = c
    return _CLIENT


def not_found(e: ApiError) -> bool:
    """A 404, read from the platform's error code (clients before 26.12.7.0 carry no HTTP status)."""
    return any(isinstance(x, dict) and x.get("code") == "not_found" for x in getattr(e, "errors", None) or [])


def status_of(get, object_id: str) -> str | None:
    """An object's status, or None once it is gone; `get` is e.g. client().agents.sessions.get."""
    try:
        return get(object_id).get("status")
    except ApiError as e:
        if not_found(e):
            return None
        raise


def list_all(list_fn, **filters) -> list:
    """Every item of a paginated list; the cursor is opaque and passed back as is."""
    items, after = [], None
    while True:
        page = list_fn(limit=1000, after=after, **filters)
        items += page.get("data", [])
        if not page.get("has_more"):
            return items
        after = page["next_cursor"]


def settled(obj: dict, ok: set, label: str) -> dict:
    """Print where a client wait_until_* call left an object, and stop unless its status is in `ok`."""
    print(f"    {label}: {obj.get('status')}", flush=True)
    if obj.get("status") not in ok:
        raise SystemExit(f"{label}: {obj.get('status')}: {obj.get('error') or obj}")
    return obj


def end_session(session_id: str) -> None:
    """Cancel a session still going, then delete it; one already gone counts as done."""
    sessions = client().agents.sessions
    s = status_of(sessions.get, session_id)
    if s is None:
        return
    if s in {"pending", "running", "paused"}:
        sessions.cancel(session_id)
    sessions.delete(session_id)
