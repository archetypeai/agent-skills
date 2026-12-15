#!/usr/bin/env python3
"""The Agent Lifecycle 2.0 calls the Omega Encoder agent scripts make, on the official Archetype
AI python client (https://github.com/archetypeai/python-client, `pip install archetypeai`).

A blueprint in a project is packaged (its models resolved once), the package is deployed as
`batch` or `serving`, and work runs in sessions on a deployment. A batch session is one run
over its input files; a serving session answers `/query`, one request at a time, until it is
cancelled.

Credentials: ATAI_API_KEY and ATAI_API_ENDPOINT from the environment, else from the nearest
.env, looking upwards from the current directory: a variable already set in the shell wins.
Every call is tagged `agent_skills`.
"""
from __future__ import annotations

import os
import re
import sys
import time

import requests
from archetypeai import ApiError, ArchetypeAI

TERMINAL = {"completed", "failed", "cancelled"}
# X-Atai-Client: the platform attributes these calls to the skills, not an unknown client.
CLIENT = "agent_skills"
# What a platform call can raise: the platform's refusal or no answer at all (ApiError, and
# ApiConnectionError, a subclass), or, from clients before 26.12.7.0, a 5xx it gave up on
# (ValueError) or the network itself.
ERRORS = (ApiError, ValueError, requests.RequestException)
_LOADED = False
_CLIENT: ArchetypeAI | None = None


def find_dotenv(start: str | None = None) -> str | None:
    """The nearest .env, from the current folder upwards."""
    d = os.path.abspath(start or os.getcwd())
    while True:
        if os.path.isfile(os.path.join(d, ".env")):
            return os.path.join(d, ".env")
        if os.path.dirname(d) == d:
            return None
        d = os.path.dirname(d)


def load_dotenv(path: str | None = None) -> None:
    """Fill ATAI_* from `path`, or the nearest .env upwards, once. A variable already set in the
    shell wins: check `env | grep ATAI` when a key meant for another deployment is refused."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    source, path = "the shell", path or find_dotenv()
    if path and os.path.exists(path):
        for line in open(path):
            m = re.match(r"\s*(ATAI_API_KEY|ATAI_API_ENDPOINT)\s*=\s*(.*)", line)
            if m and not os.environ.get(m[1]):     # the shell wins
                os.environ[m[1]] = m[2].strip().strip("'\"")
                source = path
    key = os.environ.get("ATAI_API_KEY", "")
    print(f"using {os.environ.get('ATAI_API_ENDPOINT')} with key …{key[-4:]} (from {source})", flush=True)


def api_base() -> str:
    """The deployment root with /api appended — every surface lives under it.

    Accepts a bare root, a /vX.Y suffix or /api itself, so one .env works
    whichever form you have.
    """
    load_dotenv()
    endpoint = os.environ.get("ATAI_API_ENDPOINT", "").rstrip("/")
    if not endpoint:
        sys.exit("ATAI_API_ENDPOINT is not set")
    endpoint = re.sub(r"/api$", "", endpoint)
    endpoint = re.sub(r"/v[0-9]+(\.[0-9]+)*$", "", endpoint)
    return f"{endpoint}/api"


def client() -> ArchetypeAI:
    """One client per run, tagged `agent_skills`. The first call checks the key with one cheap
    request, so a wrong key, endpoint or deployment says so plainly."""
    global _CLIENT
    if _CLIENT is None:
        base = api_base()
        key = os.environ.get("ATAI_API_KEY", "")
        if not key or key.startswith("<"):
            sys.exit("set ATAI_API_KEY and ATAI_API_ENDPOINT in .env (see .env.example)")
        c = ArchetypeAI(key, api_endpoint=base, client=CLIENT)
        try:
            c.agents.sessions.list(limit=1)
        except ApiError as e:
            sys.exit(f"{base}: {e}. The key is not accepted there (a wrong key, a key for another "
                     "deployment, or an expired trial). Check ATAI_API_KEY and ATAI_API_ENDPOINT in .env.")
        _CLIENT = c
    return _CLIENT


def agents():
    return client().agents


def transient(e: Exception) -> bool:
    """A failure worth trying again: no answer, or a 5xx the client gave up on; never a 4xx."""
    if isinstance(e, (requests.ConnectionError, requests.Timeout)):
        return True
    if isinstance(e, ApiError):
        status = getattr(e, "status_code", None)
        return type(e).__name__ == "ApiConnectionError" or (status is not None and status >= 500)
    return isinstance(e, ValueError)            # a client before 26.12.7.0 giving up on a 5xx


def not_found(e: Exception) -> bool:
    """The client's ApiError carries no HTTP status; the platform's error code says 404."""
    return any(isinstance(x, dict) and x.get("code") == "not_found" for x in getattr(e, "errors", None) or [])


def status_of(get, object_id: str) -> str | None:
    """An object's status, or None once it is gone; `get` is e.g. agents().sessions.get."""
    try:
        return get(object_id).get("status")
    except ApiError as e:
        if not_found(e):
            return None
        raise


def gone(call, object_id: str) -> None:
    """Make a call, e.g. agents().packages.delete; an object already gone counts as done."""
    try:
        call(object_id)
    except ApiError as e:
        if not not_found(e):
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


def wait(get, object_id: str, waiting: str, timeout_s: int = 600, every_s: int = 3) -> dict:
    """Poll `get` while the status is `waiting`, and return the object once it is not. A dropped
    connection or a 5xx the client gave up on is polled again; a refusal (4xx) is raised."""
    t0 = time.time()
    while True:
        try:
            obj = get(object_id)
            if obj["status"] != waiting:
                return obj
        except ERRORS as e:
            if not transient(e):
                raise
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"{object_id} still {waiting} after {timeout_s} s")
        time.sleep(every_s)


def _must(obj: dict, status: str) -> dict:
    if obj["status"] != status:
        raise SystemExit(f"{obj['id']} is {obj['status']}, not {status}: {obj.get('error')}")
    return obj


def ready_package(ws: dict, blueprint_id: str, name: str, save, log=print) -> dict:
    """ws["package"] once ready, created (and saved) first if there is none. A failed package
    never becomes ready, so it is deleted and built again, once. The id is saved before waiting,
    so a build that fails or is interrupted can still be deleted."""
    packages = agents().packages
    for attempt in range(2):
        if not ws.get("package"):
            ws["package"] = packages.create(blueprint_id, name=name)["id"]
            save()
            log(f"package {ws['package']}")
        pkg = wait(packages.get, ws["package"], "building", 600, every_s=5)
        if pkg["status"] == "ready":
            return pkg
        if pkg["status"] != "failed" or attempt:
            sys.exit(f"{ws['package']} is {pkg['status']}, not ready: {pkg.get('error')}")
        log(f"{ws['package']} failed ({pkg.get('error')}): deleting it and building a new one")
        gone(packages.delete, ws["package"])
        ws.pop("package")
        ws.pop("deployment", None)
        save()


def deploy(package_id: str, kind: str) -> dict:
    """Deploy a ready package as `batch` (ready at once) or `serving` (placed on a worker,
    usually within seconds; it holds the worker until stopped). It starts `deploying`: save
    its id before `deployment_ready`."""
    return agents().deployments.create(package_id, kind=kind)


def deployment_ready(deployment_id: str, timeout_s: int = 600) -> dict:
    return _must(wait(agents().deployments.get, deployment_id, "deploying", timeout_s), "ready")


def open_session(deployment_id: str, file_ids: list[str] | None = None, values: dict | None = None) -> dict:
    """A batch session over `file_ids` (one output per input), or a serving session when there
    are none. `values` (window_size, step_size) apply to a serving session alone; the client's
    `sessions.create` has no argument for them, so that body is posted as it is."""
    sessions = agents().sessions
    if values is not None:
        return sessions.post_json(f"{api_base()}/agents/sessions", {"deployment_id": deployment_id, "values": values})
    source = [{"type": "file", "id": f, "format": "csv"} for f in file_ids] if file_ids else None
    return sessions.create(deployment_id, source=source)


def wait_running(session_id: str, timeout_s: int = 600) -> dict:
    """A serving session takes queries once it is `running`."""
    return _must(wait(agents().sessions.get, session_id, "pending", timeout_s), "running")


def query(session_id: str, body: dict) -> dict:
    """One request to a running serving session. The client sends it again on a 429 or 503 (busy,
    not ready yet; up to 3 times, waiting 1, 2, 4 s); any other refusal raises ApiError, e.g. a
    500 `agent_failed` for a query shorter than the session's window."""
    return agents().sessions.query(session_id, body)


def end_session(session_id: str) -> None:
    """Cancel a session that is still going, then delete it; one already gone counts as done."""
    sessions = agents().sessions
    status = status_of(sessions.get, session_id)
    if status is None:
        return
    if status not in TERMINAL:
        gone(sessions.cancel, session_id)
    gone(sessions.delete, session_id)


def end_deployment(deployment_id: str) -> None:
    """Stop a deployment that is still up, then delete it; one already gone counts as done."""
    deployments = agents().deployments
    status = status_of(deployments.get, deployment_id)
    if status is None:
        return
    if status not in ("stopped", "failed"):
        gone(deployments.stop, deployment_id)
    gone(deployments.delete, deployment_id)


def upload_file(path: str, retries: int = 4) -> dict:
    """Upload a file under its own name (the file id is the name). The client does not resend an
    upload that may have reached the server (a reset connection, a timeout); this does: sending
    the same name again only replaces the file."""
    for attempt in range(retries + 1):
        try:
            return client().files.local.upload(path)
        except ERRORS as e:
            if not transient(e):
                raise
            if attempt == retries:
                sys.exit(f"upload of {path} failed after {retries + 1} attempts: {e}")
            wait_s = 5 * (2 ** attempt)
            print(f"  upload of {os.path.basename(path)}: no answer ({str(e)[:200]}); retrying in {wait_s}s "
                  f"[{attempt + 1}/{retries}]")
            time.sleep(wait_s)


def poll_session(session_id: str, timeout_s: int, interval_s: int = 20) -> str:
    """Poll a batch session until it ends, printing its events as they appear.

    Returns the final status, or `running` when the timeout came first."""
    sessions = agents().sessions
    deadline = time.time() + timeout_s
    seen: set[str] = set()
    status = "pending"
    while status not in TERMINAL and time.time() < deadline:
        time.sleep(interval_s)
        try:
            ses = sessions.get(session_id)
            events = sessions.get_events(session_id).get("data", [])
        except ERRORS as e:
            if not transient(e):
                raise
            print(f"  {session_id}: {str(e)[:200]}; polling again")
            continue
        status = ses["status"]
        for ev in reversed(events):                    # newest first
            marker = f"{ev.get('created_at')}{ev.get('message')}"
            if marker not in seen:
                seen.add(marker)
                print(f"  [{ev.get('level', 'info')}] {ev.get('created_at', '')}  "
                      f"{session_id}: {ev.get('message', '')}")
        if ses.get("error"):
            print(f"  {session_id}: {ses['error']}")
    if status not in TERMINAL:
        print(f"  {session_id}: timed out after {timeout_s/60:.0f} min, still {status}")
    return status


def results(session_id: str) -> list[dict]:
    """Every output of a batch session: /results is paged (100 by default, one output per input
    file), so next_cursor is followed."""
    return list_all(lambda limit, after: agents().sessions.get_results(session_id, limit=limit, after=after))


def download(ref: str) -> bytes | None:
    """Follow a result ref: an absolute presigned URL, or a platform path fetched with the
    client's own request helper (it has no method for a ref). A failure returns None, so the
    caller can fetch again instead of dying mid-wait."""
    try:
        if ref.startswith("http"):
            r = requests.get(ref, timeout=120)
        else:
            # A session's ref is a root path, `/api/files/<id>/content`, not one under api_base().
            base = api_base().removesuffix("/api") if ref.startswith("/api/") else api_base()
            r = client().files.local.requests_download(f"{base}{ref}")
    except ERRORS as e:
        print(f"  download of {ref} failed ({str(e)[:200]}); retrying")
        return None
    if r.status_code != 200:
        print(f"  download of {ref} -> {r.status_code}; retrying")
        return None
    return r.content
