"""The platform calls of both paths (project → Optimize → promote → Evals → package → deployment
→ sessions), on the official Archetype AI python client
(https://github.com/archetypeai/python-client, `pip install archetypeai`).

The client's methods are called through `patient`, which waits out an outage longer than the
client's own three attempts: these scripts poll for tens of minutes, and a dropped connection
must not lose a run. A create that may have reached the platform is never sent twice.

Auth / endpoint come from the environment, else from the nearest .env (the current folder
upwards, e.g. the repo root's):
    ATAI_API_KEY        required
    ATAI_API_ENDPOINT   required: the deployment root, with or without an /api or /vX.Y
                        suffix. Every surface lives under one versionless /api prefix
                        (<root>/api/agents, <root>/api/files)
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import time

import requests
from archetypeai import ApiError, ArchetypeAI

TERMINAL = {"completed", "failed", "canceled", "cancelled"}   # the platform spells it "cancelled"
RETRY_CODES = (502, 503, 504)
MAX_WAIT_S = 600
CLIENT = "agent_skills"   # X-Atai-Client: the platform attributes these calls to the skills, not the SDK
_CLIENT = None


def client():
    """One client per run, tagged `agent_skills`."""
    global _CLIENT
    if _CLIENT is None:
        base = api()                            # exits first when the endpoint or key is missing
        _CLIENT = ArchetypeAI(os.environ["ATAI_API_KEY"], api_endpoint=base, client=CLIENT)
    return _CLIENT


def agents():
    return client().agents


def transient(e):
    """A failure worth waiting out: no answer at all, or a gateway error; never a refusal."""
    return isinstance(e, ApiError) and (e.status_code is None or e.status_code in RETRY_CODES)


def patient(call, *args, idempotent=False, **kwargs):
    """call(...) through network / gateway outages (5, 10, 20 … 60 s, up to 10 min). A POST that may
    have been applied is raised instead, since a repeat could duplicate an optimization, unless
    idempotent=True (a serving query, a cancel, an upload under the same name)."""
    delay, waited = 5, 0
    while True:
        try:
            return call(*args, **kwargs)
        except ApiError as e:
            if not transient(e) or waited >= MAX_WAIT_S or (e.may_have_succeeded and not idempotent):
                raise
            print(f"  {getattr(call, '__qualname__', call)} unavailable ({str(e)[:200]}); retrying in {delay}s",
                  file=sys.stderr)
        time.sleep(delay)
        waited += delay
        delay = min(delay * 2, 60)


SOURCE = {}          # ATAI_* variable -> "shell" or the .env path it came from


def find_dotenv(start=None):
    """The nearest .env from `start` (default: the current folder) upwards, else the nearest
    from this script's folder upwards, else None. So one .env at the repo root serves every
    skill, as the model skills' python-dotenv lookup does, while a closer one still wins."""
    for base in ([start] if start else [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]):
        d = os.path.abspath(base)
        while True:
            if os.path.isfile(os.path.join(d, ".env")):
                return os.path.join(d, ".env")
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    return None


def load_dotenv(path=None):
    """Fill ATAI_* from `path`, or from find_dotenv() when no path is given. A variable already
    set in the shell wins, and is reported as such by check_auth(): an exported key for another
    deployment is a common mix-up."""
    for k in ("ATAI_API_KEY", "ATAI_API_ENDPOINT"):
        if os.environ.get(k):
            SOURCE[k] = "shell"
    path = path or find_dotenv()
    if not path or not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]             # KEY="value" or KEY='value'
            if not os.environ.get(key):         # unset, or set but empty: an empty export mustn't hide .env
                os.environ[key] = value
                SOURCE[key] = os.path.abspath(path)


def check_auth(log=print):
    """One cheap authenticated GET, before any upload: say where the endpoint and key came
    from, and fail at once on a wrong key. (A rejected large upload only shows up as a broken
    connection, retried for minutes: the server closes before the body is sent.)"""
    ep = os.environ.get("ATAI_API_ENDPOINT", "")
    log(f"endpoint {root()} (from {SOURCE.get('ATAI_API_ENDPOINT', 'the environment')}), "
        f"key …{os.environ.get('ATAI_API_KEY', '')[-4:]} (from {SOURCE.get('ATAI_API_KEY', 'the environment')})")
    try:
        patient(agents().blueprints.list, limit=1)
    except ApiError as e:
        if e.status_code in (401, 403):
            hint = (" An ATAI_API_KEY exported in your shell overrides .env: `unset ATAI_API_KEY ATAI_API_ENDPOINT`."
                    if "shell" in SOURCE.values() else "")
            sys.exit(f"the API key is not valid for {ep} (HTTP {e.status_code}). Keys are per deployment.{hint}")
        raise


def root():
    """The deployment root: the endpoint without any /api or /vX.Y suffix."""
    endpoint = os.environ.get("ATAI_API_ENDPOINT", "").strip().rstrip("/")
    if not endpoint:
        sys.exit("ATAI_API_ENDPOINT is not set (see .env.example)")
    if not os.environ.get("ATAI_API_KEY"):
        sys.exit("ATAI_API_KEY is not set (see .env.example)")
    endpoint = re.sub(r"/api$", "", endpoint)
    return re.sub(r"/v\d+(\.\d+)*$", "", endpoint)


def api():
    return f"{root()}/api"


def deployment(endpoint):
    """What deployment an endpoint addresses, whatever hostname it arrives under.

    api.u1.archetypeai.app and platform.u1.archetypeai.app are one deployment under two
    names: an id made through either is visible through the other. So the generation
    (api, platform) left of the first dot is dropped; the rest still separates dev.u1
    from stage.u1 from u1."""
    host = re.sub(r"^[a-z]+://", "", endpoint.strip()).split("/")[0].split(":")[0]
    return re.sub(r"^(api|platform)\.", "", host).lower()


def same_deployment(saved):
    """False if a saved file (results, state) records an endpoint on another deployment, whose
    ids don't exist on this one. A file from before endpoints were recorded passes."""
    return not saved.get("endpoint") or deployment(saved["endpoint"]) == deployment(root())


def get(kind, obj_id):
    """One of `packages`, `deployments` or `sessions`, by id."""
    return patient(getattr(agents(), kind).get, obj_id)


def wait_for(kind, obj_id, want, waiting, timeout_s=600, every_s=3, exit=True):
    """Poll a package, deployment or session while its status is `waiting`; exit unless it
    then reaches `want` (a package `building` -> `ready`, a deployment `deploying` -> `ready`,
    a serving session `pending` -> `running`). With exit=False, return it however it ended."""
    t0 = time.time()
    while True:
        obj = get(kind, obj_id)
        if obj["status"] == want:
            return obj
        if obj["status"] != waiting or time.time() - t0 > timeout_s:
            if exit:
                sys.exit(f"{obj_id} is {obj['status']}, not {want}: {obj.get('error')}")
            return obj
        time.sleep(every_s)


def create_package(blueprint_id, name):
    """Package one blueprint for the platform; it starts `building`. A package pins the
    blueprint and the models it resolves to (the encoder `mdl_…`, the fitted classifier `aar_…`)
    and carries no values: it runs the blueprint exactly as promoted. It lands in the
    blueprint's project, and a deployment needs one. Record its id before `package_ready`, so
    a build that fails or is interrupted can still be deleted."""
    return patient(agents().packages.create, blueprint_id, name=name)


def package_ready(package_id):
    return wait_for("packages", package_id, "ready", "building", every_s=5)


def ready_package(state, blueprint_id, name, save, log=print):
    """state["package"] once ready, created (and saved) first if there is none. A failed
    package never becomes ready, so it is deleted and built again, once: a rerun after a failed
    build doesn't stop on the same package."""
    for attempt in range(2):
        if not state.get("package"):
            state["package"] = create_package(blueprint_id, name)["id"]
            save()
            log(f"package {state['package']} ({name})")
        pkg = wait_for("packages", state["package"], "ready", "building", every_s=5, exit=False)
        if pkg["status"] == "ready":
            return pkg
        if pkg["status"] != "failed" or attempt:
            sys.exit(f"{state['package']} is {pkg['status']}, not ready: {pkg.get('error')}")
        log(f"{state['package']} failed ({pkg.get('error')}): deleting it and building a new one")
        end("packages", state["package"])
        state.pop("package")
        save()


def deploy(package_id, kind):
    """Deploy a ready package as `batch` (ready at once) or `serving` (the agent placed on a
    worker and loaded, usually within seconds; it holds the worker until stopped). It starts
    `deploying`: record its id before `deployment_ready`."""
    return patient(agents().deployments.create, package_id, kind=kind)


def deployment_ready(deployment_id):
    return wait_for("deployments", deployment_id, "ready", "deploying")


def open_session(deployment_id, file_id=None):
    """A batch session over one input file (one output, named after it), or a serving
    session, queried over /sessions/{id}/query once `running`, when no file is given."""
    source = [{"type": "file", "id": file_id, "format": "csv"}] if file_id else None
    return patient(agents().sessions.create, deployment_id, source=source)


def end(kind, obj_id):
    """Cancel a session still going, or stop a deployment still up, then delete it; a package
    is deleted as it is. True once it is gone (a 404 counts)."""
    api_of = getattr(agents(), kind)
    try:
        status = get(kind, obj_id)["status"]
        if kind == "sessions" and status not in TERMINAL:
            patient(api_of.cancel, obj_id, idempotent=True)
        if kind == "deployments" and status not in ("stopped", "failed"):
            patient(api_of.stop, obj_id, idempotent=True)
        patient(api_of.delete, obj_id)
    except ApiError as e:
        if e.status_code != 404:
            raise
    return True


def query(session_id, body):
    """One request to a running serving session. A repeat only asks again, so it is retried."""
    return patient(agents().sessions.query, session_id, body, idempotent=True)


def results(session_id):
    """The outputs of a batch session, one per input file."""
    return patient(agents().sessions.get_results, session_id).get("data", [])


def download(ref, dst):
    """Save a session result to `dst`. The client has no method for a `ref`, so its own request
    helper fetches it: a root path, `/api/files/<fil_…>/content`, resolved against the deployment
    root, not against .../api."""
    if ref.startswith("http"):                  # a presigned URL: it takes no key
        r = requests.get(ref, timeout=300)
        r.raise_for_status()
    else:
        r = patient(client().files.local.requests_download, f"{root()}{ref}")
    with open(dst, "wb") as fh:
        fh.write(r.content)


def upload_file(path, name=None):
    """Upload a file as `name` (default its own); returns the platform's JSON (with file_id).

    Connectors and examples reference `file_id` (the filename), not the `fil_` uid. The client
    uploads under the path's own name, so another name goes through a link. A repeat under the
    same name only replaces the file."""
    def send(p):
        return patient(client().files.local.upload, p, idempotent=True)
    if name in (None, os.path.basename(path)):
        return send(path)
    with tempfile.TemporaryDirectory() as d:
        link = os.path.join(d, name)
        os.symlink(os.path.abspath(path), link)
        return send(link)


def cache_key(path, base):
    """By content: a rebuilt but identical role file reuses its upload. Keyed by deployment
    too: file ids from one deployment don't exist on another."""
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    return f"{deployment(root())}|{os.path.relpath(path, base)}|{digest}"


def upload_all(paths, base, cache_path, prefix="red", jobs=3, log=print):
    """Platform file ids for `paths`, uploading only what the cache doesn't hold yet.

    The cache is keyed by deployment, path and content, and saved after every file, so an
    interrupted upload resumes. Keep `jobs` low: many parallel multi-hundred-MB uploads
    can saturate the uplink until DNS lookups fail (seen on dev)."""
    from concurrent.futures import ThreadPoolExecutor
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    todo = [p for p in paths if cache_key(p, base) not in cache]
    if todo:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        log(f"uploading {len(todo)} of {len(paths)} files "
            f"({sum(map(os.path.getsize, todo)) / 1e6:,.0f} MB; {len(paths) - len(todo)} cached)")
        t0 = time.time()

        def one(p):
            name = f"{prefix}-" + os.path.relpath(p, base).replace(os.sep, "__").replace(".csv", f"-{stamp}.csv")
            return cache_key(p, base), upload_file(p, name)["file_id"]
        with ThreadPoolExecutor(jobs) as pool:
            for done, (k, fid) in enumerate(pool.map(one, todo), 1):
                cache[k] = fid
                os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
                with open(cache_path, "w") as f:
                    json.dump(cache, f, indent=1)
        log(f"  uploaded {len(todo)} ({time.time() - t0:.0f} s)")
    return {p: cache[cache_key(p, base)] for p in paths}


def list_all(list_fn, *args, **filters):
    """Every item of a paginated list method. The cursor is opaque: pass it back verbatim."""
    items, after = [], None
    while True:
        page = patient(list_fn, *args, limit=1000, after=after, **filters)
        items += page.get("data", [])
        if not page.get("has_more"):
            return items
        after = page["next_cursor"]


def list_trials(opt_id):
    return list_all(agents().optimizations.list_trials, opt_id)


def wait(get_fn, obj_id, every_s=30, log=print, progress=lambda o: ""):
    """Poll an optimization or eval until its status is terminal; log each change of state."""
    last = None
    while True:
        obj = patient(get_fn, obj_id)
        state = (obj.get("status"), progress(obj))
        if state != last:
            log(f"{obj_id}: {obj.get('status')} {state[1]}".rstrip())
            last = state
        if obj.get("status") in TERMINAL:
            return obj
        time.sleep(every_s)


def trial_values(trial):
    """A trial's sampled values (a RED trial reports every setting under `values`)."""
    tv = trial.get("trial_values") or {}
    return {**tv.get("fitting", {}), **tv.get("values", {})}


def derive_blueprint(source_id, values, key, name, log=print):
    """A new blueprint: `source_id`'s document with `values` changed, in its project, on the same
    fitted classifier, in seconds. Only for values the fit doesn't read. (A copy with the same
    override is refused.) It takes a developer or admin key; None where creating is refused
    (403, as on the free trial), so the caller refits instead. One already under `key` is reused."""
    source = patient(agents().blueprints.get, source_id)
    doc = {k: v for k, v in source["document"].items() if k != "blueprint_id"}
    doc.update(values={**doc["values"], **values}, name=name, description=f"{source['blueprint_key']} with {values}")
    found = [b for b in list_all(agents().blueprints.list, project_id=source["project_id"], key=key)
             if b["blueprint_key"] == key]
    if found:
        made = patient(agents().blueprints.get, found[0]["id"])
        if any(made["document"][k] != doc[k] for k in ("models", "values")):
            sys.exit(f"{key} ({made['id']}) has another model or other values: delete it to make it again")
        return {"id": made["id"], "key": key}
    try:
        made = patient(agents().blueprints.create, key, document=doc, project_id=source["project_id"])
    except ApiError as e:
        if e.status_code != 403:
            raise
        log(f"creating a blueprint is refused here, refitting instead: {str(e)[:200]}")
        return None
    log(f"created {key} ({made['id']}) from {source['blueprint_key']}: {values}")
    return {"id": made["id"], "key": key}


def report_event(report, background="normal"):
    """From a trial's or eval's metrics_report (target `event`; class_names alphabetical):
    the aggregate objectives, the confusion matrix (rows = gold), and event-vs-background
    recall / precision / false alarms, whichever event."""
    t = (report or {}).get("targets", {}).get("event", {})
    names, cm = t.get("class_names"), t.get("confusion_matrix")
    if not names or not cm:
        return {}
    b = names.index(background)
    ev = [i for i in range(len(names)) if i != b]
    tp = sum(cm[g][p] for g in ev for p in ev)
    fn = sum(cm[g][b] for g in ev)
    fp = sum(cm[b][p] for p in ev)
    tn = cm[b][b]
    agg = t.get("aggregate", {})
    return {**{k: agg.get(k) for k in ("macro_f1", "foreground_macro_f1", "accuracy",
                                       "detection_recall", "detection_precision")},
            "class_names": names, "confusion_matrix": cm,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn, "windows": sum(map(sum, cm))}
