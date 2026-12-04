#!/usr/bin/env python3
"""Send requests to the Interpretation Agent from a serving deployment, and save its answers.

    python interpret.py out/requests/*.json                  # set up, ask, stop the deployment
    python interpret.py out/requests/*.json --keep           # leave the deployment up for the next run
    python interpret.py out/requests/*.json --project "Pump 7 review"

Once per --out folder: a project (found by name, or made), a copy of `interpretation-agent`, a
package and a serving deployment; ids in <out>/interpret_state.json, so a rerun reuses them. Each
run opens one session, sends every request to POST /agents/sessions/{id}/query, one at a time,
with the client's sessions.interpret, and ends the session; the deployment is stopped unless
--keep. A busy (429) or not-ready (503) answer is retried. Writes <out>/answers.json and answers.md.

A request file holds the body of one query: {"request": {...}}, as build_request.py writes it
(a bare document, {"detection": ..., "context": ...}, is wrapped).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

from archetypeai import ApiError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ia_api  # noqa: E402
from build_request import check  # noqa: E402

BLUEPRINT = "interpretation-agent"
# A busy (429) or not-ready (503) answer is sent again by the client, waiting as the server's
# Retry-After asks, else 1, 2, 4, … s, at most 30 s each: about 2 minutes over 8 retries.
QUERY_RETRIES = 8


def load(path: Path) -> dict:
    body = json.loads(path.read_text())
    return body if "request" in body else {"request": body}


def save(path: Path, st: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(st, indent=1))


def setup(st: dict, state_file: Path, project: str, key: str) -> str:
    """Project -> copy of interpretation-agent -> package -> serving deployment -> session."""
    client = ia_api.client()
    agents = client.agents
    if st.get("endpoint") and st["endpoint"] != ia_api.root():
        raise SystemExit(f"{state_file} is for {st['endpoint']}; use another --out to run on {ia_api.root()}")
    st["endpoint"] = ia_api.root()
    if "project" not in st:
        found = [p for p in ia_api.list_all(client.projects.list) if p["name"] == project]
        st["project"] = found[0]["id"] if found else client.projects.create(project)["id"]
    if "blueprint" not in st:
        found = [b for b in ia_api.list_all(agents.blueprints.list, project_id=st["project"])
                 if b.get("blueprint_key") == key]
        st["blueprint"] = found[0]["id"] if found else agents.blueprints.copy(
            BLUEPRINT, st["project"], key, name=f"Interpretation ({key})")["id"]
    print(f"    project    {st['project']}\n    blueprint  {st['blueprint']} ({key})", flush=True)
    if "package" not in st or ia_api.status_of(agents.packages.get, st["package"]) in (None, "failed"):
        st["package"] = agents.packages.create(st["blueprint"], name=f"Interpretation ({key})")["id"]
    save(state_file, st)
    ia_api.settled(agents.packages.wait_until_ready(st["package"], timeout_sec=1800), {"ready"},
                   f"package    {st['package']}")
    # A stopped serving deployment isn't restarted: a new one is made, and cleanup.py removes every
    # deployment of the package.
    if "deployment" not in st or ia_api.status_of(agents.deployments.get, st["deployment"]) != "ready":
        st["deployment"] = agents.deployments.create(st["package"], kind="serving")["id"]
        save(state_file, st)
        print(f"    deployment {st['deployment']}: deploying (a few minutes, the models load)", flush=True)
    ia_api.settled(agents.deployments.wait_until_ready(st["deployment"], poll_interval_sec=10, timeout_sec=1800),
                   {"ready"}, f"deployment {st['deployment']}")
    session = agents.sessions.create(st["deployment"])["id"]
    st.setdefault("sessions", []).append(session)
    save(state_file, st)
    ia_api.settled(agents.sessions.wait_until_running(session, timeout_sec=600), {"running"},
                   f"session    {session}")
    return session


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("requests", nargs="+", type=Path, help="request files")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--project", default="Interpretation Agent skill")
    ap.add_argument("--key", default="interp-skill", help="blueprint_key of the copy")
    ap.add_argument("--keep", action="store_true", help="leave the serving deployment running")
    args = ap.parse_args()

    bodies = []
    for p in args.requests:
        body = load(p)
        errs, _ = check(body)
        if errs:
            raise SystemExit(f"{p}: {errs[0]}" + (f" (and {len(errs) - 1} more)" if len(errs) > 1 else ""))
        bodies.append((p, body))
    state_file = args.out / "interpret_state.json"
    st = json.loads(state_file.read_text()) if state_file.exists() else {}
    try:
        session = setup(st, state_file, args.project, args.key)
    except ApiError as e:
        raise SystemExit(f"the platform refused: {e}")
    sessions = ia_api.client().agents.sessions
    answers = []
    try:
        for p, body in bodies:
            t0 = time.time()
            knobs = {k: v for k, v in body.items() if k != "request"}
            try:
                reply = sessions.interpret(session, body["request"], max_retries=QUERY_RETRIES, **knobs)
            except ApiError as e:
                raise SystemExit(f"{p}: the platform refused: {e}")
            data = reply["response"]["data"]
            a = {"file": str(p), "id": body["request"].get("id", p.stem), "answer": data.get("text", ""),
                 "usage": data.get("usage"), "seconds": round(time.time() - t0, 1),
                 "query_response_time_ms": reply.get("query_response_time_ms")}
            answers.append(a)
            u = a["usage"] or {}
            print(f"  {a['id']:<28} {a['seconds']:5.1f} s  {u.get('prompt_tokens', '?')} prompt tokens", flush=True)
    finally:
        ia_api.end_session(session)
        if not args.keep:
            ia_api.client().agents.deployments.stop(st["deployment"])
            print(f"stopped deployment {st['deployment']} (--keep leaves it up)")
    run = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    (args.out / "answers.json").write_text(json.dumps({"run": run, "endpoint": st["endpoint"],
                                                       "answers": answers}, indent=1))
    md = ["# Interpretation Agent answers", "", f"{run}, {st['endpoint']}", ""]
    md += [f"## {a['id']}\n\n{a['answer']}\n" for a in answers]
    (args.out / "answers.md").write_text("\n".join(md))
    print(f"wrote {args.out / 'answers.json'}, {args.out / 'answers.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
