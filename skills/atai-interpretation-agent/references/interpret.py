#!/usr/bin/env python3
"""Send requests to the Interpretation Agent from a serving deployment, and save its answers.

    python interpret.py out/requests/*.json                  # set up, ask, stop the deployment
    python interpret.py out/requests/*.json --keep           # leave the deployment up for the next run
    python interpret.py out/requests/*.json --project "Pump 7 review"

Once per --out folder: a project (found by name, or made), a copy of `interpretation-agent`, a
package and a serving deployment; ids in <out>/interpret_state.json, so a rerun reuses them. Each
run opens one session, sends every request to POST /agents/sessions/{id}/query, one at a time,
and ends the session; the deployment is stopped unless --keep. A busy (429) or not-ready (503)
answer is retried. Writes <out>/answers.json and answers.md.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ia_api  # noqa: E402
from build_request import check  # noqa: E402

BLUEPRINT = "interpretation-agent"


def load(path: Path) -> dict:
    body = json.loads(path.read_text())
    return body if "request" in body else {"request": body}


def save(path: Path, st: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(st, indent=1))


def setup(st: dict, state_file: Path, project: str, key: str) -> str:
    """Project -> copy of interpretation-agent -> package -> serving deployment -> session."""
    ia_api.check_key()
    if st.get("endpoint") and st["endpoint"] != ia_api.root():
        raise SystemExit(f"{state_file} is for {st['endpoint']}; use another --out to run on {ia_api.root()}")
    st["endpoint"] = ia_api.root()
    if "project" not in st:
        st["project"] = ia_api.find_project(project) or ia_api.request("POST", "/projects", {"name": project})["id"]
    if "blueprint" not in st:
        found = [b for b in ia_api.list_all(f"/agents/blueprints?project_id={st['project']}")
                 if b.get("blueprint_key") == key]
        st["blueprint"] = found[0]["id"] if found else ia_api.request(
            "POST", f"/agents/blueprints/{BLUEPRINT}/copy",
            {"project_id": st["project"], "blueprint_key": key, "name": f"Interpretation ({key})"})["id"]
    print(f"    project    {st['project']}\n    blueprint  {st['blueprint']} ({key})", flush=True)
    if "package" not in st or ia_api.status_of(f"/agents/packages/{st['package']}") in (None, "failed"):
        st["package"] = ia_api.request("POST", "/agents/packages", {
            "blueprint_ids": [st["blueprint"]], "target": {"kind": "platform"}, "name": f"Interpretation ({key})"})["id"]
    save(state_file, st)
    ia_api.wait(f"/agents/packages/{st['package']}", {"ready"}, label=f"package    {st['package']}")
    # A stopped serving deployment isn't restarted: a new one is made, and cleanup.py removes every
    # deployment of the package.
    if "deployment" not in st or ia_api.status_of(f"/agents/deployments/{st['deployment']}") != "ready":
        st["deployment"] = ia_api.request("POST", "/agents/deployments",
                                          {"package_id": st["package"], "kind": "serving"})["id"]
        save(state_file, st)
    ia_api.wait(f"/agents/deployments/{st['deployment']}", {"ready"}, every_s=10,
                label=f"deployment {st['deployment']}")
    session = ia_api.request("POST", "/agents/sessions", {"deployment_id": st["deployment"]})["id"]
    st.setdefault("sessions", []).append(session)
    save(state_file, st)
    ia_api.wait(f"/agents/sessions/{session}", {"running"}, label=f"session    {session}")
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
    session = setup(st, state_file, args.project, args.key)
    answers = []
    try:
        for p, body in bodies:
            t0 = time.time()
            reply = ia_api.ask(session, body)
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
            ia_api.request("POST", f"/agents/deployments/{st['deployment']}/stop", {}, idempotent=True)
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
