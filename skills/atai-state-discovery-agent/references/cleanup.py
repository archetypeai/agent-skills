#!/usr/bin/env python3
"""Delete what discover.py made on the platform. A dry run unless --yes.

    python cleanup.py --out out           # what would be deleted
    python cleanup.py --out out --yes     # delete it

From the ids in <out>/discover_state.json, in the order each one frees the next: sessions
(cancelled first if still going; also found from the deployment, so ones never recorded go
too), the deployment (stopped first), the package, the copy of sd, then the project if
nothing else is left in it. Uploaded files stay. An id already gone counts as done, so a
rerun finishes an interrupted cleanup.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from archetypeai import ApiError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sd_api  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--yes", action="store_true", help="delete; without it, only list")
    a = ap.parse_args(argv)
    path = a.out / "discover_state.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: nothing recorded to delete")
    st = json.loads(path.read_text())
    agents = sd_api.agents()
    if st.get("endpoint") and st["endpoint"] != sd_api.root():
        raise SystemExit(f"{path} is for {st['endpoint']}, not {sd_api.root()}")
    sessions = {st["run"]["session"]} if st.get("run", {}).get("session") else set()
    if st.get("deployment"):
        try:
            sessions |= {s["id"] for s in sd_api.list_all(agents.sessions.list, deployment_id=st["deployment"])
                         if s.get("deployment_id", st["deployment"]) == st["deployment"]}
        except ApiError:
            pass
    plan = [*(("session", s) for s in sorted(sessions)), ("deployment", st.get("deployment")),
            ("package", st.get("package")), ("blueprint", st.get("blueprint")), ("project", st.get("project"))]
    plan = [(k, v) for k, v in plan if v]
    for kind, oid in plan:
        print(f"  {kind:<10} {oid}")
    if not a.yes:
        print(f"\ndry run: {len(plan)} objects; rerun with --yes to delete them")
        return 0
    ok = True
    for kind, oid in plan:
        if kind == "session":
            try:
                status = sd_api.status_of(agents.sessions.get, oid)
            except ApiError:
                status = None
            if status in {"pending", "running", "paused"}:
                sd_api.gone(agents.sessions.cancel, oid)
            done = sd_api.gone(agents.sessions.delete, oid)
        elif kind == "deployment":
            if sd_api.status_of(agents.deployments.get, oid) not in {None, "stopped", "failed"}:
                sd_api.gone(agents.deployments.stop, oid)
            done = sd_api.gone(agents.deployments.delete, oid)
        elif kind == "package":
            done = sd_api.gone(agents.packages.delete, oid)
        elif kind == "blueprint":
            done = sd_api.gone(agents.blueprints.delete, oid)
        else:
            try:
                left = agents.blueprints.list(project_id=oid, limit=10)["data"]
            except ApiError as e:
                print(f"    {e}")
                left = None
            if left:
                print(f"  kept    project {oid}: it still holds {len(left)} other blueprint(s)")
                continue
            done = left is not None and sd_api.gone(sd_api.client().projects.delete, oid)
        print(f"  {'deleted' if done else 'FAILED '} {kind} {oid}")
        ok &= done
    if ok:
        path.rename(path.with_suffix(".deleted.json"))
        print(f"\nall deleted; {path} moved aside")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ApiError as e:
        raise SystemExit(f"the platform refused: {e}")
