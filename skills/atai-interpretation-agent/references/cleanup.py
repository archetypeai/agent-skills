#!/usr/bin/env python3
"""Delete what interpret.py made on the platform. A dry run unless --yes.

    python cleanup.py --out out          # what would be deleted
    python cleanup.py --out out --yes    # delete it

From <out>/interpret_state.json, in the order each frees the next: sessions (cancelled first if
still going; also found from the deployments), every deployment of the package (stopped first;
each run after a stop makes a new one), the package, the copy of `interpretation-agent`, then the
project if nothing else is left in it. An id already gone counts as done, so a rerun finishes an
interrupted cleanup. When everything is gone the state file is moved aside.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ia_api  # noqa: E402


def gone(method: str, path: str, body=None) -> bool:
    """Make a call; True when it worked or the object is already gone (404)."""
    try:
        ia_api.request(method, path, body, idempotent=True)   # only DELETE, cancel and stop come here
        return True
    except SystemExit as e:
        if " -> 404" in str(e):
            return True
        print(f"    {e}")
        return False


def listed(path: str) -> list:
    try:
        return ia_api.list_all(path)
    except SystemExit:
        return []


def plan_for(st: dict) -> list[tuple[str, str]]:
    deployments = {st["deployment"]} if st.get("deployment") else set()
    if st.get("package"):
        deployments |= {d["id"] for d in listed(f"/agents/deployments?package_id={st['package']}")
                        if d.get("package_id", st["package"]) == st["package"]}
    sessions = set(st.get("sessions", []))
    for d in deployments:
        sessions |= {s["id"] for s in listed(f"/agents/sessions?deployment_id={d}") if s.get("deployment_id", d) == d}
    plan = [*(("session", s) for s in sorted(sessions)), *(("deployment", d) for d in sorted(deployments)),
            ("package", st.get("package")), ("blueprint", st.get("blueprint")), ("project", st.get("project"))]
    return [(k, v) for k, v in plan if v]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--yes", action="store_true", help="delete; without it, only list")
    args = ap.parse_args()
    state = args.out / "interpret_state.json"
    if not state.exists():
        raise SystemExit(f"nothing to clean up: no {state}")
    st = json.loads(state.read_text())
    ia_api.check_key()
    if st.get("endpoint") and st["endpoint"] != ia_api.root():
        raise SystemExit(f"{state} is for {st['endpoint']}, not {ia_api.root()}")
    plan = plan_for(st)
    for kind, oid in plan:
        print(f"  {kind:<10} {oid}")
    if not args.yes:
        print(f"\ndry run: {len(plan)} objects; rerun with --yes to delete them")
        return 0

    ok = True
    for kind, oid in plan:
        if kind == "session":
            if ia_api.status_of(f"/agents/sessions/{oid}") in {"pending", "running", "paused"}:
                gone("POST", f"/agents/sessions/{oid}/cancel", {})
            done = gone("DELETE", f"/agents/sessions/{oid}")
        elif kind == "deployment":
            if ia_api.status_of(f"/agents/deployments/{oid}") not in {None, "stopped", "failed"}:
                gone("POST", f"/agents/deployments/{oid}/stop", {})
            done = gone("DELETE", f"/agents/deployments/{oid}")
        elif kind == "package":
            done = gone("DELETE", f"/agents/packages/{oid}")
        elif kind == "blueprint":
            done = gone("DELETE", f"/agents/blueprints/{oid}")
        else:
            try:
                left = ia_api.request("GET", f"/agents/blueprints?project_id={oid}&limit=10")["data"]
            except SystemExit as e:
                print(f"    {e}")
                left = None
            if left:
                print(f"  kept    project {oid}: it still holds {len(left)} other blueprint(s)")
                continue
            done = left is not None and gone("DELETE", f"/projects/{oid}")
        print(f"  {'deleted' if done else 'FAILED '} {kind} {oid}")
        ok &= done
    if ok:
        state.rename(state.with_suffix(".deleted.json"))
        print(f"\nall deleted; {state} moved aside")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
