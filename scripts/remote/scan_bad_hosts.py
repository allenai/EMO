#!/usr/bin/env python3
"""Add to bad_hosts.txt every node on which one of the given experiments failed to start its container because the weka mount is missing
("path does not exist: /net/weka/..."). launch.py keeps later jobs off those nodes.

  python3 scripts/remote/scan_bad_hosts.py <experiment id> ...
  python3 scripts/remote/scan_bad_hosts.py --state claude_outputs/paper_ready/split.json   # every ended attempt in a driver's state file, each read once
"""
import argparse, json, subprocess, sys
from pathlib import Path

BAD = Path(__file__).with_name("bad_hosts.txt")


def bk(*args):
    r = subprocess.run(["beaker", *args, "--format", "json"], capture_output=True, text=True)
    return json.loads(r.stdout[min(i for i in (r.stdout.find("["), r.stdout.find("{")) if i >= 0):]) if r.returncode == 0 and r.stdout.strip() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ids", nargs="*"); ap.add_argument("--state"); ap.add_argument("--cluster", default="ai2/jupiter"); a = ap.parse_args()
    ids = list(a.ids); seen_f = None; seen = set()
    if a.state:
        seen_f = Path(a.state).with_suffix(".scanned"); seen = set(seen_f.read_text().split()) if seen_f.exists() else set()
        for tries in json.loads(Path(a.state).read_text()).values():
            ids += [t["id"] for t in tries if isinstance(t, dict) and t.get("state") == "ended" and t.get("id") not in seen] if isinstance(tries, list) else []
    nodes = set()
    for i in ids:
        d = bk("experiment", "get", i)
        if d is None: continue
        for j in d[0].get("jobs", []):
            if "path does not exist: /net/weka" in (j["status"].get("message") or ""): nodes.add(j.get("node"))
        seen.add(i)
    if seen_f: seen_f.write_text("\n".join(sorted(seen)) + "\n")
    if not nodes: return
    names = {n["id"]: n["hostname"] for n in bk("cluster", "nodes", a.cluster) or []}
    have = BAD.read_text() if BAD.exists() else ""
    new = sorted({names[n] for n in nodes if n in names} - set(have.split()))
    if new:
        BAD.write_text(have.rstrip("\n") + "\n" + "\n".join(new) + "\n"); print("bad hosts added:", *new)


if __name__ == "__main__":
    main()
