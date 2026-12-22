#!/usr/bin/env python3
"""Reach weka from a machine that does not mount it: each call is one small Beaker job on the CPU-only cluster ai2/hammond (no GPU, no
allocation used), where weka looks as it does in the weka-mounted sessions: the repo is /root/EMO and the bucket /weka/oe-training-default.

  python3 scripts/remote/weka.py run 'ls sparse_experts | head'               # bash in /root/EMO; prints the output, returns its exit code
  python3 scripts/remote/weka.py pull -o /tmp/ce 'sparse_experts/olmoe3_routing/runs_*/baseline_step*/none/meta.json'   # download (globs ok)
  python3 scripts/remote/weka.py run --write 'git pull --ff-only'             # may change weka
  python3 scripts/remote/weka.py run --write --detach --timeout 168h 'bash scripts/sparse_experts/<driver>.sh'   # follow: beaker experiment logs <id>

Beaker mounts weka read-write only, so without --write the command runs as user nobody: it cannot change root-owned files, nor read
owner-only ones (credentials). Commands and output are stored in Beaker, readable by anyone at Ai2. hammond is one shared node: no heavy CPU
work. Needs only python3 and a logged-in `beaker` CLI.
"""
import argparse, json, os, re, secrets, shlex, subprocess, sys, tempfile, time
from pathlib import Path

IMAGE = "ai2/cuda12.8-ubuntu22.04-notorch"; BUCKET = "oe-training-default"; HOME = "ryanwang"
PULL = r"""set -euo pipefail; shopt -s nullglob globstar; files=()
for p in {pats}; do m=($p); n=0; for f in "${{m[@]}}"; do [ -e "$f" ] && {{ files+=("$f"); n=1; }}; done; [ $n = 1 ] || {{ echo "no match: $p" >&2; exit 3; }}; done
mb=$(du -cLm "${{files[@]}}" | tail -n 1 | cut -f1); echo "${{#files[@]}} path(s), $mb MB"
[ "$mb" -le {cap} ] || {{ echo "over the --max-mb limit of {cap}" >&2; exit 4; }}
tar -chf - "${{files[@]}}" | tar -xf - -C /results"""


def beaker(*args):
    r = subprocess.run(["beaker", *args], capture_output=True, text=True)
    return r.returncode, r.stdout, re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)


# hammond is the CPU-only cluster (one node); when it is cordoned the job may also land, without GPUs, on a free CPU slot of these weka-mounted clusters
CLUSTERS = os.environ.get("WEKA_PY_CLUSTERS", "ai2/hammond,ai2/saturn,ai2/neptune,ai2/ceres").split(",")


def job(cmd, write, timeout, name, workspace, detach=False):
    """Submit, wait, print the log. Returns (exit code, result dataset id)."""
    inner = ["bash", "-c", cmd] if write else ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "env", "HOME=/tmp", "bash", "-c", cmd]
    script = f"mkdir -p /results; chmod 777 /results; git config --system --add safe.directory '*'; cd /root/EMO && exec {shlex.join(inner)}"
    weka = lambda path, **kw: {"mountPath": path, "source": {"weka": BUCKET}, **kw}
    spec = {"version": "v2", "description": f"weka.py{' --write' if write else ''}: {cmd[:150]}", "tasks": [{
        "name": "weka", "image": {"beaker": IMAGE}, "command": ["bash", "-c", script], "result": {"path": "/results"}, "timeout": timeout,
        "datasets": [weka(f"/weka/{BUCKET}"), weka("/root", subPath=HOME)], "constraints": {"cluster": CLUSTERS},
        "context": {"priority": "normal", "minRuntime": "0s", "autoResume": False}}]}
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(spec, f); f.flush()
        rc, _, txt = beaker("experiment", "create", f.name, "--name", f"{name}-{time.strftime('%m%d%H%M%S')}-{secrets.token_hex(2)}", "--workspace", workspace)
    m = re.search(r"\b01[A-Z0-9]{24}\b", txt)
    if rc or not m: sys.exit(f"submit failed: {txt[-400:]}")
    eid = m.group(0); print(f"https://beaker.org/ex/{eid}", file=sys.stderr)
    if detach: return 0, None
    while True:
        time.sleep(3); rc, out, _ = beaker("experiment", "get", eid, "--format", "json")
        if rc: continue   # transient API error: the job keeps running
        jobs = json.loads(out)[0].get("jobs") or []; st = jobs[-1]["status"] if jobs else {}
        if st.get("finalized"): break
    _, log, _ = beaker("job", "logs", jobs[-1]["id"])
    for line in log.splitlines(): print(re.sub(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ?", "", line))
    if st.get("exitCode") is None: print(f"job was cancelled: {st.get('message') or st.get('canceledCode')}", file=sys.stderr)
    return st.get("exitCode", 1), (jobs[-1].get("result") or {}).get("beaker")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run"); r.add_argument("--write", action="store_true", help="run as root: the command can change and delete files on weka"); r.add_argument("cmd")
    r.add_argument("--detach", action="store_true", help="submit and return, e.g. for a driver script that runs for days (also raise --timeout)")
    p = sub.add_parser("pull"); p.add_argument("-o", "--out", required=True, type=Path); p.add_argument("--max-mb", type=int, default=2000)
    p.add_argument("paths", nargs="+", help="paths or quoted globs, relative to /root/EMO or absolute")
    for s in (r, p): s.add_argument("--timeout", default="30m"); s.add_argument("--workspace", default="ai2/flex2")
    a = ap.parse_args()
    if a.mode == "run": sys.exit(job(a.cmd, a.write, a.timeout, "weka-run", a.workspace, a.detach)[0])
    rc, ds = job(PULL.format(pats=" ".join(shlex.quote(x) for x in a.paths), cap=a.max_mb), False, a.timeout, "weka-pull", a.workspace)
    if rc: sys.exit(rc)
    a.out.mkdir(parents=True, exist_ok=True); rc, _, txt = beaker("dataset", "fetch", ds, "-o", str(a.out))
    sys.exit(f"download of {ds} failed: {txt[-400:]}" if rc else print(f"-> {a.out}"))


if __name__ == "__main__":
    main()
