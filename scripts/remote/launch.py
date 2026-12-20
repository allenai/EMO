#!/usr/bin/env python3
"""Launch a GPU job from a machine with only python3, git and a logged-in `beaker` CLI (no gantry, gh, olmo_core or weka mount). The spec is
copied from the last job of the sparse_experts experiments, so image, setup, secrets, weka mount, cluster (ai2/jupiter), priority (urgent),
min-runtime (8h) and workspace (ai2/flex2, whose default budget is ai2/oe-other) are the ones those jobs used; only what you pass is changed.

  python3 scripts/remote/launch.py --name my-eval --gpus 1 -- python scripts/... --out-dir /weka/oe-training-default/ryanwang/EMO/...
  python3 scripts/remote/launch.py --name my-train --nodes 4 --env OLMOE3_LR=4e-4 ... -- python scripts/sparse_experts/olmoe3_275m.py train <run> ai2/jupiter ...

Jobs clone GitHub at HEAD, so commit and push first. With --nodes > 1 (or --torchrun on one node) the command runs under torchrun. The reference training job's
OLMOE3_* recipe settings are NOT inherited (a forgotten one would silently change the model): pass each with --env, or --inherit-recipe to
start from them. --dry-run prints the spec without submitting. For real runs, keep the call in a checked-in script (CLAUDE.md).
"""
import argparse, json, random, re, shlex, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_SINGLE = "01M8X8CX6K24MEXP217PH6QQ4C"   # joint4e4-evals (2026-12-03), 1 node
REF_MULTI = "01M8T0ZAB4ENHVRYZ4TWMHEP8Y"    # olmoe3_275m_mix20_lr4e-4_130b training (2026-12-02), 4 nodes x 8 GPUs, torchrun
# where the recipe reads data and writes checkpoints: the same for every run
PATHS = {"OLMOE3_DATA_ROOT", "OLMOE3_SAVE_ROOT", "OLMOE3_WORK_DIR"}
BAD_HOSTS = Path(__file__).with_name("bad_hosts.txt")   # nodes to keep jobs off


def git(*args): return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True); ap.add_argument("--gpus", type=int, default=8, help="per node"); ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--env", action="append", default=[], metavar="K=V"); ap.add_argument("--inherit-recipe", action="store_true")
    ap.add_argument("--min-runtime", default="8h", help="protected from preemption this long; shorter schedules sooner"); ap.add_argument("--timeout", help="e.g. 24h")
    ap.add_argument("--priority", help="default: the reference job's"); ap.add_argument("--workspace", default="ai2/flex2"); ap.add_argument("--ref", help="copy another job's spec")
    ap.add_argument("--image", help="Beaker image (default: the reference job's)"); ap.add_argument("--torchrun", action="store_true", help="also use torchrun on a single node")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("cmd", nargs=argparse.REMAINDER); a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd: sys.exit("no command")
    head, branch = git("rev-parse", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
    remote = git("ls-remote", "origin", f"refs/heads/{branch}").split()
    if not remote or remote[0] != head: sys.exit(f"HEAD {head[:9]} of {branch} is not pushed: the job could not clone it")
    dirty = git("status", "--short", "-uno")
    if dirty: print(f"note: uncommitted changes are not in the job:\n{dirty}", file=sys.stderr)

    ref = a.ref or (REF_MULTI if a.nodes > 1 else REF_SINGLE)
    r = subprocess.run(["beaker", "experiment", "spec", ref, "--format", "json"], capture_output=True, text=True)
    if r.returncode: sys.exit(f"spec of {ref} failed: {(r.stdout + r.stderr)[-300:]}")
    spec = json.loads(r.stdout[r.stdout.index("{"):]); t = spec["tasks"][0]   # a multi-node job comes back as one identical task per node
    t.update(name="main", arguments=cmd); t["resources"]["gpuCount"] = a.gpus; t["context"]["minRuntime"] = a.min_runtime
    if a.image: t["image"] = {"beaker": a.image}
    if a.torchrun and a.nodes == 1: t["arguments"] = cmd = ["torchrun", "--standalone", f"--nproc-per-node={a.gpus}", *(cmd[1:] if cmd[0] == "python" else cmd)]
    if a.priority: t["context"]["priority"] = a.priority
    t.pop("timeout", None); t.pop("synchronizedStartTimeout", None)   # come back as nanoseconds, which `create` rejects
    if a.timeout: t["timeout"] = a.timeout
    if a.nodes > 1: t.update(replicas=a.nodes, leaderSelection=True, synchronizedStartTimeout="90m")
    env = {e["name"]: e for e in t["envVars"]}; new = {"GIT_REF": head, "NUM_NODES": a.nodes, "GANTRY_TASK_NAME": "main"}
    if not a.inherit_recipe: env = {k: e for k, e in env.items() if not k.startswith("OLMOE3_") or k in PATHS}
    if a.nodes > 1: new["GANTRY_RDZV_ID"] = random.randint(1, 9999)
    if a.nodes > 1 or a.torchrun: new |= {"OLMOE3_NUM_NODES": a.nodes, "OLMOE3_NUM_GPUS": a.gpus}
    for kv in a.env:
        k, eq, v = kv.partition("=")
        if not eq: sys.exit(f"--env {kv}: expected K=V")
        new[k] = v
    env |= {k: {"name": k, "value": str(v)} for k, v in new.items()}
    t["envVars"] = list(env.values()); spec["tasks"] = [t]; spec["description"] = f"{a.name} ({head[:9]})"

    bad = {l.strip() for l in BAD_HOSTS.read_text().splitlines() if l.strip() and not l.startswith("#")} if BAD_HOSTS.exists() else set()
    if bad:   # Beaker has no "not this node": name every other node of the cluster(s) instead
        hosts = []
        for c in t["constraints"]["cluster"]:
            r = subprocess.run(["beaker", "cluster", "nodes", c, "--format", "json"], capture_output=True, text=True)
            if r.returncode: sys.exit(f"nodes of {c} failed: {(r.stdout + r.stderr)[-300:]}")
            hosts += [n["hostname"] for n in json.loads(r.stdout[r.stdout.index("["):]) if n["hostname"] not in bad]
        cluster = "/".join(t["constraints"].pop("cluster")); t["constraints"]["hostname"] = sorted(hosts)   # Beaker takes cluster or hostname, not both
        print(f"  keeping off {len(bad)} node(s) in {BAD_HOSTS.name}; {len(hosts)} allowed", file=sys.stderr)
    else: cluster = "/".join(t["constraints"]["cluster"])
    print(f"{a.name}: {a.nodes} node(s) x {a.gpus} GPU, {cluster}, {t['context']['priority']}, min-runtime {a.min_runtime}, {a.workspace}, {head[:9]}\n  {shlex.join(cmd)}", file=sys.stderr)
    for k, e in env.items():
        if k.startswith("OLMOE3_"): print(f"  {k}={e['value']}{'' if k in new else '   (from the reference job)'}", file=sys.stderr)
    if a.dry_run: print(json.dumps(spec, indent=1)); return
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(spec, f); f.flush()
        r = subprocess.run(["beaker", "experiment", "create", f.name, "--name", a.name, "--workspace", a.workspace], capture_output=True, text=True)
    txt = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr); m = re.search(r"\b01[A-Z0-9]{24}\b", txt)
    if r.returncode or not m: sys.exit(f"create {a.name} failed: {txt[-400:]}")
    print(f"https://beaker.org/ex/{m.group(0)}")


if __name__ == "__main__":
    main()
