#!/usr/bin/env python3
"""LR x training-length sweep of the paper-ready 275M standard MoE 512e (tiny275m.py): what LR should a 130B run use?

  trunks   constant LR {3e-4, 6e-4, 1.2e-3, 2.4e-3} from scratch to step 54,932 (28.8B tokens), checkpoints at the branch steps; 4.8e-3 to 7.2B only
  baseline the 130B run at the LR the sweep points to, last 10% decayed (saved under paper_ready/baseline/)
  lb       load-balancing weight {0, 0.001, 0.1} instead of 0.01, at LR 1.2e-3, decayed at 8B and 16B (saved under paper_ready/lb_sweep/)
  decays   from each trunk, 10% linear decay to 0 ending at 4B, 8B, 16B and 32B tokens (the decay is the last 10% of that length), scored at the end
Launch config (hardcoded below) and state live here, so one command is the whole sweep. It is idempotent: it submits what can run, re-submits what
ended early (runs resume from their own folder, on any node count), and prints the score of everything finished. Progress is read from the job logs
(no weka mount needed); which jobs belong to a run is kept in claude_outputs/paper_ready/lr_sweep.json. Commit and push before submitting.

  python3 scripts/paper_ready/lr_sweep.py                     # status only
  python3 scripts/paper_ready/lr_sweep.py --submit            # one pass: submit / re-submit
  python3 scripts/paper_ready/lr_sweep.py --submit --only trunk_lr3e-4 --nodes 8
"""
import argparse, calendar, fcntl, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "claude_outputs/paper_ready/lr_sweep.json"
W = "/weka/oe-training-default/ryanwang/EMO/paper_ready"; SAVE = f"{W}/lr_sweep"
BATCH = 64 * 8192
LRS = ["3e-4", "6e-4", "1.2e-3", "2.4e-3", "4.8e-3"]
LENGTHS = {lr: (4, 8, 16, 32) for lr in LRS} | {"4.8e-3": (4, 8)}                # 4.8e-3 added 2026-12-17: at 4B the best of the first four was the highest, 2.4e-3
HORIZONS = {h: -(-h * 10**9 // BATCH) for h in (4, 8, 16, 32)}                    # total steps
DECAY = {h: round(s / 10) for h, s in HORIZONS.items()}                          # last 10%
BRANCH = {h: s - DECAY[h] for h, s in HORIZONS.items()}                          # 6867, 13733, 27466, 54932
IMAGE = "akshitab/olmo-core-tch2130cu129-sm80-2026-09-11"                        # torch 2.13 + flash-attn 2, which OLMo-core main's KDA kernel needs
ENV = {"PYTHONPATH": "external/OLMo-core-v3/src", "GANTRY_INSTALL_CMD": "uv pip install --system --break-system-packages -e 'external/OLMo-core-v3[beaker,wandb,fla]' wandb==0.24.0",
       "OLMO_CORE_VERSION": "3.0.0", "OLMOE3_SAVE_ROOT": SAVE, "OLMOE3_EMO": "0", "OLMOE3_LB_WEIGHT": "0.01", "OLMOE3_WEIGHT_DECAY": "0.1", "OLMOE3_WANDB_TAGS": "lr_sweep"}
NODES = {"trunk": 4, "decay": 4, "baseline": 8, "joint": 4}   # 1 and 2 nodes run out of memory (8 and 4 sequences per H100)
MAX_LAUNCHES = 12
LB_WEIGHTS, LB_LR = ["0", "0.001", "0.1"], "1.2e-3"   # the recipe (and every run above) uses 0.01
# The 130B baseline at the LR the sweep points to (extrapolations range from 3.5e-4 to 5.3e-4; 4.5e-4 is the middle in log LR), last 10% decayed to 0.
# Permanent checkpoints at 10, 20, 30, 50, 70 and 100B tokens (constant LR), before the decay (117B) and at the end.
BASE_STEPS = -(-130 * 10**9 // BATCH); BASE_DECAY = round(BASE_STEPS / 10); BASE_FIXED = [*(round(b * 1e9 / BATCH) for b in (10, 20, 30, 50, 70, 100)), BASE_STEPS - BASE_DECAY]


def runs():
    for lr in LRS:
        b = [BRANCH[h] for h in LENGTHS[lr]]
        yield f"trunk_lr{lr}", "trunk", {"OLMOE3_LR": lr, "OLMOE3_STEPS": b[-1], "OLMOE3_FIXED_STEPS": ",".join(map(str, b))}, None
    for h in HORIZONS:
        for lr in [x for x in LRS if h in LENGTHS[x]]:
            yield f"decay_lr{lr}_{h}b", "decay", {"OLMOE3_LR": lr, "OLMOE3_STEPS": HORIZONS[h], "OLMOE3_DECAY_STEPS": DECAY[h], "OLMOE3_KEEP_FINAL": 0,
                "OLMOE3_LOAD_PATH": f"{SAVE}/trunk_lr{lr}/step{BRANCH[h]}"}, (f"trunk_lr{lr}", BRANCH[h])
    # Load-balancing weight ablation: the 16B recipe at LR 1.2e-3 (the best grid LR at 8B and 16B) with the weight changed from scratch; the reference
    # (weight 0.01) is trunk_lr1.2e-3 and its 8B / 16B decays above.
    for w in LB_WEIGHTS:
        e = {"OLMOE3_LR": LB_LR, "OLMOE3_LB_WEIGHT": w, "OLMOE3_SAVE_ROOT": f"{W}/lb_sweep", "OLMOE3_WANDB_TAGS": "lb_sweep"}
        yield f"lb{w}_trunk", "trunk", {**e, "OLMOE3_STEPS": BRANCH[16], "OLMOE3_FIXED_STEPS": f"{BRANCH[8]},{BRANCH[16]}"}, None
        for h in (8, 16):
            yield f"lb{w}_decay_{h}b", "decay", {**e, "OLMOE3_STEPS": HORIZONS[h], "OLMOE3_DECAY_STEPS": DECAY[h], "OLMOE3_KEEP_FINAL": 0,
                "OLMOE3_LOAD_PATH": f"{W}/lb_sweep/lb{w}_trunk/step{BRANCH[h]}"}, (f"lb{w}_trunk", BRANCH[h])
    yield "std512_130b_lr4.5e-4", "baseline", {"OLMOE3_LR": "4.5e-4", "OLMOE3_STEPS": BASE_STEPS, "OLMOE3_DECAY_STEPS": BASE_DECAY, "OLMOE3_FIXED_STEPS": ",".join(map(str, BASE_FIXED)),
        "OLMOE3_SAVE_ROOT": f"{W}/baseline", "OLMOE3_WANDB_TAGS": "baseline"}, None
    # EMO with 20% random-pool documents ("mix20"), joint to 130B at the same LR and decay: the start model of the split experiments (its 10B checkpoint) and their joint baseline
    yield "emo_mix20_130b_lr4.5e-4", "joint", {"OLMOE3_LR": "4.5e-4", "OLMOE3_EMO": 1, "OLMOE3_EMO_RANDOM_FRAC": "0.2", "OLMOE3_STEPS": BASE_STEPS, "OLMOE3_DECAY_STEPS": BASE_DECAY,
        "OLMOE3_FIXED_STEPS": ",".join(map(str, BASE_FIXED)), "OLMOE3_SAVE_ROOT": f"{W}/baseline", "OLMOE3_WANDB_TAGS": "baseline"}, None


def beaker(*args):
    r = subprocess.run(["beaker", *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def refresh(x):
    """Update one launch {id, nodes, ...} from Beaker: state, queue time, scores and checkpoints seen in its log."""
    if x.get("final"): return
    out = beaker("experiment", "get", x["id"], "--format", "json")
    if out is None: return
    jobs = json.loads(out)[0].get("jobs") or []; st = [j["status"] for j in jobs]
    x["state"] = "queued" if not st or not all(s.get("started") for s in st) else "running"
    if st:
        x["created"] = min(s["created"] for s in st)
        if all(s.get("started") for s in st): x["started"] = max(s["started"] for s in st)
    ended = bool(st) and all(s.get("finalized") for s in st)
    if x["state"] == "running" or ended:
        log = [j for j in jobs if j["status"].get("started") and str(j.get("execution", {}).get("replicaRank") or j.get("replicaRank") or 0) == "0"] or jobs
        txt = re.sub(r"\x1b\[[0-9;]*m", "", beaker("job", "logs", log[-1]["id"], *(["--since", x["since"]] if x.get("since") else [])) or "")
        stamps = re.findall(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", txt, re.M)
        for m in re.finditer(r"HELDOUT (\{.*?\})", txt):
            try: d = json.loads(m.group(1))
            except json.JSONDecodeError: continue   # a log line cut or interleaved by another rank's output; the result file on weka is the record
            x.setdefault("ce", {})[str(d["step"])] = d
        x["ckpt"] = sorted({int(s) for s in re.findall(r"Saving checkpoint for step (\d+) to(?:(?!Saving checkpoint).)*?Checkpoint saved", txt, re.S)} | set(x.get("ckpt", [])))
        p = re.findall(r"\[step=(\d+)/\d+", txt); x["step"] = int(p[-1]) if p else x.get("step"); t = re.findall(r"throughput/device/TPS[^=]*=([\d,.]+)", txt)
        # next time, read from 10 minutes before the end of this log (long enough to see a whole checkpoint save)
        if stamps: x["since"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(calendar.timegm(time.strptime(stamps[-1], "%Y-%m-%dT%H:%M:%S")) - 600))
        l = re.findall(r"train/CE loss=([\d.]+)", txt); x["loss"] = float(l[-1]) if l else x.get("loss")
        if t: x["tps"] = float(t[-1].replace(",", ""))
        if ended: x["tail"] = "\n".join(txt.splitlines()[-40:])
    if ended: x["state"] = "ended"; x["exit"] = [s.get("exitCode") for s in st]; x["final"] = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", action="store_true"); ap.add_argument("--only", help="regex on run names"); ap.add_argument("--nodes", type=int, choices=[4, 8])
    ap.add_argument("--export", action="store_true", help="write the scores to results/lr_sweep.json, the input of report_section.py")
    a = ap.parse_args(); STATE.parent.mkdir(parents=True, exist_ok=True); lock = open(STATE.with_suffix(".lock"), "w"); fcntl.flock(lock, fcntl.LOCK_EX); S = json.loads(STATE.read_text()) if STATE.exists() else {}
    R = list(runs())
    for name, *_ in R:
        for x in S.get(name, []): refresh(x)
    STATE.write_text(json.dumps(S, indent=1)); ckpt = lambda n: {c for x in S.get(n, []) for c in x.get("ckpt", [])}
    if a.export:
        ce = {n: {k: v for x in L for k, v in x.get("ce", {}).items()} for n, L in S.items()}; pick = lambda d: {k: d[k] for k in ("step", "val", "report")} if d else None
        f = Path(__file__).parent / "results/lr_sweep.json"; f.parent.mkdir(exist_ok=True); old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({"lrs": LRS, "horizons": {str(h): n for h, n in HORIZONS.items()}, "decay": {str(h): {lr: {"start": pick(ce.get(f"trunk_lr{lr}", {}).get(str(BRANCH[h]))),
                     "resumed": pick(ce.get(f"decay_lr{lr}_{h}b", {}).get(str(BRANCH[h]))), "end": pick(ce.get(f"decay_lr{lr}_{h}b", {}).get(str(HORIZONS[h])))} for lr in LRS if h in LENGTHS[lr]} for h in HORIZONS},
                     "lb": {"lr": LB_LR, "weights": {w: {str(h): {"start": pick(ce.get(t, {}).get(str(BRANCH[h]))), "end": pick(ce.get(d.format(h), {}).get(str(HORIZONS[h])))} for h in (8, 16)}
                            for w, t, d in [("0.01", f"trunk_lr{LB_LR}", f"decay_lr{LB_LR}_{{}}b"), *((w, f"lb{w}_trunk", f"lb{w}_decay_{{}}b") for w in LB_WEIGHTS)]}},
                     "baseline": {"lr": "4.5e-4", "steps": BASE_STEPS, "ce": {k: pick(v) for k, v in sorted(ce.get("std512_130b_lr4.5e-4", {}).items(), key=lambda y: int(y[0]))}},
                     "jobs": {n: [x["id"] for x in L] for n, L in S.items()}, "takes": old.get("takes", []), "lb_takes": old.get("lb_takes", [])}, indent=1)); print(f"wrote {f}"); return
    for name, kind, env, dep in R:
        L = S.setdefault(name, []); last = int(env["OLMOE3_STEPS"]); ce = {k: v for x in L for k, v in x.get("ce", {}).items()}
        done = str(last) in ce and (kind == "decay" or last in ckpt(name)); x = L[-1] if L else {}
        if done: status = "DONE"
        elif x.get("state") in ("queued", "running"): status = x["state"]
        elif dep and dep[1] not in ckpt(dep[0]): status = "waiting for its branch point"
        elif len(L) >= MAX_LAUNCHES: status = f"STOPPED after {len(L)} launches"
        else: status = "ended early" if L else "ready"
        if a.submit and status in ("ready", "ended early") and (not a.only or re.search(a.only, name)):
            n = a.nodes or NODES[kind]; e = {**ENV, **env, "OLMOE3_RANK_MB": 8 // n}
            r = subprocess.run([sys.executable, str(ROOT / "scripts/remote/launch.py"), "--name", f"paper-{name}-{time.strftime('%m%d%H%M%S')}", "--nodes", str(n), "--torchrun", "--image", IMAGE,
                                "--min-runtime", "4h" if kind == "decay" else "8h", *[y for k, v in e.items() for y in ("--env", f"{k}={v}")], "--",
                                "python", "scripts/paper_ready/tiny275m.py", "train", name, "ai2/jupiter"], capture_output=True, text=True)
            m = re.search(r"beaker.org/ex/(\w+)", r.stdout)
            if not m: sys.exit(f"{name}: {r.stdout}{r.stderr}")
            L.append({"id": m.group(1), "nodes": n, "state": "queued"}); STATE.write_text(json.dumps(S, indent=1)); status = f"submitted on {n} node(s): https://beaker.org/ex/{m.group(1)}"
        info = f"step {x['step']:,}/{last:,} " if x.get("step") and not done else ""
        info += f"{x['tps'] * 8 * x['nodes'] / 1e6:.2f}M tok/s loss {x.get('loss')} " if x.get("tps") and status == "running" else ""
        print(f"{name:22s} {status:30s} {info}" + " ".join(f"{int(k):,}:{v['val']:.4f}/{v['report']:.4f}" for k, v in sorted(ce.items(), key=lambda y: int(y[0]))))


if __name__ == "__main__":
    main()
