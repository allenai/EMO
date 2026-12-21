#!/usr/bin/env python3
"""Split training on the paper-ready model: EMO with 20% random-pool documents ("mix20"), joint to 10B tokens, then K = 4 sub-models to 130B.

  joint     emo_mix20_130b_lr4.5e-4 (launched by lr_sweep.py): the start model (its 10B checkpoint, step 19,073) and, continued to 130B, the joint baseline
  cut       every MoE layer's 512 experts into 4 random groups of 128 (layer 0 is dense and is copied); everything else is copied to each sub-model
  sub<g>    sub-model g trains its own quarter of the stream between 10B and 117B (51,022 steps of 64 x 8,192 tokens each, so the four together
            see what the joint model sees), constant LR, EMO mix20 with pools of 16..128 experts, top-16
  then two ways to spend the last 10% (13B tokens, stream steps 223,160..247,956) on the LR decay to 0:
    split decay    each sub-model decays on its own quarter of those tokens (6,199 steps); the four are merged at the end and scored
    merged decay   the four are merged at 117B and the merged model decays over all of them (24,796 steps)
A variant is one LR for the sub-models after the split (the joint phase is always 4.5e-4); "lr4.5e-4" keeps the joint LR.

Like lr_sweep.py: idempotent, state in claude_outputs/paper_ready/split.json, progress read from the job logs. Checkpoint surgery (split_tools.py) runs
as small CPU jobs through scripts/remote/weka.py. Commit and push before submitting.
  python3 scripts/paper_ready/split.py [--submit] [--only <regex>]
"""
import argparse, fcntl, json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lr_sweep as L

ROOT = L.ROOT; STATE = ROOT / "claude_outputs/paper_ready/split.json"
K, JOINT, JOINT_STEP = 4, "emo_mix20_130b_lr4.5e-4", 19073
END, DECAY = L.BASE_STEPS, L.BASE_DECAY; PRE_END = END - DECAY                      # 247,956 / 24,796 / 223,160
N_PRE = [-(-(PRE_END - JOINT_STEP) // K)] * (K - 1); N_PRE.append(PRE_END - JOINT_STEP - sum(N_PRE))   # 51,022 x 3 + 51,021
A = [JOINT_STEP + sum(N_PRE[:g]) for g in range(K)]                               # where sub-model g starts in the stream
N_DEC = DECAY // K; D = [PRE_END + g * N_DEC for g in range(K)]; assert N_DEC * K == DECAY
R = f"{L.W}/split/mix20_k4"; RL = "paper_ready/split/mix20_k4"                     # on the workers / relative to /root/EMO in the CPU jobs
TOOLS = "paper_ready/tools_venv/bin/python scripts/paper_ready/split_tools.py"
EMO = {"OLMOE3_EMO": 1, "OLMOE3_EMO_RANDOM_FRAC": "0.2", "OLMOE3_WANDB_TAGS": "split,mix20_k4"}
VARIANTS = ["4.5e-4"]                                                             # sub-model LRs
MID = [38147, 57220, 95367, 133514, 190735]                                       # 20B..100B in total: where the joint runs are scored
CURVE = ["4.5e-4", "1e-3"]                                                                # sub-model LRs with a merged score at each of MID (see steps())
LRS = ["1.125e-4", "2.25e-4", "4.5e-4", "9e-4", "1.8e-3"]                          # sub-model LR ablation (see steps()); JOINT_LR is the LR before the split
FULL = ["1e-3"]                                                                   # sub-model LRs (in CURVE) whose 117B merge gets the merged decay: what the ablation extrapolates to at 130B
RP = [("rp10", 10, "1e-3", ""), ("w2rp10", 10, "1e-3", "1,3,5,7,9,11,13,15")]  # 4th: MoE layers kept whole (synced by each merge);                                                     # (tag, B tokens between re-partitions, sub-model LR): see steps()
JOINT_LR, LRS_MID = "4.5e-4", MID[:3]                                             # merge points of the ablation: 20B, 30B, 50B in total
WHOLE = [("w1", "1", "4.5e-4"), ("w3", "1,4,7,10,13", "1e-3"), ("w2", "1,3,5,7,9,11,13,15", "1e-3")]                                                   # (tag, MoE layers kept whole in every sub-model, sub-model LR): see steps()


def steps():
    """(name, kind, spec, deps). kind tool: spec = shell command for a CPU job; train: spec = env. deps: names that must be DONE first."""
    slices = " && ".join(f"{TOOLS} slice --src paper_ready/baseline/{JOINT}/step{JOINT_STEP} --groups {RL}/groups.json --group {g} --step {A[g]} --out {RL}/start/g{g}" for g in range(K))
    yield "cut", "tool", f"{TOOLS} partition --k {K} --seed 0 --out {RL}/groups.json && {slices}", [f"joint:{JOINT_STEP}"]
    for lr in VARIANTS:
        v = f"lr{lr}"; run = lambda n: f"mix20_k4_{v}_{n}"; e = {**EMO, "OLMOE3_LR": lr, "OLMOE3_SAVE_ROOT": f"{R}/runs"}; sub = {**e, "OLMOE3_NUM_EXPERTS": 512 // K}
        for g in range(K):
            yield run(f"sub{g}"), "train", {**sub, "OLMOE3_STEPS": A[g] + N_PRE[g], "OLMOE3_LOAD_PATH": f"{R}/start/g{g}/step{A[g]}"}, ["cut"]
        pre = [f"{RL}/runs/{run(f'sub{g}')}/step{A[g] + N_PRE[g]}" for g in range(K)]; subs = [run(f"sub{g}") for g in range(K)]
        yield run("to_decay"), "tool", " && ".join([f"{TOOLS} pin --src {pre[g]} --step {D[g]} --out {RL}/{v}/decay_start/g{g}" for g in range(K)] + [
            f"{TOOLS} merge {' '.join('--src ' + p for p in pre)} --groups {RL}/groups.json --step {PRE_END} --out {RL}/{v}/merged_117b"]), subs
        for g in range(K):
            yield run(f"sub{g}_decay"), "train", {**sub, "OLMOE3_STEPS": D[g] + N_DEC, "OLMOE3_DECAY_STEPS": N_DEC, "OLMOE3_LOAD_PATH": f"{R}/{v}/decay_start/g{g}/step{D[g]}"}, [run("to_decay")]
        yield run("merged_decay"), "train", {**e, "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DECAY, "OLMOE3_LOAD_PATH": f"{R}/{v}/merged_117b/step{PRE_END}"}, [run("to_decay")]
        dec = [f"{RL}/runs/{run(f'sub{g}_decay')}/step{D[g] + N_DEC}" for g in range(K)]
        yield run("merge_decayed"), "tool", f"{TOOLS} merge {' '.join('--src ' + p for p in dec)} --groups {RL}/groups.json --step {END} --out {RL}/{v}/merged_split_decay", [run(f"sub{g}_decay") for g in range(K)]
        # scores the merge of the four decayed sub-models: no steps left to train
        yield run("split_decay"), "train", {**e, "OLMOE3_STEPS": END, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{R}/{v}/merged_split_decay/step{END}"}, [run("merge_decayed")]
    # The loss curve of the merged model. Sub-models are trained again from the cut (the first runs kept no intermediate checkpoints) with a permanent
    # checkpoint wherever the four together have consumed MID tokens; each set of four is merged and scored, as is the final set at 117B.
    for lr in CURVE:
        v = f"lr{lr}"; run = lambda n: f"mix20_k4_{v}_curve_{n}"; e = {**EMO, "OLMOE3_LR": lr, "OLMOE3_SAVE_ROOT": f"{R}/runs"}; off = [(m - JOINT_STEP) // K for m in MID]
        for g in range(K):
            yield run(f"sub{g}"), "train", {**e, "OLMOE3_NUM_EXPERTS": 512 // K, "OLMOE3_STEPS": A[g] + N_PRE[g], "OLMOE3_FIXED_STEPS": ",".join(str(A[g] + o) for o in off),
                                            "OLMOE3_LOAD_PATH": f"{R}/start/g{g}/step{A[g]}"}, ["cut"]
        for m, at in [*zip(MID, ([A[g] + o for g in range(K)] for o in off)), (PRE_END, [A[g] + N_PRE[g] for g in range(K)])]:
            src = " ".join(f"--src {RL}/runs/{run(f'sub{g}')}/step{at[g]}" for g in range(K))
            yield run(f"merge{m}"), "tool", f"{TOOLS} merge {src} --groups {RL}/groups.json --step {m} --out {RL}/{v}/curve/merged", [f"{run(f'sub{g}')}:{at[g]}" for g in range(K)]
            yield run(f"merged{m}"), "train", {**e, "OLMOE3_STEPS": m, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{R}/{v}/curve/merged/step{m}"}, [run(f"merge{m}")]
    # Sub-model LR ablation, built like lr_sweep.py: for each LR the sub-models train from the cut at that LR (constant), and at each of LRS_MID the four
    # are merged and the merged model spends a further 1/9 of the tokens so far on the decay to 0 (so the decay is the last 10% of that budget: 22B,
    # 33B, 56B). Two decays per merge: from the sub-models' LR ("sub") and from the LR of the joint phase ("joint"); the same thing at 4.5e-4, whose
    # sub-models are the curve set above. The start-of-run score of a decay job is the merged model before decay.
    for lr in LRS:
        v = f"lr{lr}"; run = lambda n: f"mix20_k4_{v}_{n}"; e = {**EMO, "OLMOE3_SAVE_ROOT": f"{R}/runs", "OLMOE3_WANDB_TAGS": "split,mix20_k4,sub_lr"}; off = [(m - JOINT_STEP) // K for m in LRS_MID]
        if lr not in CURVE:
            for g in range(K):
                yield run(f"curve_sub{g}"), "train", {**e, "OLMOE3_LR": lr, "OLMOE3_NUM_EXPERTS": 512 // K, "OLMOE3_STEPS": A[g] + off[-1], "OLMOE3_FIXED_STEPS": ",".join(str(A[g] + o) for o in off[:-1]),
                                                      "OLMOE3_LOAD_PATH": f"{R}/start/g{g}/step{A[g]}"}, ["cut"]
        for m, o in zip(LRS_MID, off):
            src = " ".join(f"--src {RL}/runs/{run(f'curve_sub{g}')}/step{A[g] + o}" for g in range(K)); end = round(m / 0.9)
            yield run(f"lrs_merge{m}"), "tool", f"{TOOLS} merge {src} --groups {RL}/groups.json --step {m} --out {RL}/{v}/lrs/merged", [f"{run(f'curve_sub{g}')}:{A[g] + o}" for g in range(K)]
            for frm, peak in [("sub", lr)] + ([("joint", JOINT_LR)] if lr != JOINT_LR else []):
                yield run(f"dec{frm}_{m}"), "train", {**e, "OLMOE3_LR": peak, "OLMOE3_STEPS": end, "OLMOE3_DECAY_STEPS": end - m, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{R}/{v}/lrs/merged/step{m}"}, [run(f"lrs_merge{m}")]
    # The sub-model LR the ablation extrapolates to at 130B, run to the end: a curve set at that LR (above), whose 117B merge decays over the last 10%
    # from the sub-model LR and from the joint LR.
    for lr in FULL:
        v = f"lr{lr}"; run = lambda n: f"mix20_k4_{v}_{n}"; e = {**EMO, "OLMOE3_SAVE_ROOT": f"{R}/runs", "OLMOE3_WANDB_TAGS": "split,mix20_k4,sub_lr"}
        for frm, peak in [("sub", lr), ("joint", JOINT_LR)]:
            yield run(f"full_dec{frm}"), "train", {**e, "OLMOE3_LR": peak, "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DECAY, "OLMOE3_LOAD_PATH": f"{R}/{v}/curve/merged/step{PRE_END}"}, [run(f"curve_merge{PRE_END}")]
    # Re-partitioning: every `every` B tokens the four sub-models are merged and the merged model is cut again along a newly drawn random partition
    # (round r uses seed r, so round 0 is the fixed-partition cut). Within a round sub-model g trains the g-th quarter of that round's stream steps.
    # Each merged model is scored; the last round ends at 117B and its merge gets the merged decay. A round's slices and sub-model runs are deleted
    # once they are merged (the merged checkpoints are kept).
    for tag, every, lr, whole in RP:
        RP_, RPW = f"{RL}/{tag}/lr{lr}", f"{R}/{tag}/lr{lr}"; run = lambda n: f"mix20_k4{tag}_lr{lr}_{n}"; e = {**EMO, "OLMOE3_LR": lr, "OLMOE3_SAVE_ROOT": f"{RPW}/runs", "OLMOE3_WANDB_TAGS": f"split,mix20_k4{tag}"}
        Bd = [round(i * every * 1e9 / (64 * 8192)) for i in range(1, PRE_END * 64 * 8192 // int(every * 1e9) + 1)] + [PRE_END]; assert Bd[0] == JOINT_STEP
        for r, (b0, b1) in enumerate(zip(Bd, Bd[1:])):
            n = [-(-(b1 - b0) // K)] * (K - 1); n.append(b1 - b0 - sum(n)); st = [b0 + sum(n[:g]) for g in range(K)]
            src = f"paper_ready/baseline/{JOINT}/step{JOINT_STEP}" if r == 0 else f"{RP_}/merged/step{b0}"
            yield run(f"cut{r}"), "tool", " && ".join([f"{TOOLS} partition --k {K} --seed {r}{" --whole " + whole if whole else ""} --out {RP_}/r{r}/groups.json"] + [
                f"{TOOLS} slice --src {src} --groups {RP_}/r{r}/groups.json --group {g} --step {st[g]} --out {RP_}/r{r}/start/g{g}" for g in range(K)]), [f"joint:{JOINT_STEP}" if r == 0 else run(f"merge{b0}")]
            for g in range(K):
                yield run(f"r{r}_sub{g}"), "train", {**e, "OLMOE3_NUM_EXPERTS": 512 // K, **({"OLMOE3_WHOLE_LAYERS": whole} if whole else {}), "OLMOE3_STEPS": st[g] + n[g], "OLMOE3_LOAD_PATH": f"{RPW}/r{r}/start/g{g}/step{st[g]}"}, [run(f"cut{r}")]
            subs = [f"{RP_}/runs/{run(f'r{r}_sub{g}')}" for g in range(K)]
            yield run(f"merge{b1}"), "tool", " && ".join([f"{TOOLS} merge {' '.join(f'--src {subs[g]}/step{st[g] + n[g]}' for g in range(K))} --groups {RP_}/r{r}/groups.json --step {b1} --out {RP_}/merged",
                                                          f"rm -rf {RP_}/r{r}/start " + " ".join(subs)]), [run(f"r{r}_sub{g}") for g in range(K)]
            if b1 != PRE_END: yield run(f"merged{b1}"), "train", {**e, "OLMOE3_STEPS": b1, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{RPW}/merged/step{b1}"}, [run(f"merge{b1}")]
        yield run("merged_decay"), "train", {**e, "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DECAY, "OLMOE3_LOAD_PATH": f"{RPW}/merged/step{PRE_END}"}, [run(f"merge{PRE_END}")]
        if lr != JOINT_LR:   # the same anneal started from the LR before the split
            yield run("merged_decjoint"), "train", {**e, "OLMOE3_LR": JOINT_LR, "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DECAY, "OLMOE3_LOAD_PATH": f"{RPW}/merged/step{PRE_END}"}, [run(f"merge{PRE_END}")]
    # The reference for those decays: the joint run decayed the same way from its own checkpoints at LRS_MID.
    for m in LRS_MID:
        end = round(m / 0.9)
        yield f"mix20_joint_dec_{m}", "train", {**EMO, "OLMOE3_LR": JOINT_LR, "OLMOE3_SAVE_ROOT": f"{R}/runs", "OLMOE3_WANDB_TAGS": "split,mix20_k4,sub_lr", "OLMOE3_STEPS": end, "OLMOE3_DECAY_STEPS": end - m,
                                                "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{L.W}/baseline/{JOINT}/step{m}"}, [f"joint:{m}"]
    # Sub-models that keep some MoE layers whole (all 512 experts in each sub-model, averaged at a merge like any shared tensor), as the earlier
    # experiments did with their first MoE layer. Same cut of the other layers, same stream quarters; merged scores at MID, then the merged decay.
    for tag, whole, lr in WHOLE:
        B = f"{RL}/{tag}"; run = lambda n: f"mix20_k4{tag}_lr{lr}_{n}"; e = {**EMO, "OLMOE3_LR": lr, "OLMOE3_SAVE_ROOT": f"{R}/runs", "OLMOE3_WANDB_TAGS": f"split,mix20_k4{tag}"}
        src0 = f"paper_ready/baseline/{JOINT}/step{JOINT_STEP}"; off = [(m - JOINT_STEP) // K for m in MID]
        yield f"cut_{tag}", "tool", " && ".join([f"{TOOLS} partition --k {K} --seed 0 --whole {whole} --out {B}/groups.json"] + [
            f"{TOOLS} slice --src {src0} --groups {B}/groups.json --group {g} --step {A[g]} --out {B}/start/g{g}" for g in range(K)] + [   # then: merging the untouched slices must give back the model
            f"{TOOLS} merge {' '.join(f'--src {B}/start/g{g}/step{A[g]}' for g in range(K))} --groups {B}/groups.json --step {JOINT_STEP} --out {B}/check --same-as {src0}", f"rm -rf {B}/check"]), [f"joint:{JOINT_STEP}"]
        for g in range(K):
            yield run(f"sub{g}"), "train", {**e, "OLMOE3_NUM_EXPERTS": 512 // K, "OLMOE3_WHOLE_LAYERS": whole, "OLMOE3_STEPS": A[g] + N_PRE[g], "OLMOE3_FIXED_STEPS": ",".join(str(A[g] + o) for o in off),
                                            "OLMOE3_LOAD_PATH": f"{R}/{tag}/start/g{g}/step{A[g]}"}, [f"cut_{tag}"]
        for m, at in [*zip(MID, ([A[g] + o for g in range(K)] for o in off)), (PRE_END, [A[g] + N_PRE[g] for g in range(K)])]:
            src = " ".join(f"--src {RL}/runs/{run(f'sub{g}')}/step{at[g]}" for g in range(K))
            yield run(f"merge{m}"), "tool", f"{TOOLS} merge {src} --groups {B}/groups.json --step {m} --out {B}/lr{lr}/merged", [f"{run(f'sub{g}')}:{at[g]}" for g in range(K)]
            if m != PRE_END: yield run(f"merged{m}"), "train", {**e, "OLMOE3_STEPS": m, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{R}/{tag}/lr{lr}/merged/step{m}"}, [run(f"merge{m}")]
        yield run("merged_decay"), "train", {**e, "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DECAY, "OLMOE3_LOAD_PATH": f"{R}/{tag}/lr{lr}/merged/step{PRE_END}"}, [run(f"merge{PRE_END}")]
        if lr != JOINT_LR:   # the same anneal started from the LR before the split
            yield run("merged_decjoint"), "train", {**e, "OLMOE3_LR": JOINT_LR, "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DECAY, "OLMOE3_LOAD_PATH": f"{R}/{tag}/lr{lr}/merged/step{PRE_END}"}, [run(f"merge{PRE_END}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", action="store_true"); ap.add_argument("--only", help="regex on step names")
    ap.add_argument("--export", action="store_true", help="write the scores to results/split.json, an input of report_section.py"); a = ap.parse_args()
    lock = open(STATE.with_suffix(".lock"), "w"); fcntl.flock(lock, fcntl.LOCK_EX); S = json.loads(STATE.read_text()) if STATE.exists() else {}
    save = lambda: STATE.write_text(json.dumps(S, indent=1))
    J = json.loads(L.STATE.read_text()).get(JOINT, []) if L.STATE.exists() else []; done = {f"joint:{c}" for x in J for c in x.get("ckpt", [])}
    if a.export:
        pick = lambda d: {k: d[k] for k in ("val", "report")} if d else None; ce = lambda n, step: pick(next((x["ce"][str(step)] for x in S.get(n, []) if str(step) in x.get("ce", {})), None))
        V = {}
        for lr in VARIANTS:
            run = lambda n: f"mix20_k4_lr{lr}_{n}"
            V[lr] = {"sub": [{"start": ce(run(f"sub{g}"), A[g]), "pre": ce(run(f"sub{g}"), A[g] + N_PRE[g]), "decayed": ce(run(f"sub{g}_decay"), D[g] + N_DEC)} for g in range(K)],
                     "merged_pre": ce(run("merged_decay"), PRE_END), "merged_decay": ce(run("merged_decay"), END), "split_decay": ce(run("split_decay"), END)}
            if lr in CURVE:   # the second set of sub-models: merged and single-sub-model scores where the four together have consumed m steps
                at = {m: [A[g] + (m - JOINT_STEP) // K for g in range(K)] for m in MID}; at[PRE_END] = [A[g] + N_PRE[g] for g in range(K)]
                V[lr]["curve"] = {str(m): {"merged": ce(run(f"curve_merged{m}"), m), "sub": [ce(run(f"curve_sub{g}"), at[m][g]) for g in range(K)]} for m in at}
        W = {}   # sub-models that keep some MoE layers whole: same curve, merged decay only
        for tag, whole, lr in WHOLE:
            run = lambda n: f"mix20_k4{tag}_lr{lr}_{n}"; at = {m: [A[g] + (m - JOINT_STEP) // K for g in range(K)] for m in MID}; at[PRE_END] = [A[g] + N_PRE[g] for g in range(K)]
            W[tag] = {"layers": whole, "lr": lr, "start": [ce(run(f"sub{g}"), A[g]) for g in range(K)], "merged_decay": ce(run("merged_decay"), END),
                      "curve": {str(m): {"merged": ce(run("merged_decay"), m) if m == PRE_END else ce(run(f"merged{m}"), m), "sub": [ce(run(f"sub{g}"), at[m][g]) for g in range(K)]} for m in at}}
        # sub-model LR ablation: per LR and merge point, the merged model before decay and after a decay from the sub-model LR / the joint LR
        E = {str(m): str(round(m / 0.9)) for m in LRS_MID}; one = lambda n, m: {"pre": ce(n, m), "end": ce(n, E[str(m)])}
        G = {"joint_lr": JOINT_LR, "lrs": LRS, "mid": LRS_MID, "end": E, "joint": {str(m): one(f"mix20_joint_dec_{m}", m) for m in LRS_MID},
             "runs": {lr: {str(m): {"sub": one(f"mix20_k4_lr{lr}_decsub_{m}", m), "joint": one(f"mix20_k4_lr{lr}_dec{'sub' if lr == JOINT_LR else 'joint'}_{m}", m)} for m in LRS_MID} for lr in LRS}}
        # the 130B runs at a raised sub-model LR: merged scores before decay at every merge point, then the merged anneal from that LR and from JOINT_LR
        def long(label, lr, curve, decs):   # curve: step -> candidate (run name) list; decs: (from sub LR, from JOINT_LR) run names
            c = {str(m): next((x for x in (ce(n, m) for n in names) if x), None) for m, names in curve.items()}
            return {"label": label, "lr": lr, "curve": c, "dec_sub": ce(decs[0], END), "dec_joint": ce(decs[1], END)}
        Lg = []
        for lr in FULL:
            Lg.append(long("all layers split, fixed partition", lr, {m: [f"mix20_k4_lr{lr}_curve_merged{m}"] for m in MID + [PRE_END]}, (f"mix20_k4_lr{lr}_full_decsub", f"mix20_k4_lr{lr}_full_decjoint")))
        for tag, whole, lr in WHOLE:
            if lr == JOINT_LR: continue
            run = lambda n: f"mix20_k4{tag}_lr{lr}_{n}"
            Lg.append(long(f"MoE layers {whole} whole, fixed partition, never synced", lr, {m: [run(f"merged{m}"), run("merged_decay")] for m in MID + [PRE_END]}, (run("merged_decay"), run("merged_decjoint"))))
        for tag, every, lr, whole in RP:
            run = lambda n: f"mix20_k4{tag}_lr{lr}_{n}"; Bd = [round(i * every * 1e9 / (64 * 8192)) for i in range(2, PRE_END * 64 * 8192 // int(every * 1e9) + 1)] + [PRE_END]
            Lg.append(long((f"MoE layers {whole} whole" if whole else "all layers split") + f", merged and re-partitioned every {every}B", lr, {m: [run(f"merged{m}"), run("merged_decay")] for m in Bd}, (run("merged_decay"), run("merged_decjoint"))))
        f = Path(__file__).parent / "results/split.json"; old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({"k": K, "split_step": JOINT_STEP, "pre_end": PRE_END, "end": END, "variants": V, "whole": W, "lrs": G, "lrs_takes": old.get("lrs_takes", []), "long": Lg, "long_takes": old.get("long_takes", []),
                                 "joint": {k: pick(v) for k, v in sorted(((k, v) for x in J for k, v in x.get("ce", {}).items()), key=lambda y: int(y[0]))},
                                 "jobs": {n: [x["id"] for x in X if "id" in x] for n, X in S.items()}, "takes": old.get("takes", [])}, indent=1)); print(f"wrote {f}"); return
    for name, kind, spec, deps in steps():
        X = S.setdefault(name, []); status = info = ""
        if kind == "train":
            for x in X: L.refresh(x)
            save(); last = int(spec["OLMOE3_STEPS"]); ce = {k: v for x in X for k, v in x.get("ce", {}).items()}; x = X[-1] if X else {}
            saved = str(spec.get("OLMOE3_KEEP_FINAL", 1)) == "0" or last in {c for y in X for c in y.get("ckpt", [])}
            done |= {f"{name}:{c}" for y in X for c in y.get("ckpt", [])}
            if str(last) in ce and saved: status = "DONE"
            elif x.get("state") in ("queued", "running"): status = x["state"]
            elif len(X) >= L.MAX_LAUNCHES: status = f"STOPPED after {len(X)} launches"
            info = (f"step {x['step']:,}/{last:,} " if x.get("step") and status != "DONE" else "") + " ".join(f"{int(k):,}:{v['val']:.4f}/{v['report']:.4f}" for k, v in sorted(ce.items(), key=lambda y: int(y[0])))
        else:
            status = "DONE" if any(x.get("ok") for x in X) else f"STOPPED: failed {len(X)} times" if len(X) >= 2 else ""
        if not status: status = "waiting" if not set(deps) <= done else ("ended early" if X else "ready")
        if status == "DONE": done.add(name)
        if a.submit and status in ("ready", "ended early") and (not a.only or re.search(a.only, name)):
            if kind == "tool":
                X.append({"t": time.strftime("%FT%TZ", time.gmtime())}); save()
                r = subprocess.run([sys.executable, str(ROOT / "scripts/remote/weka.py"), "run", "--write", "--timeout", "3h", f"set -e; git pull -q --ff-only origin ryanyxw/emo_extend || {{ sleep $((RANDOM % 40 + 10)); git pull -q --ff-only origin ryanyxw/emo_extend; }}; {spec}"], capture_output=True, text=True)
                X[-1].update(ok=r.returncode == 0, tail=(r.stdout + r.stderr)[-1500:]); save(); status = "DONE" if r.returncode == 0 else "FAILED (see split.json)"
                if r.returncode == 0: done.add(name)
            else:
                mr = spec.pop("_MIN_RUNTIME", None); nn = str(spec.pop("_NODES", 4)); e = {**L.ENV, **spec, "OLMOE3_RANK_MB": 2}
                r = subprocess.run([sys.executable, str(ROOT / "scripts/remote/launch.py"), "--name", f"paper-{name}-{time.strftime('%m%d%H%M%S')}", "--nodes", nn, "--torchrun", "--image", L.IMAGE,
                                    "--min-runtime", mr or ("8h" if "DECAY" not in "".join(spec) and int(spec["OLMOE3_STEPS"]) != END else "4h"), *[y for k, v in e.items() for y in ("--env", f"{k}={v}")], "--",
                                    "python", "scripts/paper_ready/tiny275m.py", "train", name, "ai2/jupiter"], capture_output=True, text=True)
                m = re.search(r"beaker.org/ex/(\w+)", r.stdout)
                if not m: sys.exit(f"{name}: {r.stdout}{r.stderr}")
                X.append({"id": m.group(1), "nodes": int(nn), "state": "queued"}); save(); status = f"submitted: https://beaker.org/ex/{m.group(1)}"
        print(f"{name:34s} {status:30s} {info}")


if __name__ == "__main__":
    main()
