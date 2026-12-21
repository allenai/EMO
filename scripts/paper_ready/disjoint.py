#!/usr/bin/env python3
"""The disjoint-training research loop (see DISJOINT_LOOP.md for the setting, the log of what was tried and the current best).

Setting: the joint EMO mix20 checkpoint at 10B tokens is cut into K=4 sub-models; they train separately on disjoint parts of the 10B-20B stream
(sub-model g of a round reads that round's g-th quarter), optionally merged and re-cut in between; the 20B merge then anneals to 0 over a further
2.2B tokens (the last 10% of a 22.2B budget). The one number that decides: held-out CE (tuning set) of the annealed merged model, against the joint
run annealed the same way (mix20_joint_dec_38147 of split.py).

Every experiment is one dict in EXPS; its steps run through split.py's machinery with its own state file claude_outputs/paper_ready/disjoint/<tag>.json:
  cut<r>        partition (seed r if redraw else 0) + slice the round's start model (the joint 10B checkpoint, then each merge)
  r<r>_sub<g>   the four sub-models of round r
  merge<step>   merge (options: `merge`), then delete that round's slices and sub-model runs
  dec           the anneal of the 20B merge; its start-of-run score is the merged model before the anneal
  clean         delete the experiment's checkpoints (scores live in the state file)
An experiment with `src` skips training: it merges existing sub-model checkpoints (to try merge variants cheaply).

  python3 scripts/paper_ready/disjoint.py                    # status of every experiment
  python3 scripts/paper_ready/disjoint.py --exp <tag> --submit
  python3 scripts/paper_ready/disjoint.py --active 3         # the first 3 unfinished tags (what the keeper works on)
  python3 scripts/paper_ready/disjoint.py --export           # results/disjoint.json + a markdown table on stdout
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lr_sweep as L
import split as SP

K, B0, B1 = SP.K, 19073, 38147; END = round(B1 / 0.9); DEC = END - B1           # 10B, 20B, 22.2B (42,386); anneal 4,239 steps
JOINT_CKPT = f"paper_ready/baseline/{SP.JOINT}/step{B0}"; TOOLS = SP.TOOLS; SDIR = SP.ROOT / "claude_outputs/paper_ready/disjoint"
JOINT_LR = "4.5e-4"; TARGET = "mix20_joint_dec_38147"                              # the joint reference lives in split.py's state
OLD = lambda lr: ([f"{SP.RL}/runs/mix20_k4_lr{lr}_curve_sub{g}/step{SP.A[g] + (B1 - B0) // K}" for g in range(K)], f"{SP.RL}/groups.json")   # the LR ablation's sub-models at 20B

# Defaults of an experiment; EXPS entries override. Order = priority.
DEF = dict(lr=JOINT_LR,      # sub-model LR
           dec_lr=JOINT_LR,  # the anneal starts from this LR
           whole="",         # MoE layers kept whole in every sub-model ("all": nothing is cut, 4 full copies)
           rounds=1,         # merges between 10B and 20B, the last one included (1 = no sync; 0 = no split phase at all: the 10B model goes straight to the anneal)
           joint_bs=0,       # diagnostic, not a split: ONE full model trains 10B-20B at this batch (256 = the limit of 4 copies synced every step), 16 nodes
           grp=False,        # with joint_bs: the one model trains as K sub-models synced every step (tiny275m.py OLMOE3_GROUPS): shared weights see the whole batch, each expert only its group's quarter
           bs=64,            # sub-model batch in sequences: 16 = each sub-model takes as many optimizer steps on its quarter as the joint run takes on all of it (1 node)
           redraw=False,     # a new random partition each round
           merge="",         # extra split_tools.py merge options; {base} = the checkpoint this round was cut from
           env={},           # extra env of the sub-model runs
           dec_env={},       # extra env of the anneal
           src=None,         # (step dirs, groups.json): merge these instead of training
           keep=False,       # keep the last round's sub-model checkpoints (so that a later `src` experiment can merge them again)
           note="")
ALL = ",".join(map(str, range(1, 16)))
EXPS = [
    dict(tag="m_s2_lr4.5e-4", src=OLD("4.5e-4"), merge="--base {base} --shared-scale 2", note="old 4.5e-4 sub-models; shared weights = base + 2 x mean update"),
    dict(tag="m_s4_lr4.5e-4", src=OLD("4.5e-4"), merge="--base {base} --shared-scale 4", note="same, 4 x (the sum of the four updates)"),
    dict(tag="m_s2_lr2.25e-4", src=OLD("2.25e-4"), merge="--base {base} --shared-scale 2", note="old 2.25e-4 sub-models; 2 x mean update"),
    dict(tag="base", keep=True, note="plain split in this pipeline: should reproduce the LR ablation's 2.3785"),
    dict(tag="soup", whole=ALL, note="nothing cut: 4 full copies on a quarter of the data each, averaged at 20B. What parallel training alone costs"),
    dict(tag="frz_trunk", env={"OLMOE3_LR_MULT": "trunk=0"}, note="sub-models train only their experts and routers; the trunk stays the 10B one (the merge is then exact)"),
    dict(tag="bs16", bs=16, note="sub-models at batch 16: 4x the optimizer steps on the same quarter of the data (as many steps as the joint run), LR 4.5e-4"),
    dict(tag="bs16_lr2.25e-4", bs=16, lr="2.25e-4", note="same, sub-model LR halved"),
    dict(tag="noop", rounds=0, note="control: no 10B-20B phase at all, the 10B joint model annealed directly. What the split phase is worth"),
    dict(tag="joint_bs256_lr9e-4", joint_bs=256, lr="9e-4", note="bound, not a split: one full model at batch 256 (what 4 copies synced every step would be), LR doubled"),
    dict(tag="joint_bs256", joint_bs=256, note="same at LR 4.5e-4"),
    dict(tag="grp256", joint_bs=256, grp=True, note="the split with shared weights synced every step: one model, 4 groups of ranks, each restricted to its 128 experts per layer"),
    dict(tag="grp256_lr9e-4", joint_bs=256, grp=True, lr="9e-4", note="same, LR 9e-4 (the better LR of the batch-256 bound)"),
    dict(tag="soup_bs16", whole=ALL, bs=16, note="soup with batch-16 copies: is the cost of parallel training (0.033) the missing optimizer steps?"),
    dict(tag="frz_experts", env={"OLMOE3_LR_MULT": "experts=0,router=0"}, note="sub-models train only the trunk; experts and routers stay the 10B ones"),
    dict(tag="soup_r4", whole=ALL, rounds=4, note="4 full copies, averaged every 2.5B"),
    dict(tag="r4", rounds=4, note="all layers split, merged every 2.5B, same partition"),
    dict(tag="w2_r4", whole="1,3,5,7,9,11,13,15", rounds=4, note="every other MoE layer whole, merged every 2.5B"),
]
EXPS = [{**DEF, **x} for x in EXPS]; assert len({x["tag"] for x in EXPS}) == len(EXPS)


def steps_for(x):
    tag = x["tag"]; D_, DW = f"paper_ready/disjoint/{tag}", f"{L.W}/disjoint/{tag}"; run = lambda n: f"dj_{tag}_{n}"
    whole = ALL if x["whole"] == "all" else x["whole"]; full = whole == ALL
    e = {"OLMOE3_EMO": 1, "OLMOE3_EMO_RANDOM_FRAC": "0.2", "OLMOE3_WANDB_TAGS": f"disjoint,dj_{tag}", "OLMOE3_SAVE_ROOT": f"{DW}/runs", "_MIN_RUNTIME": "2h"}
    f = 64 // x["bs"]; assert x["bs"] * f == 64 and 4 % f == 0
    if f > 1: e_sub = {"OLMOE3_BATCH_SEQS": x["bs"], "_NODES": 4 // f, "_MIN_RUNTIME": "8h"}
    else: e_sub = {}
    if x["joint_bs"]:
        q = x["joint_bs"] // 64; s0, s1 = B0 // q, round(B1 / q); G = f"{D_}/groups.json"; sub = f"{D_}/runs/{run('r0_sub0')}"
        yield run("cut0"), "tool", f"{TOOLS} partition --k {K} --whole {ALL} --out {G} && {TOOLS} slice --src {JOINT_CKPT} --groups {G} --group 0 --step {s0} --batch-seqs {x['joint_bs']} --out {D_}/start" + (f" && {TOOLS} partition --k {K} --seed 0 --out {D_}/part.json" if x["grp"] else ""), [f"joint:{B0}"]
        yield run("r0_sub0"), "train", {**e, "OLMOE3_LR": x["lr"], "OLMOE3_STEPS": s1, "OLMOE3_LOAD_PATH": f"{DW}/start/step{s0}", "OLMOE3_BATCH_SEQS": x["joint_bs"], "_NODES": 4 * q, **({"OLMOE3_GROUPS": f"{DW}/part.json"} if x["grp"] else {}), **x["env"]}, [run("cut0")]
        yield run(f"merge{B1}"), "tool", f"{TOOLS} slice --src {sub}/step{s1} --groups {G} --group 0 --step {B1} --out {D_}/merged && rm -rf {D_}/start {sub}", [run("r0_sub0")]
    elif x["rounds"] == 0:
        yield run(f"merge{B1}"), "tool", f"{TOOLS} partition --k {K} --whole {ALL} --out {D_}/groups.json && {TOOLS} slice --src {JOINT_CKPT} --groups {D_}/groups.json --group 0 --step {B1} --out {D_}/merged", [f"joint:{B0}"]
    elif x["src"]:
        srcs, groups = x["src"]
        yield run(f"merge{B1}"), "tool", f"{TOOLS} merge {' '.join('--src ' + s for s in srcs)} --groups {groups} --step {B1} --out {D_}/merged {x['merge'].format(base=JOINT_CKPT)}", [f"joint:{B0}"]
    else:
        Bd = [B0 + round(i * (B1 - B0) / x["rounds"]) for i in range(x["rounds"] + 1)]
        for r, (b0, b1) in enumerate(zip(Bd, Bd[1:])):
            n = [-(-(b1 - b0) // K)] * (K - 1); n.append(b1 - b0 - sum(n)); st = [b0 + sum(n[:g]) for g in range(K)]; last = b1 == B1
            src = JOINT_CKPT if r == 0 else f"{D_}/merged/step{b0}"; G = f"{D_}/r{r}/groups.json"
            yield run(f"cut{r}"), "tool", " && ".join([f"{TOOLS} partition --k {K} --seed {r if x['redraw'] else 0}{' --whole ' + whole if whole else ''} --out {G}"] + [
                f"{TOOLS} slice --src {src} --groups {G} --group {g} --step {st[g] * f} --batch-seqs {x['bs']} --out {D_}/r{r}/start/g{g}" for g in range(K)]), [f"joint:{B0}" if r == 0 else run(f"merge{b0}")]
            for g in range(K):
                yield run(f"r{r}_sub{g}"), "train", {**e, "OLMOE3_LR": x["lr"], "OLMOE3_NUM_EXPERTS": 512 if full else 512 // K, **({"OLMOE3_WHOLE_LAYERS": whole} if whole and not full else {}),
                                                     "OLMOE3_STEPS": (st[g] + n[g]) * f, "OLMOE3_LOAD_PATH": f"{DW}/r{r}/start/g{g}/step{st[g] * f}", **e_sub, **x["env"]}, [run(f"cut{r}")]
            subs = [f"{D_}/runs/{run(f'r{r}_sub{g}')}" for g in range(K)]
            rm = f"rm -rf {D_}/r{r}/start" + ("" if last and x["keep"] else " " + " ".join(subs)) + ("" if r == 0 else f" {D_}/merged/step{b0}")
            yield run(f"merge{b1}"), "tool", " && ".join([f"{TOOLS} merge {' '.join(f'--src {subs[g]}/step{(st[g] + n[g]) * f}' for g in range(K))} --groups {G} --step {b1} --out {D_}/merged "
                                                         + x["merge"].format(base=src), rm]), [run(f"r{r}_sub{g}") for g in range(K)]
    yield run("dec"), "train", {**e, "OLMOE3_LR": x["dec_lr"], "OLMOE3_STEPS": END, "OLMOE3_DECAY_STEPS": DEC, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{DW}/merged/step{B1}", **x["dec_env"]}, [run(f"merge{B1}")]
    yield run("clean"), "tool", f"rm -rf {D_}/merged {D_}/runs/{run('dec')}/step*" + ("" if x["keep"] else f" {D_}/runs/dj_{tag}_r*"), [run("dec")]


def state(tag): f = SDIR / f"{tag}.json"; return json.loads(f.read_text()) if f.exists() else {}
def ce(S, name, step): return next(({k: x["ce"][str(step)][k] for k in ("val", "report")} for x in S.get(name, []) if str(step) in x.get("ce", {})), None)
def finished(tag): return any(y.get("ok") for y in state(tag).get(f"dj_{tag}_clean", []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--exp"); ap.add_argument("--submit", action="store_true")
    ap.add_argument("--active", type=int); ap.add_argument("--export", action="store_true"); a = ap.parse_args(); SDIR.mkdir(parents=True, exist_ok=True)
    if a.active is not None: print("\n".join([x["tag"] for x in EXPS if not finished(x["tag"])][:a.active])); return
    if a.export:
        J = json.loads(SP.STATE.read_text()); ref = {"pre": ce(J, TARGET, B1), "end": ce(J, TARGET, END)}; rows = []
        for x in EXPS:
            S = state(x["tag"]); d = f"dj_{x['tag']}_dec"
            rows.append({**{k: v for k, v in x.items() if k != "src"}, "src": bool(x["src"]), "pre": ce(S, d, B1), "end": ce(S, d, END), "jobs": {n: [y["id"] for y in X if "id" in y] for n, X in S.items()}})
        f = Path(__file__).parent / "results/disjoint.json"; f.write_text(json.dumps({"k": K, "split_step": B0, "merge_step": B1, "end": END, "joint": ref, "exps": rows}, indent=1))
        v = lambda d: "" if not d else f"{d['val']:.4f}"; g = lambda d: "" if not d else f"{d['val'] - ref['end']['val']:+.4f}"
        print("| experiment | merged, 20B | annealed, 22.2B | behind joint | what |\n|---|---|---|---|---|"); print(f"| joint EMO mix20 | {v(ref['pre'])} | {v(ref['end'])} | | the target |")
        for r in sorted(rows, key=lambda r: r["end"]["val"] if r["end"] else 9): print(f"| {r['tag']} | {v(r['pre'])} | {v(r['end'])} | {g(r['end'])} | {r['note']} |")
        return
    for x in EXPS:
        if a.exp and x["tag"] != a.exp: continue
        if not a.exp and finished(x["tag"]): continue
        SP.STATE = SDIR / f"{x['tag']}.json"; SP.steps = lambda x=x: steps_for(x); sys.argv = [sys.argv[0]] + (["--submit"] if a.submit and a.exp else []); SP.main()


if __name__ == "__main__":
    main()
