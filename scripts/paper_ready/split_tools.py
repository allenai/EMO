#!/usr/bin/env python3
"""Cut a tiny275m checkpoint into K sub-models and merge sub-models back (the "split training" experiments of scripts/paper_ready/split.py).

A checkpoint (`step<N>/model_and_optim`) holds, per parameter, flat tensors `module.<name>.{main,exp_avg,exp_avg_sq}` and a scalar `.step`. The only
tensors with one row per routed expert are, in every MoE layer, `routed_experts.w_up_gate`, `routed_experts.w_down` and `routed_experts_router.weight`
(expert-major, so expert e is row e of view(E, -1)).

  partition  random groups of experts, drawn independently per layer (every MoE layer is split; layer 0 is dense and has no routed experts)
  slice      one group's sub-model: the three expert tensors (weights and Adam state alike) cut to the group's experts, everything else copied
  merge      experts go back to their own rows (each expert has one owner, so it is an exact copy); every other tensor is the equal-weight mean
             of the sub-models, Adam moments included; the per-tensor step counters take the largest
  pin        the same model, with the trainer state moved to another stream position
Every output is a resumable step dir `<out>/step<S>`: its trainer state is the source's with step counter and data position set to S, so the run
that loads it reads the training stream from batch S on (callback state is dropped). Needs torch and olmo_core (external/OLMo-core-v3).

  python split_tools.py partition --k 4 --seed 0 --out groups.json
  python split_tools.py slice --src <step dir> --groups groups.json --group 0 --step 19073 --out <dir>
  python split_tools.py merge --src <step dir> x K (group order) --groups groups.json --step 223160 --out <dir> [--same-as <step dir>]
         [--base <step dir> --shared-scale 2]
  python split_tools.py pin --src <step dir> --step 223160 --out <dir>
"""
import argparse, json, os, re, shutil
from pathlib import Path

import numpy as np
import torch

BATCH_TOKENS = 64 * 8192
E, MOE_LAYERS = 512, range(1, 16)
EXPERT = ("routed_experts.w_up_gate", "routed_experts.w_down", "routed_experts_router.weight")
KEY = re.compile(r"module\.blocks\.(\d+)\.(.+)\.(main|exp_avg|exp_avg_sq|step)$")


def expert_layer(key):
    """The layer of a per-expert tensor (not its .step counter), else None."""
    m = KEY.match(key)
    return int(m.group(1)) if m and m.group(2) in EXPERT and m.group(3) != "step" else None


def load(step_dir, main_only=False):
    """Every tensor of the checkpoint. The optimizer's two rolling windows (recent losses and gradient norms, used to skip outlier steps) are not
    tensors and are left out, as in the earlier experiments: the run that loads the result starts them empty."""
    from olmo_core.distributed.checkpoint import get_checkpoint_metadata, load_keys
    d = str(Path(step_dir) / "model_and_optim"); meta = get_checkpoint_metadata(d).state_dict_metadata
    keys = [k for k in meta if k.startswith("module.") and (not main_only or k.endswith(".main"))]; other = [k for k in meta if not k.startswith("module.")]
    assert keys and all(k.startswith("__moe_skip_step") for k in other), other
    return dict(zip(keys, (t.clone() for t in load_keys(d, keys))))


def reset_optim(sd):
    n = 0
    for k in sd:
        if k.endswith((".exp_avg", ".exp_avg_sq", ".step")): sd[k] = torch.zeros_like(sd[k]); n += 1
    assert n and n % 3 == 0, n
    return n


def write(sd, src, out, step, ranks=64, batch_tokens=BATCH_TOKENS):
    """<out>/step<step>: model_and_optim from sd (or a symlink to src's when sd is None) + src's trainer state pinned to `step`."""
    import torch.distributed.checkpoint as dcp
    src, d = Path(src), Path(out) / f"step{step}"
    if d.exists(): shutil.rmtree(d)
    (d / "train").mkdir(parents=True)
    if sd is None: os.symlink(os.path.relpath((src / "model_and_optim").resolve(), d), d / "model_and_optim")   # relative: the tree is mounted elsewhere on the workers
    else: dcp.save(sd, checkpoint_id=str(d / "model_and_optim"))
    st = torch.load(src / "train/rank0.pt", map_location="cpu", weights_only=False)
    st["global_step"] = step; st["global_train_tokens_seen"] = step * batch_tokens; st["callbacks"] = {}
    st["data_loader"]["batches_processed"] = step; st["data_loader"]["tokens_processed"] = step * batch_tokens
    for r in range(ranks): torch.save(st, d / f"train/rank{r}.pt")
    for f in (".metadata.json", "config.json", "data_paths.txt"):
        if (src / f).exists(): shutil.copy(src / f, d / f)
    return d


def capped(score, weight, cap):
    """Give every row to its best column that still has room (rows with the clearest preference choose first). score (n, k), weight (n,), cap (k,)."""
    top2 = score.topk(2, dim=1).values; order = (top2[:, 0] - top2[:, 1]).argsort(descending=True); out = torch.full((len(score),), -1, dtype=torch.long); used = torch.zeros(score.shape[1])
    for i in order.tolist():
        for g in score[i].argsort(descending=True).tolist():
            if used[g] + weight[i] <= cap[g] + 1e-9: out[i] = g; used[g] += weight[i]; break
        if out[i] < 0: g = int((cap - used).argmax()); out[i] = g; used[g] += weight[i]
    return out


def usage_partition(folder, k, seed, iters=12, min_len=64, max_docs=20000):
    """Co-cluster documents and experts from the per-document router usage written by tiny275m.py OLMOE3_DUMP_USAGE: k document groups of about equal
    token count, and in every MoE layer k expert groups of equal size, group g of every layer being the experts that the documents of group g use most.
    Alternates the two assignments. Prints how much of a document's router probability lies inside its group (a random cut gives 1/k)."""
    files = sorted(Path(folder).glob("rank*.pt")); assert files, f"no rank*.pt in {folder}"; D = [torch.load(f, weights_only=True) for f in files]
    n = torch.cat([d["len"] for d in D]).float(); keep = n >= min_len; layers = sorted(D[0]["usage"]); assert layers == list(MOE_LAYERS), layers
    if int(keep.sum()) > max_docs: keep &= torch.rand(len(keep), generator=torch.Generator().manual_seed(seed)) < max_docs / int(keep.sum())
    n = n[keep]
    P = torch.stack([torch.cat([d["usage"][l] for d in D]).float()[keep] for l in layers]); P = P / P.sum(-1, keepdim=True).clamp(min=1e-9)   # (layers, docs, experts)
    nd = P.shape[1]; print(f"{len(files)} files, {int(keep.numel())} documents, {nd} of at least {min_len} tokens ({int(n.sum())} tokens, median {n.median().item():.0f})")
    gen = torch.Generator().manual_seed(seed); w = n / n.sum(); capd = torch.full((k,), 1.0 / k + 0.01); cape = torch.full((k,), float(E // k)); one = torch.ones(E)
    best = None
    for start in range(4):   # a few random starts; keep the one with the most usage inside the groups
        z = torch.randint(k, (nd,), generator=gen)
        for it in range(iters):
            A = torch.stack([(P * (w * (z == g))[None, :, None]).sum(1) for g in range(k)], 1)                 # (layers, k, experts): usage of each expert by each document group
            own = torch.stack([capped((A[i] / A[i].sum(0, keepdim=True).clamp(min=1e-12)).t(), one, cape) for i in range(len(layers))])   # (layers, experts) -> group
            M = torch.stack([(own == g).float() for g in range(k)], -1)                                         # (layers, experts, k)
            S = torch.einsum("lde,leg->dg", P, M) / len(layers)                                                 # (docs, k): share of the document's usage inside each group
            z = capped(S, w, capd); inside = float((S[torch.arange(nd), z] * w).sum())
        print(f"start {start}: usage inside the document's group {inside:.4f} (random cut: {1 / k:.4f})")
        if best is None or inside > best[0]: best = (inside, z.clone(), own.clone(), M.clone(), S.clone())
    inside, z, own, M, S = best; per_layer = torch.einsum("lde,leg->ldg", P, M)                                 # (layers, docs, k)
    lead = per_layer[0].argmax(-1); free = S.argmax(-1); sh = lambda a: [round(float(w[a == g].sum()), 3) for g in range(k)]
    stats = {"docs": nd, "inside": round(inside, 4), "inside_per_layer": [round(float((per_layer[i][torch.arange(nd), z] * w).sum()), 4) for i in range(len(layers))],
             "inside_if_group_chosen_in_first_layer": round(float((S[torch.arange(nd), lead] * w).sum()), 4), "first_layer_agrees": round(float(((lead == z).float() * w).sum()), 4),
             "token_share_balanced": sh(z), "token_share_free_choice": sh(free), "token_share_first_layer_choice": sh(lead),
             "inside_long_docs": round(float((S[torch.arange(nd), z] * w)[n >= 1024].sum() / w[n >= 1024].sum().clamp(min=1e-9)), 4)}
    print(json.dumps(stats, indent=1))
    return {str(l): [sorted((own[i] == g).nonzero().flatten().tolist()) for g in range(k)] for i, l in enumerate(layers)}, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cmd", choices=["partition", "slice", "merge", "pin"])
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--usage", type=Path, help="partition: folder written by tiny275m.py OLMOE3_DUMP_USAGE; the experts are cut into groups used by the same documents instead of at random")
    ap.add_argument("--shared", type=int, default=0, help="partition: in every cut layer this many experts are held by all groups (trained by all, averaged); only the others are dealt out")
    ap.add_argument("--whole", default="", help="partition: comma list of MoE layers kept whole (every group holds all their experts; merge averages them like any shared tensor)")
    ap.add_argument("--src", type=Path, action="append"); ap.add_argument("--groups", type=Path); ap.add_argument("--group", type=int); ap.add_argument("--step", type=int)
    ap.add_argument("--batch-seqs", type=int, default=64, help="slice: the batch (sequences) of the run that will load this slice; --step counts batches of that size")
    ap.add_argument("--reset-optim", action="store_true", help="slice, merge: write a fresh optimizer (Adam moments and step counters zero)")
    ap.add_argument("--base", type=Path, help="merge: the checkpoint the sub-models were cut from (needed by --shared-scale)")
    ap.add_argument("--shared-scale", type=float, default=1.0, help="merge: every averaged weight becomes base + s * (mean - base); 1 is the plain mean, K the sum of the sub-models' updates. Adam state is the mean")
    ap.add_argument("--own", type=Path, help="merge of full-size sub-models trained with OLMOE3_OWN: a partition file; every expert row (weights and Adam state) is taken from the sub-model that owns it instead of averaged")
    ap.add_argument("--own-scale", type=float, default=1.0, help="merge --own: every owned expert row becomes base + s * (owner - base) (needs --base); 1 is the owner's row. Adam state is the owner's")
    ap.add_argument("--same-as", type=Path, help="merge: fail unless every model tensor equals this checkpoint's (merging untouched slices must give back the model)")
    a = ap.parse_args(); torch.set_num_threads(8)
    if a.cmd == "partition" and a.usage:
        G, stats = usage_partition(a.usage, a.k, a.seed)
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps({"k": a.k, "seed": a.seed, "num_experts": E, "whole": [], "usage": str(a.usage), "stats": stats, "groups": G}))
        print(f"wrote {a.out}: {a.k} groups of {E // a.k} experts per layer, cut by document usage"); return
    if a.cmd == "partition":
        rng = np.random.default_rng(a.seed); assert E % a.k == 0
        whole = sorted(int(x) for x in a.whole.split(",") if x); assert set(whole) <= set(MOE_LAYERS), whole
        G = {"k": a.k, "seed": a.seed, "num_experts": E, "whole": whole,   # a permutation is drawn for whole layers too, so the other layers' groups do not depend on --whole
             "groups": {str(l): [list(range(E))] * a.k if l in whole else g for l in MOE_LAYERS for g in [[sorted(map(int, g)) for g in np.array_split(rng.permutation(E), a.k)]]}}
        if a.shared:   # in every layer that is not whole, the first --shared experts of a second permutation are held by all groups; the rest are dealt to the groups
            assert 0 < a.shared < E and (E - a.shared) % a.k == 0, a.shared; rng2 = np.random.default_rng(a.seed + 1); G["shared"] = a.shared
            for l in MOE_LAYERS:
                perm = rng2.permutation(E)
                if l not in whole: G["groups"][str(l)] = [sorted(map(int, [*perm[:a.shared], *g])) for g in np.array_split(perm[a.shared:], a.k)]
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(G)); print(f"wrote {a.out}: {a.k} groups of {E // a.k} experts in layers {MOE_LAYERS[0]}..{MOE_LAYERS[-1]}, whole: {whole}"); return
    if a.cmd == "pin":
        print("wrote", write(None, a.src[0], a.out, a.step)); return
    G = json.loads(a.groups.read_text()); groups = G["groups"]; n = 0; cut = [l for l in groups if len(groups[l][0]) < E]   # layers whose experts are partitioned
    if a.cmd == "slice":
        sd = load(a.src[0])
        for key in list(sd):
            l = expert_layer(key)
            if l is not None:
                assert str(l) in groups and sd[key].numel() % E == 0, key
                sd[key] = sd[key].view(E, -1)[torch.tensor(groups[str(l)][a.group])].reshape(-1).contiguous(); n += 1
        assert n == 9 * len(groups), n
        if a.reset_optim: print("fresh optimizer:", reset_optim(sd), "tensors zeroed")
        print(f"group {a.group}: cut {n} tensors; wrote", write(sd, a.src[0], a.out, a.step, ranks=max(64, a.batch_seqs // 2), batch_tokens=a.batch_seqs * 8192)); return
    assert len(a.src) == G["k"], "one --src per group, in group order"
    subs = [load(s) for s in a.src]; out = {}; assert all(set(s) == set(subs[0]) for s in subs)
    base = load(a.base, main_only=True) if a.shared_scale != 1.0 or a.own_scale != 1.0 else None; scaled = same = owned = oscaled = 0; own = json.loads(a.own.read_text())["groups"] if a.own else {}
    for key, v0 in subs[0].items():
        vs = [s[key] for s in subs]; l = expert_layer(key)
        if l is not None and str(l) in cut:
            per = v0.numel() // len(groups[str(l)][0]); full = torch.empty(E, per, dtype=v0.dtype); seen = torch.zeros(E, dtype=torch.bool)
            for g, v in enumerate(vs): ids = torch.tensor(groups[str(l)][g]); full[ids] = v.view(len(ids), per); seen[ids] = True
            assert bool(seen.all()), key
            out[key] = full.reshape(-1); n += 1
        elif l is not None and str(l) in own:
            full = torch.empty(E, v0.numel() // E, dtype=v0.dtype); seen = torch.zeros(E, dtype=torch.bool)
            for g, v in enumerate(vs): ids = torch.tensor(own[str(l)][g]); full[ids] = v.view(E, -1)[ids]; seen[ids] = True
            assert bool(seen.all()) and v0.numel() % E == 0, key
            if a.own_scale != 1.0 and key.endswith(".main"): b = base[key].float().view(E, -1); assert b.shape == full.shape, key; full = (b + a.own_scale * (full.float() - b)).to(v0.dtype); oscaled += 1
            out[key] = full.reshape(-1); owned += 1
        elif KEY.match(key) and key.endswith(".step") or v0.dim() == 0: out[key] = torch.stack(vs).max()
        elif all(torch.equal(v0, v) for v in vs[1:]): out[key] = v0; same += key.endswith(".main")
        else:
            mean = torch.stack([v.float() for v in vs]).mean(0)
            if a.shared_scale != 1.0 and key.endswith(".main"): b = base[key].float(); assert b.shape == mean.shape, key; mean = b + a.shared_scale * (mean - b); scaled += 1
            out[key] = mean.to(v0.dtype)
    assert n == 9 * len(cut), n
    if a.same_as:
        ref = load(a.same_as); bad = [k for k in ref if k.startswith("module.") and not torch.equal(ref[k], out[k])]
        assert not bad and set(ref) == set(out), f"{len(bad)} tensors differ from {a.same_as}: {bad[:5]}"; print(f"identical to {a.same_as} in all {sum(k.startswith('module.') for k in ref)} tensors")
    if a.reset_optim: print("fresh optimizer:", reset_optim(out), "tensors zeroed")
    if own: assert owned == 9 * len(own), owned; print(f"own: {owned} expert tensors taken row by row from their owners")
    if a.own_scale != 1.0: assert oscaled == 3 * len(own), oscaled; print(f"own scale {a.own_scale}: {oscaled} owned weight tensors moved to base + s * (owner - base)")
    if a.shared_scale != 1.0: print(f"shared scale {a.shared_scale}: {scaled} averaged weight tensors moved to base + s * (mean - base)")
    print(f"merged {len(subs)} sub-models ({n} expert tensors rebuilt; {same} weight tensors identical in all sub-models); wrote", write(out, a.src[0], a.out, a.step))


if __name__ == "__main__":
    main()
