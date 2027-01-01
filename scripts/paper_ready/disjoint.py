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
           lsgd=0,           # with joint_bs and grp: H > 0 = local SGD (tiny275m.py OLMOE3_LOCAL_SGD): the K rank groups are K independent batch-64 models inside the one job, weights and Adam moments averaged (owned experts copied) every H steps
           shared=0,         # with grp: in every cut layer this many experts are held (trained, averaged) by all groups; only the rest are dealt out
           docgrp=False,     # with joint_bs: the group is chosen per document (tiny275m.py OLMOE3_DOCGROUPS) instead of per rank: per-step-synced sub-models whose data is partitioned by content
           scratch=False,    # with joint_bs=64: the one model trains from step 0 to 20B (changes the first 10B too); its 10B and 20B checkpoints are kept with keep=True
           own=False,        # with whole=ALL: every sub-model is the full model but trains only its own group's experts (OLMOE3_OWN); the merge takes each expert from its owner
           cut_opts="",      # extra split_tools.py slice options at the cut (--reset-optim: sub-models start with a fresh optimizer)
           start=None,       # with rounds=0: the checkpoint that goes to the anneal instead of the 10B model
           more=1,           # each sub-model trains this many times its share of steps, on its own stretch of the stream (more > 1 reads past 20B: more data than joint)
           bs=64,            # sub-model batch in sequences: 16 = each sub-model takes as many optimizer steps on its quarter as the joint run takes on all of it (1 node)
           nodes=0,          # 1 or 2: every job of the experiment (batch 64) runs on this many nodes with gradient accumulation (OLMOE3_ACCUM) instead of 4; schedules sooner, ~4/nodes times slower, load-balancing window nodes x 16 sequences
           sub_nodes=0,      # 1 or 2: the sub-model jobs (batch 64, cut models: a quarter of the experts = far less weight/gradient/Adam memory) run on this many nodes with 64 / (8 x nodes) sequences per GPU, no accumulation: the same computation on fewer GPUs
           redraw=False,     # a new random partition each round
           merge="",         # extra split_tools.py merge options; {base} = the checkpoint this round was cut from
           env={},           # extra env of the sub-model runs
           dec_env={},       # extra env of the anneal
           src=None,         # (step dirs, groups.json): merge these instead of training
           b1=0,             # with joint_bs: the batch-64 step of the merge instead of 20B (223,160 = 117B: the anneal then ends at 130B, like the runs of split.py)
           mids=(),          # with joint_bs: earlier batch-64 steps at which the same run is also merged and annealed (to step / 0.9), like the token budgets of lr_sweep.py: one run, several budgets
           keepall=False,    # nothing is deleted at the end (the merged model before the anneal and the sub-model run stay; pair with dec_env OLMOE3_KEEP_FINAL=1)
           keep=False,       # keep the last round's sub-model checkpoints (so that a later `src` experiment can merge them again)
           note="")
ALL = ",".join(map(str, range(1, 16)))
PROBE = ",".join(str(B1 + d) for d in (10, 30, 100, 300, 1000))
HIER = {"OLMOE3_DOCGROUPS_EVAL": 1}
BASE = ([f"paper_ready/disjoint/base/runs/dj_base_r0_sub{g}/step{[23842, 28611, 33380, 38147][g]}" for g in range(K)], "paper_ready/disjoint/base/r0/groups.json")   # `base` kept its sub-models
SW = dict(joint_bs=256, grp=True, lsgd=477, whole="1,3,5,7,9,11,13,15", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0", "OLMOE3_EPHEMERAL": 954, "_MIN_RUNTIME": "8h"})
EXPS = [
    # --- 2026-12-31: group-LR sweep for the 130B run, built like lr_sweep.py. Fixed recipe: 7 of 15 MoE layers cut (47% of experts private), 4 groups synced every 477 steps (1B tokens), standard routing,
    # slow momentum 0.5 on shared weights only. One run per LR from the 10B model to 50B; merged at 20B / 30B / 50B (steps on sync boundaries) and each merge annealed from 4.5e-4 over the last 10% (to 22.2B / 33.3B / 55.6B).
    dict(tag="sw477_w2_lr1.7e-3_130b", lr="1.7e-3", b1=223160, keepall=True, **{**SW, "env": {**SW["env"], "OLMOE3_EVAL_STEPS": "9540,14310,23850,33390,47700"}}, dec_env={"OLMOE3_KEEP_FINAL": 1},
         note="the 130B run of the sweep recipe (47% private, sync every 1B tokens) at the group LR the sweep extrapolates to: best LR 6.7e-4 / 9.1e-4 / 1.08e-3 at 22B / 33B / 56B, a line in log-log gives 1.7e-3 at 130B"),
    *[dict(tag=f"sw477_w2_lr{lr}", lr=lr, b1=95400, mids=(38160, 57240), **SW, note=f"group-LR sweep: 47% private, sync every 1B tokens, group LR {lr}; budgets 22.2B / 33.3B / 55.6B") for lr in ("3.2e-4", "4.5e-4", "6.4e-4", "9e-4", "1.3e-3")],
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
    # --- 2026-12-22: grp256 annealed says the cut costs 0.047 even with per-step sync. Let each DOCUMENT choose its group (data partitioned by content, not at random)
    dict(tag="docgrp", joint_bs=64, docgrp=True, note="per-step-synced split where each document picks its group of 128 experts (most router mass in the first MoE layer; 20% random); random expert partition of the joint 10B model; anneal and scoring unrestricted"),
    dict(tag="docgrp_h", joint_bs=64, docgrp=True, env=HIER, dec_env={**HIER, "OLMOE3_DOCGROUPS": "{dw}/part.json"}, note="same, and the model stays that way: anneal and scoring also route each document inside its group"),
    dict(tag="scratch_docgrp", joint_bs=64, docgrp=True, scratch=True, keep=True, env=HIER, dec_env={**HIER, "OLMOE3_DOCGROUPS": "{dw}/part.json"}, note="the first 10B changed: document-chosen groups from step 0 to 20B (one model = per-step sync), anneal and scoring the same way. Is a model built as 4 document-level sub-models as good as joint EMO?"),
    # --- 2026-12-22: joint_frz_trunk reaches 2.4123 at 20B (joint with everything trained: 2.4321), so training experts alone carries the phase. Train disjoint experts INSIDE the full model
    dict(tag="own_frz_trunk", whole=ALL, own=True, env={"OLMOE3_LR_MULT": "trunk=0"}, note="4 full-size models, each on its quarter of the data, each training only its own 128 experts per layer (+ their router rows); everything else frozen, so the merge is exact and nothing is ever synced"),
    dict(tag="own", whole=ALL, own=True, note="same with the trunk trained in every sub-model and averaged at the merge"),
    # --- 2026-12-22: own 2.3711, own_frz_trunk 2.3796 (merged at 20B: 2.5639 and 2.9787, each sub-model alone 2.474 / 2.446). Four blocks of experts each fitted against the other three stale ones: the sum of the four updates overshoots
    # --- 2026-12-23: jupiter full, 4-node jobs queued 7 h. 1 and 2 nodes run out of memory at batch 64 (activations, not parameters), so fewer nodes means gradient accumulation and a smaller load-balancing window. Check that it reproduces base (2.3785, merged 2.4885)
    # the full model is 3.58B parameters (weights + gradients + Adam = most of an H100); a sub-model with a quarter of the experts is ~1.1B, so it may fit 4 or 8 sequences per GPU with no accumulation at all
    dict(tag="base_s2", sub_nodes=2, note="base again, sub-models on 2 nodes at 4 sequences per GPU (no accumulation; the anneal of the full model stays on 4 nodes). Memory test + reproduction of base"),
    # ran out of memory (76 GB allocated on an 80 GB H100) 2026-12-23:
    # dict(tag="base_s1", sub_nodes=1, note="same on 1 node at 8 sequences per GPU"),
    dict(tag="base_n1", nodes=1, note="base again, every job on ONE node with 4 accumulated micro-batches of 16 sequences: does it reproduce base? If yes, the loop can run on single nodes"),
    dict(tag="own_frz_trunk_s0.5", whole=ALL, own=True, keep=True, env={"OLMOE3_LR_MULT": "trunk=0"}, merge="--base {base} --own-scale 0.5", note="own_frz_trunk, every expert moved only half-way from the 10B model to its owner's copy at the merge (damped sum of the four updates)"),
    dict(tag="own_r4", whole=ALL, own=True, rounds=4, note="own, merged every 2.5B (each expert's stale neighbours are refreshed 3 times)"),
    dict(tag="own_frz_trunk_r4", whole=ALL, own=True, rounds=4, env={"OLMOE3_LR_MULT": "trunk=0"}, note="own_frz_trunk, merged every 2.5B"),
    dict(tag="w2_r4_no_emo", whole="1,3,5,7,9,11,13,15", rounds=4, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the two best splits together: every other MoE layer whole, merged every 2.5B (2.3624), sub-models with standard routing (2.3675)"),
    # --- 2026-12-23: every data-partitioned split lands at 2.362-2.379 whatever the merge looks like before the anneal. Existence test with the data constraint lifted (the user allows it): sub-models on 2 nodes
    dict(tag="x4", more=4, sub_nodes=2, note="plain split, each sub-model trains 19,072 steps on its own stretch of the stream (10B tokens each, 4x the joint run's data in aggregate, as many optimizer steps as the joint run)"),
    dict(tag="x2", more=2, sub_nodes=2, note="same with 2x (5B tokens per sub-model)"),
    # --- 2026-12-23: w2_r4_no_emo 2.3508 (merged 2.3787): the two gains add up. Push each knob
    dict(tag="w2_r8_no_emo", whole="1,3,5,7,9,11,13,15", rounds=8, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="w2_r4_no_emo merged twice as often (every 1.25B)"),
    dict(tag="w3_r4_no_emo", whole="1,2,4,5,7,8,10,11,13,14", rounds=4, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="two of every three MoE layers whole (only layers 3,6,9,12,15 cut), merged every 2.5B, standard routing in sub-models"),
    dict(tag="r4_no_emo", rounds=4, sub_nodes=2, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all layers cut, merged every 2.5B, standard routing in sub-models: what the whole layers are worth in w2_r4_no_emo (r4 with EMO: 2.3780)"),
    # --- 2026-12-23: x4 2.3400, x2 2.3642 (plain 2.3785): 4x the data still leaves the plain split 0.017 short. Add the best data-neutral change
    dict(tag="no_emo_x4", more=4, sub_nodes=2, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="x4 with standard routing in the sub-models (no_emo gained 0.011 at 1x)"),
    # --- 2026-12-23: no_emo_x4 2.3217 beats the joint target (2.3234) with 4x the data. How little extra data is enough?
    dict(tag="no_emo_x2", more=2, sub_nodes=2, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="no_emo_x4 with 2x the data (5B tokens per sub-model)"),
    dict(tag="no_emo_x3", more=3, sub_nodes=2, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="same with 3x (7.5B tokens per sub-model)"),
    # --- 2026-12-24: whole layers at 4 syncs, standard routing: 0 of 15 -> 2.3671, 8 -> 2.3508, 10 -> 2.3479. The end of that line:
    dict(tag="soup_r4_no_emo", whole=ALL, rounds=4, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="nothing cut: 4 full copies with standard routing, averaged every 2.5B (soup_r4 with EMO: 2.3517). The bound for whole-layer splits at 4 syncs"),
    # --- 2026-12-24: standard-routing split, never synced, by data per sub-model: 1x 2.3675, 2x 2.3493, 3x 2.3343, 4x 2.3217 (target 2.3234). w3_r4_no_emo at 1x (2.3479) already equals 2x of that. Stack them
    dict(tag="w3_r4_no_emo_x2", whole="1,2,4,5,7,8,10,11,13,14", rounds=4, more=2, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="w3_r4_no_emo with 2x the data per sub-model (5B tokens each, 2x the joint run's data in aggregate)"),
    # --- 2026-12-24: w2_r8_no_emo 2.3499 = w2_r4_no_emo (2.3508): sync frequency saturated too. The merged models are far better than joint before the anneal (2.37 vs 2.43: averaging already removes noise) and gain less from it. Sub-model LR with whole layers + syncs:
    dict(tag="w3_r4_no_emo_lr9e-4", whole="1,2,4,5,7,8,10,11,13,14", rounds=4, lr="9e-4", env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="w3_r4_no_emo with sub-model LR doubled (the batch-256 joint bound was better at 9e-4: averaged copies behave like a bigger batch); anneal from 4.5e-4"),
    dict(tag="w3_r4_no_emo_lr2.25e-4", whole="1,2,4,5,7,8,10,11,13,14", rounds=4, lr="2.25e-4", env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="same with sub-model LR halved (best LR of the plain split); anneal from 4.5e-4"),
    # --- 2026-12-24: soup_r4_no_emo 2.3399: with NOTHING cut, 4 copies on partitioned data synced 4 times are still 0.0165 short; synced every step they are the batch-256 joint run (2.3222). Is the w3 recipe's per-step limit at the target too?
    dict(tag="grp256_w3_no_emo", joint_bs=256, grp=True, whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="w3_r4_no_emo's limit of syncing every step: one batch-256 model, 4 rank groups each restricted to its 128 experts in layers 3,6,9,12,15 only, standard routing (full pools) in training"),
    # --- 2026-12-24: w3_r4_no_emo_x2 2.3255, 0.002 from the target with 2x the data
    dict(tag="w3_r4_no_emo_x3", whole="1,2,4,5,7,8,10,11,13,14", rounds=4, more=3, env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="w3_r4_no_emo with 3x the data per sub-model (7.5B tokens each)"),
    # --- 2026-12-24: grp256_w3_no_emo 2.3209 beats the target on partitioned data. Does the per-step limit even need whole layers?
    dict(tag="grp256_no_emo", joint_bs=256, grp=True, env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all 15 MoE layers cut, synced every step, standard routing inside each group (grp256 with EMO pools: 2.3689)"),
    # --- 2026-12-24: sync interval between 1 step (2.3209) and 596 steps (2.3499). Local SGD inside one job: 4 groups of 32 ranks, each a batch-64 model on its quarter of every batch
    dict(tag="lsgd16_w3_no_emo", joint_bs=256, grp=True, lsgd=16, whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128_w3_no_emo", joint_bs=256, grp=True, lsgd=128, whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd1024_w3_no_emo", joint_bs=256, grp=True, lsgd=1024, whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 1024 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=128, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16_w3_no_emo_lr1.8e-3", joint_bs=256, grp=True, lsgd=16, lr="1.8e-3", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="LR 1.8e-3 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16_w3_no_emo_lr3.6e-3", joint_bs=256, grp=True, lsgd=16, lr="3.6e-3", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="LR 3.6e-3 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128_w3_no_emo_lr1.8e-3", joint_bs=256, grp=True, lsgd=128, lr="1.8e-3", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="LR 1.8e-3 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16m0.5_w3_no_emo_lr1.8e-3", joint_bs=256, grp=True, lsgd=16, lr="1.8e-3", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.5 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 1.8e-3 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16m0.5_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.5 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128m0.5_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=128, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.5 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16m0.5_w3_no_emo_lr4.5e-4", joint_bs=256, grp=True, lsgd=16, lr="4.5e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.5 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 4.5e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128m0.5_w3_no_emo_lr4.5e-4", joint_bs=256, grp=True, lsgd=128, lr="4.5e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.5 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 4.5e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128m0.75_w3_no_emo_lr4.5e-4", joint_bs=256, grp=True, lsgd=128, lr="4.5e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.75 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 4.5e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd128m0.75_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=128, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.75 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 128 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16m0.75_w3_no_emo_lr4.5e-4", joint_bs=256, grp=True, lsgd=16, lr="4.5e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.75 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 4.5e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16m0.75_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.75 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 16 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd1024m0.75_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=1024, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.75 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 1024 steps; partitioned data, 4,769 steps each"),
    dict(tag="lsgd16m0.5_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the best local-SGD setting (sync every 16 steps, slow momentum 0.5, LR 9e-4) with all 15 MoE layers cut, standard routing in each group"),
    dict(tag="lsgd16m0.5_w3_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_LSGD_MOM": "0.5,1"}, note="the best local-SGD setting with EMO routing kept in the groups (document pools inside the group's experts, 20% random pools) instead of standard routing"),
    dict(tag="grp256_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="grp256_w3_no_emo (synced every step) at LR 9e-4: the ceiling for the local-SGD runs at a tuned LR"),
    dict(tag="grp256_no_emo_lr9e-4", joint_bs=256, grp=True, lr="9e-4", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all 15 MoE layers cut, synced every step, LR 9e-4: the ceiling for all-layers-cut local SGD (is the 2.358 gap from the sync interval or from each expert seeing a quarter of the data?)"),
    dict(tag="lsgd1024m0.75_w3_no_emo_lr4.5e-4", joint_bs=256, grp=True, lsgd=1024, lr="4.5e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="sync every 1,024 steps, slow momentum 0.75, LR 4.5e-4 (the best combination at interval 128)"),
    dict(tag="lsgd16m0.5o1_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 1 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.5_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.5_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all 15 layers cut; owned experts without slow momentum, moving by half their owner's change at each sync"),
    dict(tag="lsgd128m0.5o0.5_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=128, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="sync every 128 steps; best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd128m0.5o0.5_w2_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=128, lr="9e-4", whole="1,3,5,7,9,11,13,15", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="every other MoE layer cut (w2) instead of every third; sync every 128 steps; best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.5_w2_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,3,5,7,9,11,13,15", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="every other MoE layer cut (w2) instead of every third; sync every 16 steps; best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.5_w3inv_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="3,6,9,12,15", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="10 of 15 MoE layers cut (only 3,6,9,12,15 whole), sync every 16 steps, best local-SGD setting: fills the curve between 7 cut (2.3223) and 15 cut (2.3581)"),
    dict(tag="lsgd16m0.5o0.5_sh256_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", shared=256, env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the cut spread over ALL 15 layers instead of whole layers: in every layer 256 experts are shared by the 4 groups and each group owns 64 (50% of experts owned; 7 of 15 layers cut = 47% of experts owned: 2.3223). A token then always has 320 of 512 experts to choose from"),
    dict(tag="lsgd16m0.5o0.5_sh128_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", shared=128, env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="the cut spread over ALL 15 layers instead of whole layers: in every layer 128 experts are shared by the 4 groups and each group owns 96 (75% of experts owned; 10 of 15 layers cut = 67%: 2.3336; all cut: 2.3581). A token then always has 224 of 512 experts to choose from"),
    dict(tag="lsgd16m0.5o0.5r1_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_LSGD_REPART": "1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all 15 layers cut, sync every 16 steps, and the experts of every cut layer dealt anew at random to the 4 groups every 16 steps (fixed deal: 2.3581)"),
    # finished (scoring only; its merge step cannot run): dict(tag="usage10b", joint_bs=64, env={"OLMOE3_STEPS": B0, "_NODES": 1, "OLMOE3_ACCUM": 1, "OLMOE3_RANK_MB": 2, "OLMOE3_DUMP_USAGE": f"{L.W}/disjoint/usage10b/usage"}, note="not a training run: scores the joint 10B model and writes each tuning-set document's router usage per expert (tiny275m.py OLMOE3_DUMP_USAGE), for split_tools.py partition --usage. Retire after r0_sub0."),
    dict(tag="lsgd16m0.5o0.5r64_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_LSGD_REPART": "64", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all 15 layers cut, sync every 16 steps, and the experts of every cut layer dealt anew at random to the 4 groups every 1,024 steps (fixed deal: 2.3581)"),
    dict(tag="lsgd128m0.75o0.5_w3_no_emo_lr4.5e-4", joint_bs=256, grp=True, lsgd=128, lr="4.5e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.75,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="momentum 0.75 at LR 4.5e-4; sync every 128 steps; best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.5_w3_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5"}, note="EMO routing kept in the groups (20% random pools); best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd1024m0.5o0.5_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=1024, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.5", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="sync every 1,024 steps; best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.5 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.25_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.25", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="best local-SGD setting, but the experts of the cut layers (trained by one group, so not averaged) get no slow momentum and move by 0.25 of their owner's change at each sync"),
    dict(tag="lsgd16m0.5o0.25_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=16, lr="9e-4", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_LSGD_OWNED": "0.25", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="all 15 layers cut; owned experts without slow momentum, moving by a quarter of their owner's change at each sync"),
    dict(tag="lsgd1024m0.5_w3_no_emo_lr9e-4", joint_bs=256, grp=True, lsgd=1024, lr="9e-4", whole="1,2,4,5,7,8,10,11,13,14", env={"OLMOE3_GROUPS_FULLPOOL": 1, "OLMOE3_LSGD_MOM": "0.5,1", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="slow momentum 0.5 over the syncs (SlowMo: the synced weights move along a running sum of the last sync-to-sync changes); LR 9e-4 (four averaged batch-64 Adam steps are a batch-256 step of about half the size, so the 4.5e-4 run under-trains; anneal from 4.5e-4): the w3 no_emo recipe as 4 independent batch-64 models (own gradients, clipping, Adam, load balancing) synced every 1024 steps; partitioned data, 4,769 steps each"),
    # --- 2026-12-22: the user's list. Cheap ones first (the *_m / probe_* / dec_* ones re-merge base's kept sub-models: one merge + one anneal each)
    dict(tag="probe_joint", rounds=0, start=f"paper_ready/baseline/{SP.JOINT}/step{B1}", dec_env={"OLMOE3_EVAL_STEPS": PROBE}, note="the joint anneal again, scored 10/30/100/300/1000 steps in: the reference for the next row"),
    dict(tag="probe_base", src=BASE, dec_env={"OLMOE3_EVAL_STEPS": PROBE}, note="plain split's anneal scored 10/30/100/300/1000 steps after the merge: does the merged model degrade first (instability)?"),
    dict(tag="adam_reset_m", src=BASE, merge="--reset-optim", note="plain split, the merged model anneals with a fresh optimizer (instead of the mean of the sub-models' Adam state)"),
    dict(tag="dec_rewarm", src=BASE, dec_env={"OLMOE3_REWARM": "300,{start}"}, note="plain split, the anneal starts with a 300-step warm-up from 0"),
    dict(tag="adam_reset_m_rewarm", src=BASE, merge="--reset-optim", dec_env={"OLMOE3_REWARM": "300,{start}"}, note="both of the above"),
    dict(tag="no_mix", env={"OLMOE3_EMO_RANDOM_FRAC": "0"}, note="sub-models train without the 20% random pools (EMO relevance pools only)"),
    dict(tag="no_emo", env={"OLMOE3_EMO": "0", "OLMOE3_EMO_RANDOM_FRAC": "0"}, note="sub-models train with standard routing, no document pools at all"),
    dict(tag="rewarm", env={"OLMOE3_REWARM": "500,{start}"}, note="each sub-model starts with a 500-step warm-up from 0 after the cut"),
    dict(tag="adam_reset_cut", cut_opts="--reset-optim", env={"OLMOE3_REWARM": "500,{start}"}, note="sub-models start with a fresh optimizer and a 500-step warm-up"),
    dict(tag="sub_bs256", bs=256, note="each sub-model at batch 256 on its quarter (1,192 steps): the opposite of bs16, same data"),
    # parked 2026-12-22 (four 16-node jobs were holding up a dozen 4-node ones on a full cluster; sub_bs256 says batch 256 in sub-models does not help):
    # dict(tag="sub_bs256_x4", bs=256, more=4, note="each sub-model at batch 256 for 4,768 steps = 10B tokens each, 4x the joint run's data in aggregate"),
    dict(tag="joint_frz_trunk", joint_bs=64, env={"OLMOE3_LR_MULT": "trunk=0"}, note="reference for frz_trunk, not a split: the joint model 10B-20B training only experts and routers. What expert-only training is worth without the cut"),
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
    M1 = x["b1"] or B1; E1 = round(M1 / 0.9); assert M1 == B1 or (x["joint_bs"] and not x["scratch"]), "b1 is for joint_bs experiments"   # the merge step and the end of the anneal
    e = {"OLMOE3_EMO": 1, "OLMOE3_EMO_RANDOM_FRAC": "0.2", "OLMOE3_WANDB_TAGS": f"disjoint,dj_{tag}", "OLMOE3_SAVE_ROOT": f"{DW}/runs", "_MIN_RUNTIME": "2h"}
    if x["nodes"]: assert x["bs"] == 64 and not x["joint_bs"] and x["nodes"] in (1, 2); e.update({"_NODES": x["nodes"], "OLMOE3_ACCUM": 1, "_MIN_RUNTIME": "4h"})
    bs = x["bs"]; cv = lambda s: s * 64 // bs; assert bs in (16, 64, 256)    # steps at batch 64 -> steps at batch bs
    e_sub = {} if bs == 64 else {"OLMOE3_BATCH_SEQS": bs, "_NODES": bs // 16, "_MIN_RUNTIME": "8h"}
    if x["sub_nodes"]: assert bs == 64 and not x["nodes"] and x["sub_nodes"] in (1, 2); e_sub = {"_NODES": x["sub_nodes"], "OLMOE3_RANK_MB": 8 // x["sub_nodes"], "_MIN_RUNTIME": "4h"}
    fmt = lambda d, **kw: {k: v.format(**kw) if isinstance(v, str) else v for k, v in d.items()}
    if x["joint_bs"]:
        q = x["joint_bs"] // 64; s0, s1 = B0 // q, round(M1 / q); G = f"{D_}/groups.json"; sub = f"{D_}/runs/{run('r0_sub0')}"
        assert not (x["grp"] and x["docgrp"]) and (not x["scratch"] or q == 1) and all(m % q == 0 and m < M1 for m in x["mids"])
        yield run("cut0"), "tool", " && ".join([f"{TOOLS} partition --k {K} --whole {ALL} --out {G}"] + ([] if x["scratch"] else [f"{TOOLS} slice --src {JOINT_CKPT} --groups {G} --group 0 --step {s0} --batch-seqs {x['joint_bs']} --out {D_}/start"])
                                                 + ([f"{TOOLS} partition --k {K} --seed 0{' --whole ' + whole if whole and x['grp'] else ''}{' --shared %d' % x['shared'] if x['shared'] else ''} --out {D_}/part.json"] if x["grp"] or x["docgrp"] else [])), [f"joint:{B0}"]
        yield run("r0_sub0"), "train", {**e, "OLMOE3_LR": x["lr"], "OLMOE3_STEPS": s1, **({"OLMOE3_FIXED_STEPS": f"{B0},{B1}", "_MIN_RUNTIME": "8h"} if x["scratch"] else {"OLMOE3_LOAD_PATH": f"{DW}/start/step{s0}"}), "OLMOE3_BATCH_SEQS": x["joint_bs"], "_NODES": 4 * q,
                                        **({"OLMOE3_GROUPS": f"{DW}/part.json"} if x["grp"] else {}), **({"OLMOE3_LOCAL_SGD": f"{K},{x['lsgd']}"} if x["lsgd"] else {}), **({"OLMOE3_DOCGROUPS": f"{DW}/part.json"} if x["docgrp"] else {}),
                                        **({"OLMOE3_FIXED_STEPS": ",".join(str(m // q) for m in x["mids"])} if x["mids"] else {}), **x["env"]}, [run("cut0")]
        yield run(f"merge{M1}"), "tool", f"{TOOLS} slice --src {sub}/step{s1} --groups {G} --group 0 --step {M1} --out {D_}/merged && rm -rf {D_}/start" + ("" if x["keep"] or x["keepall"] or x["mids"] else f" {sub}"), [run("r0_sub0")]
        for m in x["mids"]: yield run(f"merge{m}"), "tool", f"{TOOLS} slice --src {sub}/step{m // q} --groups {G} --group 0 --step {m} --out {D_}/merged", [run("r0_sub0")]
    elif x["rounds"] == 0:
        yield run(f"merge{B1}"), "tool", f"{TOOLS} partition --k {K} --whole {ALL} --out {D_}/groups.json && {TOOLS} slice --src {x['start'] or JOINT_CKPT} --groups {D_}/groups.json --group 0 --step {B1} --out {D_}/merged", [f"joint:{B1 if x['start'] else B0}"]
    elif x["src"]:
        srcs, groups = x["src"]
        yield run(f"merge{B1}"), "tool", f"{TOOLS} merge {' '.join('--src ' + s for s in srcs)} --groups {groups} --step {B1} --out {D_}/merged {x['merge'].format(base=JOINT_CKPT)}", [f"joint:{B0}"]
    else:
        Bd = [B0 + round(i * (B1 - B0) / x["rounds"]) for i in range(x["rounds"] + 1)]
        for r, (b0, b1) in enumerate(zip(Bd, Bd[1:])):
            n = [-(-(b1 - b0) // K)] * (K - 1); n.append(b1 - b0 - sum(n)); st = [b0 + sum(n[:g]) for g in range(K)]; last = b1 == B1
            if x["more"] > 1: n = [x["more"] * (b1 - b0) // K] * K; st = [B0 + x["more"] * (b0 - B0) + g * n[0] for g in range(K)]   # round r reads the stream after everything round r-1 read
            s0 = [cv(s) for s in st]; s1 = [s0[g] + max(1, round(n[g] * 64 / bs)) for g in range(K)]      # each sub-model's first and last step, counted in its own batches
            src = JOINT_CKPT if r == 0 else f"{D_}/merged/step{b0}"; G = f"{D_}/r{r}/groups.json"
            P = f"r{r}/part.json"; assert not x["own"] or full
            yield run(f"cut{r}"), "tool", " && ".join([f"{TOOLS} partition --k {K} --seed {r if x['redraw'] else 0}{' --whole ' + whole if whole else ''} --out {G}"] + ([f"{TOOLS} partition --k {K} --seed {r if x['redraw'] else 0} --out {D_}/{P}"] if x["own"] else []) + [
                f"{TOOLS} slice --src {src} --groups {G} --group {g} --step {s0[g]} --batch-seqs {bs} {x['cut_opts']} --out {D_}/r{r}/start/g{g}" for g in range(K)]), [f"joint:{B0}" if r == 0 else run(f"merge{b0}")]
            for g in range(K):
                yield run(f"r{r}_sub{g}"), "train", {**e, "OLMOE3_LR": x["lr"], "OLMOE3_NUM_EXPERTS": 512 if full else 512 // K, **({"OLMOE3_WHOLE_LAYERS": whole} if whole and not full else {}),
                                                     "OLMOE3_STEPS": s1[g], "OLMOE3_LOAD_PATH": f"{DW}/r{r}/start/g{g}/step{s0[g]}", **({"OLMOE3_OWN": f"{DW}/{P}:{g}"} if x["own"] else {}), **e_sub, **fmt(x["env"], start=s0[g])}, [run(f"cut{r}")]
            subs = [f"{D_}/runs/{run(f'r{r}_sub{g}')}" for g in range(K)]
            rm = f"rm -rf {D_}/r{r}/start" + (f" {D_}/{P}" if x["own"] else "") + ("" if last and x["keep"] else " " + " ".join(subs)) + ("" if r == 0 else f" {D_}/merged/step{b0}")
            yield run(f"merge{b1}"), "tool", " && ".join([f"{TOOLS} merge {' '.join(f'--src {subs[g]}/step{s1[g]}' for g in range(K))} --groups {G} --step {b1} --out {D_}/merged "
                                                         + (f"--own {D_}/{P} " if x["own"] else "") + x["merge"].format(base=src), rm]), [run(f"r{r}_sub{g}") for g in range(K)]
    yield run("dec"), "train", {**e, "OLMOE3_LR": x["dec_lr"], "OLMOE3_STEPS": E1, "OLMOE3_DECAY_STEPS": E1 - M1, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{DW}/merged/step{M1}", **fmt(x["dec_env"], start=M1, dw=DW)}, [run(f"merge{M1}")]
    for m in x["mids"]:
        yield run(f"dec{m}"), "train", {**e, "OLMOE3_LR": x["dec_lr"], "OLMOE3_STEPS": round(m / 0.9), "OLMOE3_DECAY_STEPS": round(m / 0.9) - m, "OLMOE3_KEEP_FINAL": 0, "OLMOE3_LOAD_PATH": f"{DW}/merged/step{m}", **fmt(x["dec_env"], start=m, dw=DW)}, [run(f"merge{m}")]
    yield run("clean"), "tool", "true" if x["keepall"] else f"rm -rf {D_}/merged {D_}/runs/dj_{tag}_dec*/step*" + ("" if x["keep"] else f" {D_}/runs/dj_{tag}_r*"), [run("dec")] + [run(f"dec{m}") for m in x["mids"]]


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
            M = x["b1"] or B1; E = round(M / 0.9)
            rows.append({**{k: v for k, v in x.items() if k != "src"}, "src": bool(x["src"]), "pre": ce(S, d, M), "end": ce(S, d, E), "t": next((y.get("since") or y.get("created") for y in S.get(d, []) if str(E) in y.get("ce", {})), None),
                         "budgets": {str(m): {"pre": ce(S, f"{d}{m}", m), "end": ce(S, f"{d}{m}", round(m / 0.9))} for m in x["mids"]}, "jobs": {n: [y["id"] for y in X if "id" in y] for n, X in S.items()}})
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
