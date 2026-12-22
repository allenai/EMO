# Disjoint-training research loop

Driver: `scripts/paper_ready/disjoint.py` (experiments are the `EXPS` list; `--export` prints the results table). Started 2026-12-21.

## Setting (fixed)

- Start: joint EMO mix20 (275M ladder model, LR 4.5e-4) checkpoint at 10B tokens.
- Split into 4 groups; disjoint training on partitioned data from 10B to 20B (sub-model g of a round reads that round's g-th quarter of the stream); syncs in between allowed.
- Merge at 20B, then anneal the merged model to 0 over a further 2.2B tokens (last 10% of a 22.2B budget).
- **The only decision metric: held-out CE (tuning set) of the annealed merged model.** Lower is better.
- Target: joint EMO mix20 trained the same way (4.5e-4 to 20B, same anneal) = **2.3234** (before the anneal: 2.4321).

## Known before the loop (LR ablation, all layers split, fixed partition, no sync)

| sub-model LR | merged, 20B | annealed from sub LR | annealed from 4.5e-4 |
|---|---|---|---|
| 1.125e-4 | 2.4741 | 2.3824 | 2.3825 |
| 2.25e-4 | 2.4713 | 2.3726 | 2.3781 |
| 4.5e-4 | 2.4886 | 2.3785 | same |
| 9e-4 | 2.5320 | 2.3965 | 2.3914 |
| 1.8e-3 | 2.5821 | 2.4167 | 2.4217 |

So the plain split is 0.049 to 0.055 behind joint. From the 130B runs: re-partitioning alone does nothing; whole layers never synced drift (worse before the anneal, same after); whole layers synced every 10B improved the pre-anneal curve a lot (130B result pending when the loop started).

## Hypotheses

- H1 step deficit: averaged (shared) weights get 4,768 optimizer steps instead of 19,073; the average of 4 runs behaves like one run with a 4x batch.
- H2 drift: copies of averaged weights move apart; the mean of the weights is worse than any of them.
- H3 router calibration: each group's router rows are trained against 127 others, never against the other 384.
- H4 cut shock: a sub-model starts at 2.858 against 2.518 for the full model.

## Log

(newest first; one line per finished experiment, then what it changed in the plan)

- 2026-12-22 `joint_frz_trunk` annealed **2.3457** (2.4123 before): the joint model training only experts and routers from 10B to 20B, then annealed with everything, is 0.022 behind full joint training and 0.048 ahead of no 10B-20B phase at all (2.3937). That is the ceiling for `own_frz_trunk`. `docgrp` annealed 2.3875 (unrestricted anneal of the document-group model): worse than the plain split. First `own*` sub-models crashed at setup (the router weight is stored flat, the freeze code expected one row per expert); fixed, resubmitted.
- 2026-12-22 `sub_bs256` 2.3763 (merged 2.4631; plain split 2.3785 / 2.4885): batch-256 sub-models on the same data are better before the anneal and the same after it. `adam_reset_cut` 2.3791: fresh optimizer + warm-up in the sub-models, nothing. At 20B, scored inside groups: `docgrp_h` 2.6000, `scratch_docgrp` 2.6061 (joint: 2.4321). `sub_bs256_x4` parked: jupiter is full and its four 16-node jobs were holding up a dozen 4-node jobs.
- 2026-12-22 Three things at once. (1) `docgrp` at 20B, scored unrestricted: 2.5673 (worse than the 10B model it started from, 2.5182; `grp256`: 2.4795); its training loss at the end (2.518) is that of a random-cut sub-model (2.498), not of the joint model (2.33): letting documents choose among 4 fixed random groups buys nothing over assigning them at random. (2) `scratch_docgrp` at 10B, scored inside groups: **2.7140** against 2.5182 for joint EMO at 10B. A model built from the start as 4 document-level groups of 128 experts is 0.2 worse: each group is a 4x smaller model (the experts are most of the parameters), and one switch per document does not make up for it. The document-group direction is dead unless the 20B numbers surprise. (3) `joint_frz_trunk` at 20B: **2.4123**, better than the joint run with everything trained (2.4321): training the experts and routers alone, trunk frozen at 10B, carries the whole 10B-20B phase before the anneal. With `rewarm` 2.3790 (plain split 2.3785: a warm-up after the cut does nothing). New direction `OLMOE3_OWN`: sub-models are the FULL model (all 512 experts, normal routing), each trains only its own 128 experts per layer on its quarter of the data. With the trunk frozen (`own_frz_trunk`) nothing shared moves: the merge is exact and no sync is ever needed. `own` also trains and averages the trunk.
- 2026-12-22 `no_emo` **2.3675** (merged 2.4808; plain split 2.3785 / 2.4885): sub-models trained with standard routing (no document pools) and merged, then annealed as EMO, are 0.011 better than the plain split: the best real split so far, same as the per-step-synced cut (2.3689). Note: `docgrp_h`'s start-of-run score equals the unrestricted one (2.5182), so the start-of-run scoring probably runs before the group masks are set; the end-of-run scores will tell.
- 2026-12-22 `no_mix` 2.3745 (merged 2.4996; plain split 2.3785 / 2.4885): sub-models without the 20% random pools end 0.004 better after the anneal, slightly worse before it. Small. `docgrp` and `scratch_docgrp` train; token shares of the four groups stay near a quarter from the joint 10B model, and from scratch go 0.39/0.33/0.20/0.09 (first 500 steps) to 0.26/0.33/0.26/0.16 (next 500): no collapse.
- 2026-12-22 `grp256` annealed: **2.3689** (LR 9e-4: 2.3744). The same run without the cut: 2.3222; plain split, never synced: 2.3785. **Syncing every shared weight at every step buys back 0.010 of the 0.055; the expert cut alone costs 0.047.** (The soup's 0.033 and this 0.047 do not add up to 0.055: once the experts are cut, the missing sync hardly matters.) So the problem to solve is the cut itself: a random 128 of 512 experts for a random quarter of the documents. Each group has to become a complete model, and the merged model is four redundant ones. New direction, `OLMOE3_DOCGROUPS`: the group is chosen per document (the group holding the most of the document's router mass in the first MoE layer, 20% of documents at random), so the data is partitioned by content and groups can specialise. `docgrp` / `docgrp_h` from the joint 10B model (unrestricted vs group-restricted anneal and scoring), `scratch_docgrp` with the first 10B changed too (groups from step 0). These are one-model runs (= per-step sync); a real no-sync version comes next if they close the gap.
- 2026-12-22 `adam_reset_m` 2.3788, `adam_reset_m_rewarm` 2.3786 (plain split 2.3785): a fresh optimizer for the anneal, with or without a warm-up, changes nothing. `no_emo` sub-models end at 2.5475 alone (EMO sub-models: 2.572), merged result pending.
- 2026-12-22 `grp256` **before the anneal: 2.4795** (the same run without the cut, `joint_bs256`: 2.3547; plain split: 2.4885); at LR 9e-4 2.5184 (without the cut 2.3923). So with the shared weights synced every step the expert cut alone still costs 0.125 before the anneal: nearly all of the plain split's pre-anneal deficit is the cut, not the missing sync. Reading: H3, each group's router rows are only ever compared with their own 127 experts, the unmasked model at evaluation compares all 512. Anneals queued; they say how much of this an unmasked anneal repairs. Added `joint_frz_trunk` (joint model training only experts and routers) as the reference for `frz_trunk`.
- 2026-12-22 `probe_base` / `probe_joint` (tuning CE at 0/10/30/100/300/1000 steps into the anneal, then the end): split 2.4885, 2.4626, 2.4689, 2.4811, 2.4848, 2.4671, 2.3785; joint 2.4321, 2.4313, 2.4311, 2.4301, 2.4265, 2.4062, 2.3232. The merged model jumps 0.026 better in 10 steps, gives almost all of it back by step 300, then falls in parallel with joint: no blow-up, but the gap is 0.056 at the merge, 0.058 at step 300, 0.061 at step 1000 and 0.055 at the end, so the anneal repairs nothing. (The joint anneal rerun lands on 2.3232 against 2.3234: run-to-run noise is about 0.0002.)
- 2026-12-22 `dec_rewarm` 2.3786 (plain split 2.3785): a 300-step warm-up at the start of the anneal changes nothing. `no_mix` first sub-model ends at 2.5705 (with random pools: 2.572): no sign that the 20% random pools matter inside a sub-model.
- 2026-12-22 `soup_r4` 2.3517 (soup: 2.3559), `r4` 2.3780 (plain split: 2.3785): a sync every 2.5B (1,192 steps) is worth nothing. Between that and the per-step sync (2.32) lies the whole effect, so the useful sync interval is far below 1,000 steps: not reachable with one Beaker job per round, needs in-job syncing. First `grp256` attempts crashed on a log line (fixed).
- 2026-12-21 `joint_bs256_lr9e-4` **2.3123** (2.3923 before the anneal): 0.011 *better* than the target. Queued `grp256_lr9e-4`.
- 2026-12-21 `joint_bs256` **2.3222** (2.3547 before the anneal): one model at batch 256 for 4,768 steps *matches the target* (2.3234). So 4 workers whose weights are synced every step lose nothing against joint training at batch 64: the 0.033 cost of the soup is purely the cost of not syncing. Next: `grp256`, the same run with the expert cut (rank groups restricted to their 128 experts per layer through the router; shared weights get the whole batch's gradient, each expert only its group's): if it also lands near 2.32 the cut is free under per-step sync and the remaining question is how rarely one can sync. Implementation: OLMOE3_GROUPS in tiny275m.py (unit-tested on CPU: routing stays inside the group, no gradient reaches other groups' router rows, eval unmasked).
- 2026-12-21 `bs16_lr2.25e-4` 2.3897, `soup_bs16` 2.3808 (the batch-64 soup: 2.3559): small batch loses everywhere. The opposite direction wins before the anneal: `joint_bs256` reaches **2.3547 at 20B** (joint at batch 64: 2.4321) and 2.3923 at LR 9e-4; anneals pending. If the anneal keeps it, the per-step-synced limit is at or beyond the target, and sync frequency is the lever.
- 2026-12-21 `bs16` **2.4071** (merged 2.6089; sub-models end at 2.735 against 2.572 at batch 64): batch-16 sub-models at 4.5e-4 are *worse than no split phase at all*. More optimizer steps on the same tokens is not the fix; at constant LR the smaller batch only raises the noise floor (2.25e-4 sub-models end at 2.641, still above batch 64). H1 in its "too few steps" form is dead. `frz_experts` 2.3897 (trunk-only sub-models): trunk-only is worth 0.004, experts-only 0.007, both 0.015, roughly additive. `soup_r4` first sync: the average of 4 copies after 0.6B each scores 2.4223 against 2.518 at the cut, then each copy bounces back to 2.49 at constant LR. Next: `joint_bs256` at 4.5e-4 and 9e-4, one full model at batch 256 for 4,768 steps = the limit of 4 copies synced every step; if that is also far from 2.3234 the target cannot be reached by any synced parallel scheme at these LRs and the work is in LR/schedule, not in the merge.
- 2026-12-21 `noop` **2.3937**: the 10B model annealed with no 10B-20B phase at all. Scale of everything: joint's 10B of training is worth 0.070 after the anneal (2.3937 -> 2.3234); the soup recovers 0.038 of it, the plain split 0.015, the frozen-trunk split 0.007.
- 2026-12-21 `base` 2.3785 (merged 2.4885): reproduces the LR ablation's plain split to the 4th decimal, the pipeline is sound. `soup` **2.3559** (merged 2.3961, better than the joint model before its anneal, 2.4321: averaging four copies acts like an anneal). So of the 0.055 gap, **0.033 is the cost of parallel training itself (4 copies x a quarter of the steps, then averaged) and 0.023 is the cost of cutting the experts**. Any split result should now be read against 2.3559 as well as 2.3234.
- 2026-12-21 `frz_trunk` 2.3869 (merged 2.5026 before the anneal; the merge confirmed 370 trunk tensors identical in all sub-models): worse than the plain split by 0.008, so the averaged trunk updates help a little and the trunk merge is not what costs. `m_s4_lr4.5e-4` 2.3929: worse again than 1x and 2x. Noted from the soup's sub-models: a full copy trained on its quarter goes 2.5182 -> 2.487 in 4,768 steps, i.e. **every sub-model takes a quarter of the joint run's optimizer steps**. Next: `bs16` (sub-models at batch 16, 19,074 steps each on the same quarter, 1 node) at two LRs, and `noop` (anneal the 10B model directly) to measure what the split phase is worth at all.
- 2026-12-21 pipeline bug: the param-group check added with OLMOE3_LR_MULT rejected runs without a multiplier; `base` and `soup` sub-models crashed at start 10-12 times each. Fixed in be2338bd4.
- 2026-12-21 `m_s2_lr4.5e-4` 2.3781, `m_s2_lr2.25e-4` 2.3770, `m_s4_lr4.5e-4` (merged model broken, 8.58 before the anneal): scaling the mean update of the shared weights by 2 makes the merged model much worse before the anneal (2.61 against 2.49) and changes nothing after it (2.3785 / 2.3726 with the plain mean). **The anneal lands on about 2.378 whatever the merge does to the shared weights**, so the gap is not a too-small step of the averaged weights. Next: find which part carries the gap (frozen trunk, frozen experts, soup).

## The user's list (2026-12-22)

Goal restated by the user: show that there exists a world where disjoint training works; ideally on partitioned data (no more data than joint), but more data in aggregate is acceptable, especially while exploring. The first 10B of joint training may be changed too, if something should be built into the model from the start.

| Question | Experiments |
|---|---|
| Does the way the optimizer is split / merged make sense? | `adam_reset_m` (fresh optimizer for the anneal), `adam_reset_cut` (fresh optimizer + warm-up in sub-models) |
| New warm-up after the split? | `rewarm` (sub-models), `dec_rewarm`, `adam_reset_m_rewarm` (after the merge) |
| Larger batch per split? | `sub_bs256` (same data), `sub_bs256_x4` (4x data) |
| Sub-models without the 20% random pools, or without EMO? | `no_mix`, `no_emo` |
| Degradation in the first steps after the merge (instability)? | `probe_base` against `probe_joint`: scores 10/30/100/300/1000 steps into the anneal |
| Change the first 10B? | `scratch_docgrp` (document-chosen groups from step 0). Earlier note: train 0-10B already in 4 rank groups (OLMOE3_GROUPS from step 0, possibly with a share of unrestricted ranks) so that the cut is not a shock; needs a `pre` mechanism in disjoint.py |

## Ideas not tried yet

- Sum of updates instead of mean at the merge for shared weights (`--shared-scale`), per-group LR (trunk vs experts), frozen trunk in sub-models.
- Sync frequency (2.5B, 1B, 0.5B); whole layers + sync; soup (no cut) as the bound on what parallelism alone costs.
- Sequential hand-off of the trunk between sub-models (diagnostic: removes H1 and H2, keeps the expert partition).
- Router: re-calibrate group scales at the merge; train sub-model routers against frozen copies of the other experts.
- Sub-models that keep all 512 experts but train only their own group (no cut shock, full-size sub-models).
- Overlapping groups; data assigned to sub-models by the joint router's document pools instead of at random.
- Adam state at the merge (mean vs reset vs max of second moments); short LR warm-up after each cut.
