# paper_ready: experiments on a tuned, current baseline

Model and recipe: `tiny275m.py`, the scaling ladder's current 275M MoE (512 experts, top-16, KDA) with correct weight-decay groups, global load balancing
and LR decay. Its docstring lists every difference from `scripts/sparse_experts/olmoe3_275m.py`. It runs on OLMo-core main, pinned as the second submodule
`external/OLMo-core-v3`; the older experiments keep `external/OLMo-core`.

1. **LR sweep** (`lr_sweep.sh`): standard MoE, one constant-LR trunk per LR, a 10% linear decay to 0 ending at 4B / 8B / 16B / 32B tokens from each. The best
   decayed LR per length gives the trend that sets the LR of the 130B runs. LRs are compared by the CE after decay on `val` (6,808 held-out
   instances); `report` is a disjoint sample of 7,993 with a different source mix (about 0.05 lower CE), for reporting.

2. **130B baseline** (`std512_130b_lr4.5e-4`, launched by the same driver): LR 4.5e-4, the middle of the sweep's extrapolations (3.5e-4 to 5.3e-4), last 10%
   decayed to 0. Saved under `paper_ready/baseline/`, with permanent checkpoints at 10, 20, 30, 50, 70, 100 and 117B tokens and at the end.
3. **Load-balancing weight** (`lb<w>_trunk`, `lb<w>_decay_{8,16}b`, same driver): weight 0, 0.001 and 0.1 against the recipe's 0.01, at LR 1.2e-3, trained from
   scratch and decayed at 8B and 16B. Saved under `paper_ready/lb_sweep/`.

```bash
bash scripts/paper_ready/lr_sweep.sh            # status
bash scripts/paper_ready/lr_sweep.sh --submit   # submit what can run, re-submit what ended early (commit + push first)
```
Checkpoints: `/weka/oe-training-default/ryanwang/EMO/paper_ready/lr_sweep/<run>/`, held-out scores in `<run>/heldout/step*.json`; W&B `emo-extension`, tag `paper_ready`.
