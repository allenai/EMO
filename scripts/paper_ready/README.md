# paper_ready: experiments on a tuned, current baseline

Model and recipe: `tiny275m.py`, the scaling ladder's current 275M MoE (512 experts, top-16, KDA) with correct weight-decay groups, global load balancing
and LR decay. Its docstring lists every difference from `scripts/sparse_experts/olmoe3_275m.py`. It runs on OLMo-core main, pinned as the second submodule
`external/OLMo-core-v3`; the older experiments keep `external/OLMo-core`.

1. **LR sweep** (`lr_sweep.sh`): standard MoE, one constant-LR trunk per LR, a 10% linear decay to 0 ending at 4B / 8B / 16B / 32B tokens from each. The best
   decayed LR per length gives the trend that sets the LR of the 130B runs. LRs are compared by the CE after decay on `val` (8,000 held-out
   instances); `report` is a disjoint sample of the same size for reporting.

```bash
bash scripts/paper_ready/lr_sweep.sh            # status
bash scripts/paper_ready/lr_sweep.sh --submit   # submit what can run, re-submit what ended early (commit + push first)
```
Checkpoints: `/weka/oe-training-default/ryanwang/EMO/paper_ready/lr_sweep/<run>/`, held-out scores in `<run>/heldout/step*.json`; W&B `emo-extension`, tag `paper_ready`.
