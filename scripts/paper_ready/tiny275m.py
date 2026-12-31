"""The "paper-ready" 275M MoE: the OLMo-core team's current scaling-ladder 275M rung (allenai/scaling-ladders main, ladders/olmoe3/workloads/
arch.py, the OLMo 3.5 hero recipe at 275M active parameters), trained on ai2/jupiter H100s.

Model: d_model 544, 16 layers, 4 heads / 2 KV heads x 128, KDA everywhere except NoPE gated full attention at layers 7 and 15, dense layer 0
(8 x d_model), 15 MoE layers of 512 routed experts (top-16, hidden 544, latent 272) + 1 shared. 280.0M active / 3.583B total.

Differences from scripts/sparse_experts/olmoe3_275m.py (the architecture of the earlier experiments), all deliberate:
  * architecture above; OLMo-core main (external/OLMo-core-v3) instead of the August branch, which also keeps KDA's decay parameters in FP32 (#967)
  * token embeddings are really exempt from weight decay ("*embeddings.weight"; the old pattern never matched)
  * global load balancing (local-batch counts summed over all ranks) for standard AND EMO routing. The balancing window is one micro-batch over
    all ranks, so ranks x OLMOE3_RANK_MB must equal the 64-sequence batch (no gradient accumulation): enforced below, so node count cannot change the loss
  * LR decay to 0 is part of the recipe: a constant-LR trunk, and decay runs that branch off its checkpoints
Same as before: Dolma 3.5 14T in the same order (loader seed 928543231), 64 x 8192 = 524,288 tokens per step, AdamW (0.9, 0.95) wd 0.1, clip 1.0,
2,000-step linear warmup. On H100 flash-attn 2 and the FLA KDA kernel replace the ladder's Blackwell-only kernels (same math).

  torchrun ... scripts/paper_ready/tiny275m.py train <run_name> ai2/jupiter      # normally through scripts/paper_ready/launch_*.sh
Env:
  OLMOE3_LR             peak LR (required)
  OLMOE3_STEPS          last step of the run = the end of the LR schedule (required)
  OLMOE3_DECAY_STEPS    linear decay to 0 over the last N steps; 0 (default) = constant LR to the end
  OLMOE3_LOAD_PATH      checkpoint to branch from, with optimizer, step counter and data position (a restarted job resumes its own folder first)
  OLMOE3_FIXED_STEPS    permanent checkpoints, comma separated; nothing else is kept except a rolling one every OLMOE3_EPHEMERAL steps (default 1000)
  OLMOE3_KEEP_FINAL     1 (default) saves the last step; 0 for decay runs that only report their score
  OLMOE3_HARD_STOP      stop here without changing the schedule (smoke tests)
  OLMOE3_EVAL_STEPS     extra steps at which the held-out CE is measured (always measured at the start of a branched run and at the end)
  OLMOE3_EMO            1 = EMO document pools (16..all experts, uniform size); 0 (default) = standard routing
  OLMOE3_EMO_RANDOM_FRAC  with EMO: this fraction of the training documents gets a uniformly random pool instead of the relevance pool (0.2 = "mix20"; default 0)
  OLMOE3_NUM_EXPERTS    routed experts per MoE layer (default 512); 128 for a 4-way sub-model cut by split_tools.py. Top-k stays 16
  OLMOE3_WHOLE_LAYERS   comma list of MoE layers that keep all 512 experts in a sub-model (split_tools.py partition --whole); default none
  OLMOE3_LB_WEIGHT, OLMOE3_WEIGHT_DECAY   default 0.01, 0.1
  OLMOE3_NUM_NODES, OLMOE3_NUM_GPUS, OLMOE3_RANK_MB
  OLMOE3_LOCAL_SGD      "K,H": local SGD, the ranks train as K independent models whose weights and Adam moments are averaged every H steps (see LOCAL_SGD below)
"""
from __future__ import annotations

import json, logging, math, os, re, sys
from copy import deepcopy
from datetime import timedelta
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.distributed as dist

from olmo_core.config import DType
from olmo_core.data import DataMixBase, InstanceFilterConfig, NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerName
from olmo_core.data.utils import get_labels
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.distributed.utils import get_rank, get_world_size
from olmo_core.internal.experiment import CommonComponents, DataComponents, build_config, main
from olmo_core.nn.attention import AttentionBackendName, AttentionConfig, AttentionType, GateConfig, GateGranularity, KimiDeltaAttentionConfig
from olmo_core.nn.ddp import OLMoDDPTransformerBlockConfig
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe import EmoRouterConfig, LatentMoEConfig, MoELoadBalancingLossGranularity, MoERouterGatingFunction
from olmo_core.nn.moe.v2.ep_config import ExpertParallelConfig, ExpertParallelPath
from olmo_core.nn.moe.v2.fp8 import MoERowwiseFP8Config
from olmo_core.nn.moe.v2.routed_experts import RoutedExpertsConfig
from olmo_core.nn.moe.v2.router import MoERouterConfigV2
from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig
from olmo_core.nn.transformer import OLMoDDPModelConfig, TransformerBlockType, TransformerType
from olmo_core.optim import OLMoDDPOptimizerConfig, OptimGroupOverride
from olmo_core.optim.scheduler import WSD, ConstantWithWarmup
from olmo_core.train import Duration, LoadStrategy, TrainerConfig
from olmo_core.train.callbacks import BeakerCallback, Callback, CheckpointerCallback, CheckpointRemovalStrategy, SpeedMonitorCallback, WandBCallback
from olmo_core.train.checkpoint import CheckpointerConfig
from olmo_core.train.train_module import OLMoDDPTrainModuleConfig, TransformerDataParallelConfig
from olmo_core.utils import get_default_device

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
env = os.environ.get
ints = lambda name: [int(x) for x in env(name, "").split(",") if x]

# ---- model: the ladder's 275m geometry -------------------------------------------------------------------------------------------------------
VOCAB_SIZE, EOS = 100_352, 100_257
D_MODEL, N_LAYERS, N_HEADS, N_KV_HEADS, HEAD_DIM = 544, 16, 4, 2, 128
NUM_EXPERTS, TOP_K, LATENT = int(env("OLMOE3_NUM_EXPERTS", "512")), 16, D_MODEL // 2
WHOLE_LAYERS = sorted(int(x) for x in env("OLMOE3_WHOLE_LAYERS", "").split(",") if x)
INIT_SEED, INIT_STD = 12536, 0.02
FULL_ATTENTION_LAYERS = tuple(range(7, N_LAYERS, 8))
EXPECTED_PARAMS = (279_993_216, 225_401_728, 3_582_638_976)   # active, active non-embedding, total: the ladder's own guard

# ---- recipe ----------------------------------------------------------------------------------------------------------------------------------
SEQ_LEN, BATCH_SEQS, WARMUP = 8192, int(env("OLMOE3_BATCH_SEQS", "64")), 2000   # 64 everywhere but the disjoint loop's small-batch sub-models
BATCH = SEQ_LEN * BATCH_SEQS
LOADER_SEED = 928_543_231
LR, STEPS, DECAY = float(env("OLMOE3_LR", "nan")), int(env("OLMOE3_STEPS", "0")), int(env("OLMOE3_DECAY_STEPS", "0"))
LOAD_PATH, HARD_STOP = env("OLMOE3_LOAD_PATH") or None, int(env("OLMOE3_HARD_STOP", "0")) or None
FIXED_STEPS, EVAL_STEPS = ints("OLMOE3_FIXED_STEPS"), ints("OLMOE3_EVAL_STEPS")
REWARM = ints("OLMOE3_REWARM")   # "N,FROM": a second warm-up, the LR ramps linearly from 0 at step FROM to its scheduled value at step FROM+N (after a cut or a merge)
assert len(REWARM) in (0, 2), REWARM
KEEP_FINAL, EMO = env("OLMOE3_KEEP_FINAL", "1") == "1", env("OLMOE3_EMO", "0") == "1"
EMO_RANDOM_FRAC = float(env("OLMOE3_EMO_RANDOM_FRAC", "0"))
if not (0 <= EMO_RANDOM_FRAC < 1) or (EMO_RANDOM_FRAC and not EMO): raise SystemExit(f"OLMOE3_EMO_RANDOM_FRAC={EMO_RANDOM_FRAC} needs OLMOE3_EMO=1 and a value in [0, 1)")
# LR multipliers per part of the model, e.g. "trunk=0,experts=1,router=1" (0 freezes): experts = routed experts' weights, router = their routers, trunk = the rest
LR_MULT = {"trunk": 1.0, "experts": 1.0, "router": 1.0} | {k: float(v) for k, _, v in (kv.partition("=") for kv in env("OLMOE3_LR_MULT", "").split(",") if kv)}
assert set(LR_MULT) == {"trunk", "experts", "router"}, LR_MULT
# A partition file of split_tools.py. With it ONE full model trains as K sub-models whose shared weights are synced every step: rank r is in group r*K//ranks,
# its documents may only use that group's experts in each layer (router logits of the others are -inf in training; pools are drawn in 16..group size).
# Shared weights get the gradient of the whole batch, each expert only that of its group's ranks. Eval is the full model.
GROUPS = env("OLMOE3_GROUPS") or None
# with OLMOE3_GROUPS: in training every document's pool is the whole group (no EMO pool sampling): the sub-models route like a standard MoE. A layer whose
# groups all hold every expert (split_tools.py partition --whole) is then an ordinary unrestricted layer.
GROUPS_FULLPOOL = env("OLMOE3_GROUPS_FULLPOOL", "0") == "1"
# A partition file of split_tools.py, like OLMOE3_GROUPS, but the group is chosen per DOCUMENT instead of per rank: in the first MoE layer a document takes
# the group that holds the most of its summed router score (with OLMOE3_EMO_RANDOM_FRAC, that share of documents takes a random group), and in every layer
# it is routed inside that group only (logits of the other groups -inf, pools drawn in 16..group size). One model trained this way is K sub-models with
# every shared weight synced each step and the data partitioned by document content. OLMOE3_DOCGROUPS_EVAL=1 routes the same way at evaluation
# (the pool is then the whole group); default is the unrestricted model.
DOCGROUPS, DOCGROUPS_EVAL = env("OLMOE3_DOCGROUPS") or None, env("OLMOE3_DOCGROUPS_EVAL", "0") == "1"
# "<partition file>:<g>": the model keeps every expert and routes as always, but only group g's experts (and their router rows) are trained; the rows of
# all other experts are frozen (gradient zeroed before the optimizer step, values put back after it). K such runs on K parts of the data train disjoint
# sets of experts, each inside the full model; split_tools.py merge --own takes every expert from its owner.
OWN = env("OLMOE3_OWN") or None
# "K,H": local SGD over rank groups. Rank r is in group r*K//ranks (as with OLMOE3_GROUPS) and the K groups are K independent models: each averages its
# gradient, clips it, counts expert load and keeps its Adam state over its own ranks only, on its own K-th of every global batch (the data loader is
# untouched: a group of 32 ranks x 2 sequences trains at batch 64 inside a batch of 256). Every H steps, on the last step, and before any checkpoint or
# held-out evaluation, the FP32 weights and both Adam moments are averaged over the K groups (H=1: averaged after every step). With OLMOE3_GROUPS the rows
# of an expert that only one group routes to are COPIED from that group (weights and moments) instead of averaged: the other groups give them no task
# gradient but still weight-decay them. Everything else (every layer whose groups hold all experts, every non-expert tensor) is averaged.
LOCAL_SGD = ints("OLMOE3_LOCAL_SGD")
assert len(LOCAL_SGD) in (0, 2) and (not LOCAL_SGD or (LOCAL_SGD[0] >= 2 and LOCAL_SGD[1] >= 1)), f"OLMOE3_LOCAL_SGD must be '<groups >= 2>,<steps >= 1>', got {LOCAL_SGD}"
assert not (LOCAL_SGD and OWN), "OLMOE3_LOCAL_SGD excludes OLMOE3_OWN (frozen rows are restored in the model weights only, the sync works on the optimizer's)"
PG_TIMEOUT = 3600   # seconds a rank may wait in a collective; the default process group and the local-SGD groups
LB_WEIGHT, WEIGHT_DECAY = float(env("OLMOE3_LB_WEIGHT", "0.01")), float(env("OLMOE3_WEIGHT_DECAY", "0.1"))
NODES, GPUS, RANK_MB = int(env("OLMOE3_NUM_NODES", "1")), int(env("OLMOE3_NUM_GPUS", "8")), int(env("OLMOE3_RANK_MB", "8"))
# OLMOE3_ACCUM=1 allows fewer GPUs than the batch needs: each rank then accumulates gradients over BATCH_SEQS / (ranks x RANK_MB) micro-batches per step.
# Same optimizer step count and data, but the load-balancing loss is computed per micro-batch pass (ranks x RANK_MB sequences) instead of over all 64.
ACCUM = env("OLMOE3_ACCUM", "0") == "1"
if NODES * GPUS * RANK_MB != BATCH_SEQS and not (ACCUM and BATCH_SEQS % (NODES * GPUS * RANK_MB) == 0):
    raise SystemExit(f"{NODES} nodes x {GPUS} GPUs x OLMOE3_RANK_MB={RANK_MB} != {BATCH_SEQS} sequences: accumulation would change the load-balancing window")
if not (LR > 0 and STEPS > WARMUP and 0 <= DECAY <= STEPS - WARMUP):
    raise SystemExit(f"bad schedule: OLMOE3_LR={LR} OLMOE3_STEPS={STEPS} OLMOE3_DECAY_STEPS={DECAY}")
DATA_ROOT = env("OLMOE3_DATA_ROOT", "s3://ai2-llm")
SAVE_ROOT = env("OLMOE3_SAVE_ROOT", "/weka/oe-training-default/ryanwang/EMO/paper_ready")
WORK_DIR = env("OLMOE3_WORK_DIR", "/weka/oe-training-default/ryanwang/dataset-cache")
# samples of the training stream at ~300B tokens, beyond every run here: "val" (6,808 instances) for choosing hyperparameters, "report" (7,993) for reporting.
# Their source mix differs (val has 108 math and no "other" instances; report 800 and 493), so their CE levels differ by about 0.05
SAMPLES = "/weka/oe-training-default/ryanwang/EMO/sparse_experts/olmoe3_routing"
HELDOUT = {"val": f"{SAMPLES}/sample_8k_300b_val.npz", "report": f"{SAMPLES}/sample_8k_300b.npz"}


class Dolma3p5(DataMixBase):
    """The 14T mix, which OLMo-core main no longer ships; the list is read from the August submodule so the file order (= the data order) is unchanged."""
    full = "Dolma3p5-14t"

    def build(self, base_dir: str, tokenizer: str) -> Tuple[List[str], List[str]]:
        assert tokenizer == TokenizerName.dolma2, tokenizer
        rows = [l.strip().split(",") for l in (ROOT / "external/OLMo-core/src/olmo_core/data/mixes/Dolma3p5-14t.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
        assert len(rows) == 1167, len(rows)
        return [f"{base_dir.rstrip('/')}/{p.replace('{TOKENIZER}', tokenizer)}" for _, p in rows], [l for l, _ in rows]


@dataclass
class HeldoutCE(Callback):
    """Mean next-token CE over whole held-out instances (the metric of the earlier reports), all experts available. One json per measured step."""
    paths: dict = field(default_factory=dict)
    out_dir: str = ""
    steps: List[int] = field(default_factory=list)
    on_start: bool = False
    batch_size: int = 2

    def pre_train(self):
        if self.on_start: self.run()

    def post_step(self):
        if self.step in self.steps and self.step != self.trainer.max_steps: self.run()

    def post_train(self):
        if self.step != getattr(self, "_measured", None): self.run()   # a run that only scores a checkpoint (OLMOE3_STEPS = its step) has measured it at the start

    def run(self):
        self._measured = self.step
        tm, dev, rank, world = self.trainer.train_module, get_default_device(), get_rank(), get_world_size()
        if LOCAL_SGD: lsgd_sync(tm, self.step, "before an evaluation")   # the score is that of the averaged model, on every rank
        res = {"step": self.step, "tokens": self.trainer.global_train_tokens_seen, "lr": LR, "decay_steps": DECAY, "final_step": STEPS}
        dump = DUMP_USAGE and not DU["len"]
        if dump:
            from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
            R = {int(re.search(r"blocks\.(\d+)\.", n).group(1)): m for n, m in tm.model.named_modules() if isinstance(m, EmoRouterV2)}; assert len(R) == N_LAYERS - 1, len(R)
            for l, m in R.items(): m._du_layer = l; m._du_leader = l == min(R)
        for name, path in self.paths.items():
            toks = np.load(path)["tokens"][rank::world]; s = torch.zeros(2, dtype=torch.float64, device=dev)
            for i in range(0, math.ceil(8000 / world), self.batch_size):
                # every rank runs the same number of forwards (the global load-balancing counts are all-reduced): short ranks repeat a batch, unscored
                own = i < len(toks); b = {"input_ids": torch.from_numpy(toks[i if own else 0 : (i if own else 0) + self.batch_size].astype(np.int64)).to(dev)}
                DU["on"] = bool(dump and name == "val" and own and i < 400)
                with torch.no_grad():
                    labels = get_labels(b); ce = tm.eval_batch(b, labels=labels).ce_loss
                DU["on"] = False
                if own: m = labels.ne(-100); s += torch.stack([ce.double().view_as(labels)[m].sum(), m.double().sum()])
            if dump and name == "val":
                U = {l: torch.cat(v) for l, v in DU["rows"].items()}; n = torch.cat(DU["len"]); DU["rows"] = {}
                assert len(U) == N_LAYERS - 1 and all(u.shape == (len(n), NUM_EXPERTS) for u in U.values()), ({l: u.shape for l, u in U.items()}, n.shape)
                Path(DUMP_USAGE).mkdir(parents=True, exist_ok=True); torch.save({"usage": U, "len": n}, f"{DUMP_USAGE}/rank{rank}.pt")
                log.info(f"DUMP_USAGE: rank {rank} wrote {len(n)} documents ({int(n.sum())} tokens, median length {n.median().item():.0f}) x {len(U)} layers to {DUMP_USAGE}/rank{rank}.pt")
            if world > 1: dist.all_reduce(s)
            res[name] = (s[0] / s[1]).item(); res[name + "_tokens"] = int(s[1].item())
            self.trainer.record_metric(f"eval/heldout/{name} CE", res[name])
        if rank == 0:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True); Path(self.out_dir, f"step{self.step}.json").write_text(json.dumps(res))
            log.info(f"HELDOUT {json.dumps(res)}")
        torch.cuda.empty_cache()


@dataclass
class CheckSetup(Callback):
    """Refuse to train if one of the fixes of this recipe is not in effect."""
    def pre_train(self):
        tm = self.trainer.train_module; wd = {}; was = set()
        for g in tm.optim.param_groups:
            for n in g["named_params"]: wd[n] = g["weight_decay"]
            # A loaded checkpoint restores the optimizer's param groups, and with them the peak LR the scheduler scales ("initial_lr"): without this
            # line a run that loads a checkpoint keeps the LR of the run that wrote it, whatever OLMOE3_LR says.
            names = list(g["named_params"]); part = {"experts" if n.endswith(("routed_experts.w_up_gate", "routed_experts.w_down")) else "router" if n.endswith("routed_experts_router.weight") else "trunk" for n in names}
            mult = {LR_MULT[x] for x in part}
            assert len(mult) == 1, f"a param group mixes parts with different LR multipliers: {part}"
            f = tm.scheduler.initial_lr_field; was.add(g.get(f)); g[f] = LR * mult.pop()
        log.info(f"PEAK LR {LR:g} x {LR_MULT} (param groups had {sorted(was, key=str)}; now {[g[tm.scheduler.initial_lr_field] for g in tm.optim.param_groups]})")
        if GROUPS:
            from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
            G = json.loads(Path(GROUPS).read_text())["groups"]; k = len(next(iter(G.values()))); g = get_rank() * k // get_world_size(); n = 0
            for name, m in tm.model.named_modules():
                if isinstance(m, EmoRouterV2):
                    idx = G[re.search(r"blocks\.(\d+)\.", name).group(1)][g]; mask = torch.zeros(m.num_experts, dtype=torch.bool); mask[torch.tensor(idx)] = True
                    m._group_mask = mask.to(get_default_device()); m._group_size = len(idx); n += 1
                    # Local SGD counts expert load over the group's ranks, not all ranks. An expert of a cut layer gets tokens from its group only, so its
                    # mean count per rank is k times what it is over all ranks: the weight is divided by k to keep the balancing loss of plain OLMOE3_GROUPS
                    if LOCAL_SGD and len(idx) < m.num_experts: assert m.lb_loss_weight == LB_WEIGHT, m.lb_loss_weight; m.lb_loss_weight = LB_WEIGHT / k
            assert n == N_LAYERS - 1, f"{n} EMO routers got a group mask"
            assert not LOCAL_SGD or k == LOCAL_SGD[0], f"OLMOE3_GROUPS has {k} groups, OLMOE3_LOCAL_SGD {LOCAL_SGD[0]}"
            log.info(f"GROUPS: rank {get_rank()}/{get_world_size()} is group {g} of {k}; {n} routers masked to {len(idx)} experts each")
            if LSGD_REPART and "own" in LS:
                nm = lsgd_masks(tm); assert nm == len(LS["own"]), nm
                if get_rank() == 0: log.info(f"LOCAL_SGD: {nm} routers now carry the masks of deal {LS['rot']} instead of the partition file's")
        self.frozen = []
        if OWN:
            path, g = OWN.rsplit(":", 1); G = json.loads(Path(path).read_text())["groups"]
            for name, p in tm.model.named_parameters():
                m = re.search(r"blocks\.(\d+)\.", name)
                if m and name.endswith(("routed_experts.w_up_gate", "routed_experts.w_down", "routed_experts_router.weight")):
                    assert p.numel() % NUM_EXPERTS == 0 and (p.dim() == 1 or p.shape[0] == NUM_EXPERTS), (name, p.shape); keep = torch.ones(NUM_EXPERTS, dtype=torch.bool); keep[torch.tensor(G[m.group(1)][int(g)])] = False
                    idx = keep.nonzero().flatten().to(p.device); self.frozen.append((p, idx, p.detach().view(NUM_EXPERTS, -1)[idx].clone()))
            assert len(self.frozen) == 3 * (N_LAYERS - 1), len(self.frozen)
            log.info(f"OWN: group {g} of {path}: {len(self.frozen)} expert tensors, {len(idx)} of {NUM_EXPERTS} rows frozen in each")
        if LOCAL_SGD: lsgd_sync(tm, self.step, "at the start, where the groups must already be identical (all three numbers 0)")
        if DOCGROUPS:
            from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
            G = json.loads(Path(DOCGROUPS).read_text())["groups"]; R = {int(re.search(r"blocks\.(\d+)\.", name).group(1)): m for name, m in tm.model.named_modules() if isinstance(m, EmoRouterV2)}
            assert len(R) == N_LAYERS - 1, f"{len(R)} EMO routers"
            for L, m in R.items():
                M = torch.zeros(len(G[str(L)]), m.num_experts, dtype=torch.bool)
                for g, idx in enumerate(G[str(L)]): M[g, torch.tensor(idx)] = True
                assert (M.sum(0) == 1).all() and len(set(M.sum(1).tolist())) == 1, f"layer {L}: not a partition into equal groups"
                m._dg_masks = M.to(get_default_device()); m._dg_size = int(M[0].sum()); m._dg_leader = L == min(R)
            DG["n"] = torch.zeros(M.shape[0], device=get_default_device())
            log.info(f"DOCGROUPS: {len(R)} routers, {M.shape[0]} groups of {m._dg_size} experts, group chosen per document in block {min(R)}; at evaluation {'the same' if DOCGROUPS_EVAL else 'unrestricted'}")
        emb = [n for n in wd if n.endswith("embeddings.weight")]
        assert len(emb) == 1 and wd[emb[0]] == 0.0, f"embeddings are weight-decayed: {[(n, wd[n]) for n in emb]}"
        assert all(v == WEIGHT_DECAY for n, v in wd.items() if n not in emb), "unexpected weight decay group"
        p = dict(tm.model.named_parameters()); kda = [n for n in p if n.endswith(("A_log", "dt_bias"))]
        assert len(kda) == 2 * (N_LAYERS - len(FULL_ATTENTION_LAYERS)) and all(p[n].dtype == torch.float32 for n in kda), "KDA decay parameters are not FP32"
        log.info(f"SETUP OK: {emb[0]} wd 0, {len(wd) - 1} other tensors wd {WEIGHT_DECAY}, {len(kda)} KDA decay tensors FP32, start step {self.step}")

    def pre_optim_step(self):
        for p, idx, _ in self.frozen:
            if p.grad is not None: p.grad.view(NUM_EXPERTS, -1).index_fill_(0, idx, 0.0)

    def post_step(self):
        with torch.no_grad():
            for p, idx, snap in self.frozen: p.view(NUM_EXPERTS, -1).index_copy_(0, idx, snap)
        if DOCGROUPS and self.step % 500 == 0 and get_rank() == 0:
            n = DG["n"]; log.info(f"DOCGROUPS step {self.step}: token share per group on rank 0 over the last 500 steps {[round(v, 3) for v in (n / n.sum().clamp(min=1)).tolist()]}"); n.zero_()


def _rewarm(current: int) -> float: return min(1.0, max(0.0, (current - REWARM[1]) / REWARM[0]))


@dataclass
class RewarmWSD(WSD):
    def get_lr(self, initial_lr, current, t_max): return super().get_lr(initial_lr, current, t_max) * _rewarm(current)


@dataclass
class RewarmConstant(ConstantWithWarmup):
    def get_lr(self, initial_lr, current, t_max): return super().get_lr(initial_lr, current, t_max) * _rewarm(current)


RP = {"training": False, "mask": None}   # what the random-pool hook knows about the router that is running
DG = {"seg": None, "grp": None, "n": None}   # OLMOE3_DOCGROUPS: segment ids of the running forward pass, each token's group, tokens per group since the last log line


def install_random_pools(frac: float) -> None:
    """EMO "mix" pools, as in scripts/sparse_experts/olmoe3_275m.py: in training a Bernoulli(frac) subset of the documents gets a uniformly random pool
    of d experts (d drawn as always) instead of the d experts with the largest summed router score. EmoRouterV2.forward keeps each document's top-d of
    ops.doc_sum_scatter(scores, segment_ids); the router module gets its own view of ops whose doc_sum_scatter returns, for the chosen documents, the
    per-document sum of uniform noise (constant within a document, exchangeable over experts). Eval is unchanged."""
    import types
    import olmo_core.nn.moe.v2.emo_router as emo_router_mod
    import olmo_core.ops.moe as ops_mod
    from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
    assert not os.environ.get("OLMO_PROFILE_EMO_DOCUMENT_POOL"), "the profiled pool path bypasses doc_sum_scatter"
    state = RP; real = ops_mod.doc_sum_scatter

    def doc_sum_scatter(per_token: torch.Tensor, segment_ids: torch.Tensor) -> torch.Tensor:
        if not state["training"]: return real(per_token, segment_ids)
        coin = (torch.rand(segment_ids.shape, device=segment_ids.device) < frac).gather(1, segment_ids)   # one draw per document
        rnd = real(torch.rand_like(per_token), segment_ids)
        if state["mask"] is not None: rnd = rnd.masked_fill(~state["mask"], -1.0)   # OLMOE3_GROUPS: a random pool is drawn inside the group
        return torch.where(coin.unsqueeze(-1), rnd, real(per_token, segment_ids))

    view = types.SimpleNamespace(**{k: v for k, v in vars(ops_mod).items() if not k.startswith("__")}); view.doc_sum_scatter = doc_sum_scatter
    emo_router_mod.ops = view; orig = EmoRouterV2.forward

    def forward(self, *args, **kwargs):
        state["training"] = bool(self.training); state["mask"] = getattr(self, "_group_mask", None) if self.training else None
        try: return orig(self, *args, **kwargs)
        finally: state["training"] = False; state["mask"] = None

    EmoRouterV2.forward = forward


if EMO_RANDOM_FRAC: install_random_pools(EMO_RANDOM_FRAC)


def install_groups() -> None:
    """OLMOE3_GROUPS: the two router hooks; CheckSetup.pre_train gives every router its rank's mask."""
    from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
    logits0, sizes0 = EmoRouterV2.get_expert_logits, EmoRouterV2._pool_sizes

    def get_expert_logits(self, x):
        out = logits0(self, x); m = getattr(self, "_group_mask", None)
        return out if m is None or not self.training else out.masked_fill(~m, float("-inf"))

    def _pool_sizes(self, segment_ids):
        n = getattr(self, "_group_size", None)
        if n is None or not self.training: return sizes0(self, segment_ids)
        if GROUPS_FULLPOOL: return torch.full_like(segment_ids, n)   # every document's pool is its whole group: standard top-k routing inside the group
        return torch.randint(self.emo.min_document_expert_pool, n + 1, segment_ids.shape, device=segment_ids.device).gather(1, segment_ids)

    EmoRouterV2.get_expert_logits = get_expert_logits; EmoRouterV2._pool_sizes = _pool_sizes


if GROUPS:
    assert EMO, "OLMOE3_GROUPS needs EMO routing"
    install_groups()


def install_docgroups() -> None:
    """OLMOE3_DOCGROUPS: router hooks; CheckSetup.pre_train gives every router its layer's group masks. Must be installed after install_random_pools."""
    import olmo_core.ops.moe as ops_mod
    from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
    logits0, sizes0, forward0 = EmoRouterV2.get_expert_logits, EmoRouterV2._pool_sizes, EmoRouterV2.forward
    on = lambda self: getattr(self, "_dg_masks", None) is not None and (self.training or DOCGROUPS_EVAL)

    def get_expert_logits(self, x):
        out = logits0(self, x)
        if not on(self): return out
        M, seg = self._dg_masks, DG["seg"]
        if self._dg_leader:
            with torch.no_grad():
                doc = ops_mod.doc_sum_scatter(out.float().softmax(dim=-1), seg)                # each document's summed score per expert, at every token
                grp = (doc @ M.t().to(doc.dtype)).argmax(dim=-1)                                # the group holding the most of it
                if self.training and EMO_RANDOM_FRAC:
                    coin = (torch.rand(seg.shape, device=seg.device) < EMO_RANDOM_FRAC).gather(1, seg)
                    grp = torch.where(coin, torch.randint(M.shape[0], seg.shape, device=seg.device).gather(1, seg), grp)
                if self.training: DG["n"] = DG["n"] + torch.bincount(grp.flatten(), minlength=M.shape[0])
            DG["grp"] = grp
        mask = M[DG["grp"]]
        if self.training: RP["mask"] = mask                                                     # a random pool is drawn inside the document's group
        return out.masked_fill(~mask, float("-inf"))

    def _pool_sizes(self, segment_ids):
        if not on(self): return sizes0(self, segment_ids)
        if not self.training: return torch.full_like(segment_ids, min(self.emo.eval_pool_size(), self._dg_size))
        return torch.randint(self.emo.min_document_expert_pool, self._dg_size + 1, segment_ids.shape, device=segment_ids.device).gather(1, segment_ids)

    def forward(self, *args, **kwargs):
        DG["seg"] = kwargs["segment_ids"]
        return forward0(self, *args, **kwargs)

    EmoRouterV2.get_expert_logits = get_expert_logits; EmoRouterV2._pool_sizes = _pool_sizes; EmoRouterV2.forward = forward


if DOCGROUPS:
    assert EMO and not GROUPS, "OLMOE3_DOCGROUPS needs EMO routing and excludes OLMOE3_GROUPS"
    install_docgroups()


# OLMOE3_DUMP_USAGE=<dir>: during the held-out evaluation on the tuning set, every EMO router records, for each document of the first 400 sequences of
# this rank, the router probability summed over the document's tokens, per expert (and the document's length). One file per rank; read by
# split_tools.py partition --usage, which cuts the experts into groups that the same documents use. Meant for a run that only scores a checkpoint.
DUMP_USAGE = env("OLMOE3_DUMP_USAGE") or None
DU = {"on": False, "seg": None, "rows": {}, "len": []}


def install_dump_usage() -> None:
    import olmo_core.ops.moe as ops_mod
    from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
    logits0, forward0 = EmoRouterV2.get_expert_logits, EmoRouterV2.forward

    def forward(self, *args, **kwargs):
        DU["seg"] = kwargs.get("segment_ids")
        return forward0(self, *args, **kwargs)

    def get_expert_logits(self, x):
        out = logits0(self, x)
        if DU["on"] and not self.training:
            with torch.no_grad():
                seg = DU["seg"]; assert seg is not None and out.dim() == 3 and seg.shape == out.shape[:2], (None if seg is None else seg.shape, out.shape)
                first = torch.ones_like(seg, dtype=torch.bool); first[:, 1:] = seg[:, 1:] != seg[:, :-1]   # a document's first token carries the document's sum
                DU["rows"].setdefault(self._du_layer, []).append(ops_mod.doc_sum_scatter(out.float().softmax(dim=-1), seg)[first].half().cpu())
                if self._du_leader: DU["len"].append(ops_mod.doc_sum_scatter(torch.ones_like(out[..., :1], dtype=torch.float32), seg)[first].flatten().cpu())
        return out

    EmoRouterV2.get_expert_logits = get_expert_logits; EmoRouterV2.forward = forward


if DUMP_USAGE:
    assert EMO and not GROUPS and not DOCGROUPS, "OLMOE3_DUMP_USAGE wants the plain EMO model"
    install_dump_usage()


# OLMOE3_LOCAL_SGD: this rank's process groups and place in them, the row weights of the expert tensors that are copied from their owners ("rows", set
# by lsgd_setup), whether an optimizer step ran since the last sync, and the number of syncs so far
LS = {"dirty": True, "syncs": 0}
EXPERT_TENSORS = ("routed_experts.w_up_gate", "routed_experts.w_down", "routed_experts_router.weight")


def install_local_sgd() -> None:
    """OLMOE3_LOCAL_SGD. OLMoDDPOptimizer SHARDS its state over the data-parallel mesh: each rank holds and updates 1/ranks of every FP32 weight tensor and
    of both Adam moments, and after each step the BF16 model weights of all ranks are all-gathered from those slices. Reducing the gradients per group
    is therefore not enough (the all-gather would hand every rank the same weights again, each slice trained by one group): every group needs a mesh of
    its own. After the library has built its meshes, the "dp" mesh becomes the group's, and with it the process group of the gradient all-reduce
    (MultiGroupDistributedDataParallel), of the load-balancing counts (apply_dp takes it from the mesh) and of the optimizer (slices, all-gather, the
    gradient norm of the clipping and of the skip-step rule). The data loader and the trainer keep the world group through dp_process_group, so the data
    order and every rank's share of a batch are unchanged; the logged CE and the loss of the skip-step rule stay the mean over all ranks."""
    from torch.distributed.device_mesh import DeviceMesh
    from olmo_core.train.train_module.transformer.ddp_train_module import OLMoDDPTrainModule
    K, H = LOCAL_SGD; build0, step0, save0 = OLMoDDPTrainModule._build_world_mesh, OLMoDDPTrainModule.optim_step, OLMoDDPTrainModule.save_state_dict_direct

    def _build_world_mesh(self, *args, **kwargs):
        build0(self, *args, **kwargs)
        W, r = get_world_size(), get_rank(); n = W // K
        assert W % K == 0, f"OLMOE3_LOCAL_SGD: {W} ranks do not split into {K} groups"
        assert self.moe_mesh is None and tuple(self.dense_mesh.mesh_dim_names) == ("dp",) and self.dense_mesh.size(0) == W, "local SGD needs plain data parallelism (no EP/PP/CP)"
        to = timedelta(seconds=PG_TIMEOUT)   # every rank creates every group, in the same order; a rank outside a group gets a placeholder back
        sub = [dist.new_group(ranks=list(range(g * n, (g + 1) * n)), timeout=to, group_desc=f"lsgd_group{g}") for g in range(K)]   # the K models
        cross = [dist.new_group(ranks=list(range(c, W, n)), timeout=to, group_desc=f"lsgd_cross{c}") for c in range(n)]           # the K holders of slice c
        LS.update(world=self.dp_group, sub=sub[r // n], cross=cross[r % n], g=r // n, c=r % n)
        self.dense_mesh = DeviceMesh.from_group(LS["sub"], self.dense_mesh.device_type, mesh_dim_names=("dp",))
        self.world_mesh["dense"] = self.dense_mesh; self.dp_group = self.dense_dp_cp_group = LS["sub"]   # dp_group is what the optimizer is built with

    def optim_step(self):
        step0(self); LS["dirty"] = True; s = self.trainer.global_step
        if s % H == 0 or s == STEPS: lsgd_sync(self, s, f"every {H} steps")

    def save_state_dict_direct(self, *args, **kwargs):
        lsgd_sync(self, self.trainer.global_step, "before a checkpoint")   # a checkpoint holds one model: the groups' duplicate slices are deduplicated by the writer
        return save0(self, *args, **kwargs)

    OLMoDDPTrainModule._build_world_mesh, OLMoDDPTrainModule.optim_step, OLMoDDPTrainModule.save_state_dict_direct = _build_world_mesh, optim_step, save_state_dict_direct
    OLMoDDPTrainModule.dp_process_group = property(lambda self: LS.get("world", self.dp_group))


def lsgd_setup(tm) -> None:
    """Check that the group really is this rank's whole data-parallel world, and find the expert rows that are copied instead of averaged."""
    K, H = LOCAL_SGD; optim = tm.optim; n = get_world_size() // K; g, c = LS["g"], LS["c"]; rows = {}; navg = nshard = 0; sub = LS["sub"].group_name
    G = json.loads(Path(GROUPS).read_text())["groups"] if GROUPS else {}
    assert optim.should_maintain_fp32_main_param and optim.moe_mesh is None, "expected BF16 weights with FP32 optimizer copies and no expert parallelism"
    assert optim.dp_mesh.size(0) == n and optim.dp_mesh.get_coordinate()[0] == c and optim._dp_group.group_name == sub, "the optimizer is not on this rank's group"
    assert all(x.process_group.group_name == sub and x.world_size == n for x in optim._flat_model_sync_groups.values()), "the weight all-gather is not on this rank's group"
    assert all(b.process_group.group_name == sub for part in tm.model_parts for b in part._grad_buckets), "the gradient all-reduce is not on this rank's group"
    lb = [m.lb_process_group.group_name == sub for m in tm.model.modules() if getattr(m, "global_load_balancing", False)]
    assert all(lb), "the load-balancing counts are not on this rank's group"
    for grp in optim.param_groups:
        assert grp["pg"] == "dp", grp["pg"]
        for name, p in grp["named_params"].items():
            st = [optim.states[f"{name}.{s}"] for s in ("main", "exp_avg", "exp_avg_sq")]; sharded = st[0].placements[0].is_shard(); nshard += sharded
            assert all(x.placements[0].is_shard() == sharded and x.to_local().dim() == 1 and x.to_local().numel() == (p.numel() // n if sharded else p.numel()) for x in st), name
            m = re.search(r"blocks\.(\d+)\.", name); L = G.get(m.group(1)) if m and name.endswith(EXPERT_TENSORS) else None
            if L is None: navg += 1; continue
            E = 1 + max(max(x) for x in L); own = torch.zeros(len(L), E)
            for j, idx in enumerate(L): own[j, torch.tensor(idx)] = 1.0
            assert len(L) == K and p.numel() % E == 0, (name, len(L), E, p.shape)
            if bool((own.sum(0) == K).all()): navg += 1; continue                       # a whole layer: every group trains every expert
            cnt = own.sum(0); assert bool(((cnt == 1) | (cnt == K)).all()), f"{name}: an expert is held by some groups but not by one or all"
            # slice c of a flat expert-major tensor is rows c*E/n .. (c+1)*E/n; this rank contributes its rows with weight 1 if its group owns them, else 0
            assert not sharded or E % n == 0, f"{name}: {E} expert rows do not split into {n} slices"
            # an expert of one group: weight 1 from its owner, 0 from the others (the sum is the owner's row); an expert that all groups hold: 1/K (the mean)
            sl = slice(c * (E // n), (c + 1) * (E // n)) if sharded else slice(None)
            rows[name] = (own[g] / cnt)[sl].to(optim.device); LS.setdefault("owned", {})[name] = (cnt == 1)[sl].to(optim.device)
            assert E % K == 0; LS.setdefault("cut", {})[name] = (m.group(1), sharded); LS.setdefault("cut_layers", {})[m.group(1)] = E
    assert len(rows) == 3 * sum(len(L[0]) < 1 + max(max(x) for x in L) for L in G.values()), f"{len(rows)} expert tensors are copied from owners"
    LS["rows"] = rows
    if get_rank() == 0:
        log.info(f"LOCAL_SGD: {K} groups of {n} ranks, parameters and Adam moments averaged every {H} steps; {navg} tensors averaged, {len(rows)} expert tensors copied "
                 f"row-wise from owners; {nshard} of {navg + len(rows)} tensors are sliced over the group's {n} ranks; {len(lb)} routers count load over the group")


LSGD_MOM = [float(v) for v in env("OLMOE3_LSGD_MOM", "").split(",") if v]   # "beta,alpha": slow momentum applied to the synced weights (in memory only: a restarted job starts it from zero)
LSGD_OWNED = float(env("OLMOE3_LSGD_OWNED", "-1"))   # >= 0 (needs OLMOE3_LSGD_MOM): owner-copied expert rows skip the momentum and move by this fraction of the owner's change
if LSGD_OWNED >= 0 and not LSGD_MOM: raise SystemExit("OLMOE3_LSGD_OWNED needs OLMOE3_LSGD_MOM")
if LSGD_MOM and (len(LSGD_MOM) != 2 or not LOCAL_SGD): raise SystemExit("OLMOE3_LSGD_MOM is beta,alpha and needs OLMOE3_LOCAL_SGD")


# R > 0: every R x H steps (at a sync, when the K groups hold the same weights and Adam moments) the experts of every cut layer are dealt anew at random
# to the K groups, so no fixed set of experts trains together for long and the merged model is not K redundant sub-models. The deal is a function of
# the step alone (a restarted job gets the same one); the partition file then only says WHICH layers are cut.
LSGD_REPART = int(env("OLMOE3_LSGD_REPART", "0"))
if LSGD_REPART and not (LOCAL_SGD and GROUPS): raise SystemExit("OLMOE3_LSGD_REPART needs OLMOE3_LOCAL_SGD and OLMOE3_GROUPS")


def lsgd_masks(tm) -> int:
    """Give the routers of the cut layers the masks of the deal in force. Also called by CheckSetup.pre_train right after it has set the masks of the
    partition file (the first sync, before the evaluation at the start, runs earlier than that)."""
    from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
    own = LS["own"]; nm = 0
    for name, m in tm.model.named_modules():
        layer = re.search(r"blocks\.(\d+)\.", name)
        if isinstance(m, EmoRouterV2) and layer and layer.group(1) in own and hasattr(m, "_group_size"):
            o = own[layer.group(1)]; assert int(o.sum()) == m._group_size, (name, int(o.sum()), m._group_size); m._group_mask = o.bool().to(m._group_mask.device); nm += 1
    assert nm in (0, len(own)), f"{nm} routers re-masked, {len(own)} cut layers"
    return nm


@torch.no_grad()
def lsgd_repartition(tm, step: int) -> None:
    from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
    K, H = LOCAL_SGD; rot = step // (H * LSGD_REPART)
    if LS.get("rot") == rot: return
    assert all(bool(o.all()) for o in LS.get("owned", {}).values()), "OLMOE3_LSGD_REPART with a layer that has shared experts"
    LS["rot"] = rot; n = get_world_size() // K; g, c = LS["g"], LS["c"]; dev = tm.optim.device; own = {}; nm = 0
    for layer, E in sorted(LS.get("cut_layers", {}).items()):
        gen = torch.Generator().manual_seed(1_000_003 * rot + 97 * int(layer) + 12345); o = torch.zeros(E)
        o[torch.randperm(E, generator=gen)[g * (E // K):(g + 1) * (E // K)]] = 1.0; own[layer] = o
    for name, (layer, sharded) in LS.get("cut", {}).items():
        o = own[layer]; E = len(o); LS["rows"][name] = (o[c * (E // n):(c + 1) * (E // n)] if sharded else o).to(dev)
    LS["own"] = own; nm = lsgd_masks(tm)
    chk = torch.cat([w for _, w in sorted(LS["rows"].items())]); tot = chk.clone(); dist.all_reduce(tot, group=LS["cross"])
    assert bool((tot == 1).all()), "after the new deal an expert row is not owned by exactly one group"
    if get_rank() == 0 and LS.setdefault("nrot", 0) < 4:
        LS["nrot"] += 1; log.info(f"LOCAL_SGD new deal {rot} at step {step}: {len(own)} cut layers, {nm} routers re-masked, {len(own) * 3} expert tensors; group 0 owns "
                                  f"{sorted(own[min(own, key=int)].nonzero().flatten().tolist())[:6]}... in block {min(own, key=int)}")


@torch.no_grad()
def lsgd_sync(tm, step: int, why: str) -> None:
    """Make the K groups one model again, if a step ran since the last time: FP32 weights and Adam moments become the mean over the groups (owned expert
    rows: the owner's), step counters the largest, and each group re-gathers its BF16 model weights. Slice c of group g lives on rank g*n + c, so the K
    holders of a slice reduce among themselves (LS["cross"]); nothing is gathered on one rank. The first syncs report how far apart the groups were."""
    if not LS["dirty"]: return
    if "rows" not in LS: lsgd_setup(tm)
    if LSGD_REPART and "rot" not in LS: lsgd_repartition(tm, step)   # the deal in force at this step, before the first sync copies rows from owners
    K = LOCAL_SGD[0]; optim = tm.optim; S = optim.states; names = [n for g in optim.param_groups for n in g["named_params"]]
    LS["dirty"] = False; LS["syncs"] += 1; show = LS["syncs"] <= 6; far = torch.zeros(3, device=optim.device); items = []; size = 0

    def flush():   # one all-reduce for many tensors: each rank sends weight x its slice, the sum is the new slice
        if not items: return
        buf = torch.cat([t.view(-1) / K if w is None else (t.view(len(w), -1) * w[:, None]).view(-1) for t, w, _, _ in items]); dist.all_reduce(buf, group=LS["cross"]); o = 0
        for t, w, is_weight, name in items:
            new = buf[o:o + t.numel()]; o += t.numel()
            if show and is_weight: i = 0 if w is None else 1; far[i] = torch.maximum(far[i], (new - t.view(-1)).abs().max())
            if LSGD_MOM and is_weight:   # slow momentum over syncs (SlowMo): u = beta * u + (previous synced weights - new mean); weights = previous - alpha * u
                slow = LS.setdefault("slow", {})
                if name not in slow: slow[name] = [new.clone(), torch.zeros_like(new)]   # first sync: nothing to compare with yet
                elif w is not None and LSGD_OWNED >= 0:   # experts trained by one group only: no momentum, the owner's change since the last sync scaled by LSGD_OWNED
                    prev, u = slow[name]; ow = LS["owned"][name]
                    if bool(ow.all()): new = prev + LSGD_OWNED * (new - prev)
                    else:   # a layer with owned AND shared experts: the shared rows are averaged weights and take the momentum like any other
                        ow = ow[:, None].expand(len(ow), new.numel() // len(ow)).reshape(-1); u.mul_(LSGD_MOM[0]).add_(prev - new).masked_fill_(ow, 0.0)
                        new = torch.where(ow, prev + LSGD_OWNED * (new - prev), prev - LSGD_MOM[1] * u)
                    prev.copy_(new)
                else:
                    prev, u = slow[name]; u.mul_(LSGD_MOM[0]).add_(prev - new); new = prev - LSGD_MOM[1] * u; prev.copy_(new)
            t.copy_(new.view_as(t))
        items.clear()

    for name in names:
        for suffix in ("main", "exp_avg", "exp_avg_sq"):
            t = S[f"{name}.{suffix}"].to_local(); items.append((t, LS["rows"].get(name), suffix == "main", name)); size += t.numel()
            if size >= 1 << 26: flush(); size = 0
    flush()
    # a group skips a step when ITS gradient norm is an outlier (the loss of that rule is the mean over all ranks), so the counters can differ by the skips
    steps = [S[f"{name}.step"].to_local() for name in names]; mine = torch.stack(steps); top = mine.clone(); dist.all_reduce(top, op=dist.ReduceOp.MAX, group=LS["cross"])
    for t, v in zip(steps, top): t.copy_(v)
    optim._copy_main_params_to_model_params()   # the group's all-gather of the new slices into every rank's BF16 weights, as after an optimizer step
    if LSGD_REPART: lsgd_repartition(tm, step)
    if show:
        far[2] = (top - mine).abs().max(); dist.all_reduce(far, op=dist.ReduceOp.MAX)
        if get_rank() == 0:
            log.info(f"LOCAL_SGD sync {LS['syncs']} at step {step} ({why}): largest change of a weight on any rank: averaged {far[0].item():.3e}, "
                     f"copied from the owner group {far[1].item():.3e}; largest gap between Adam step counters {far[2].item():g}")


if LOCAL_SGD: install_local_sgd()


def norm() -> LayerNormConfig: return LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=DType.float32)


def kda() -> KimiDeltaAttentionConfig:
    return KimiDeltaAttentionConfig(n_heads=N_HEADS, n_v_heads=N_HEADS, head_dim=HEAD_DIM, expand_v=2.0, allow_neg_eigval=True, conv_size=4, conv_bias=False,
                                    norm_eps=1e-5, use_experimental_kernels=False, dtype=DType.float32)


def full_attention() -> AttentionConfig:
    return AttentionConfig(name=AttentionType.default, n_heads=N_HEADS, n_kv_heads=N_KV_HEADS, head_dim=HEAD_DIM, bias=False,
                           gate=GateConfig(granularity=GateGranularity.elementwise, full_precision=True), rope=None, qk_norm=norm(),
                           backend=AttentionBackendName(env("OLMOE3_ATTN_BACKEND", "flash_2")), scalable_softmax=True, dtype=DType.float32,
                           use_head_qk_norm=True, qk_norm_per_head_gains=True)


def shared(hidden: int) -> SharedExpertsConfig: return SharedExpertsConfig(d_model=D_MODEL, hidden_size=hidden, num_experts=1, bias=False, dtype=DType.float32)


BLOCK = dict(name=TransformerBlockType.moe_fused_v2, use_peri_norm=True, use_pre_norm=False, checkpoint_attn=False, checkpoint_permute_moe_unpermute=False,
             checkpoint_second_unpermute=False)


def moe_block(mixer, n: int = NUM_EXPERTS) -> OLMoDDPTransformerBlockConfig:
    fp8 = lambda: MoERowwiseFP8Config(enabled=False, fused_autograd_recompute_swiglu=False)
    emo = EmoRouterConfig(eos_token_id=EOS, min_document_expert_pool=TOP_K, max_document_expert_pool=n, eval_document_expert_pool=n) if EMO else None
    return OLMoDDPTransformerBlockConfig(
        **BLOCK, sequence_mixer=mixer, layer_norm=norm(), shared_experts=shared(D_MODEL),
        routed_experts=RoutedExpertsConfig(d_model=LATENT, hidden_size=D_MODEL, num_experts=n, bias=False, dtype=DType.float32, rowwise_fp8=fp8()),
        routed_experts_router=MoERouterConfigV2(
            d_model=D_MODEL, num_experts=n, top_k=TOP_K, bias=False, normalize_expert_weights=1.0, gating_function=MoERouterGatingFunction.softmax,
            dtype=DType.float32, lb_loss_weight=LB_WEIGHT, lb_loss_granularity=MoELoadBalancingLossGranularity.local_batch, global_load_balancing=True,
            z_loss_weight=1e-5, restore_weight_scale=True, use_recompute_fp32_cast=False, emo=emo),
        latent_moe=LatentMoEConfig(latent_dim=LATENT, up_proj_input_norm_enabled=False),
        ep=ExpertParallelConfig(path=ExpertParallelPath.rowwise_nvshmem), rowwise_fp8=fp8())


def build_model(common: CommonComponents) -> OLMoDDPModelConfig:
    assert common.tokenizer.padded_vocab_size() == VOCAB_SIZE
    model = OLMoDDPModelConfig(
        name=TransformerType.moe_fused_v2, d_model=D_MODEL, vocab_size=VOCAB_SIZE, n_layers=N_LAYERS, block=moe_block(kda()),
        block_overrides={0: OLMoDDPTransformerBlockConfig(**BLOCK, sequence_mixer=kda(), layer_norm=norm(), shared_experts=shared(8 * D_MODEL)),
                         **{i: moe_block(full_attention() if i in FULL_ATTENTION_LAYERS else kda(), 512 if i in WHOLE_LAYERS else NUM_EXPERTS)
                            for i in {*FULL_ATTENTION_LAYERS, *WHOLE_LAYERS}}},
        lm_head=LMHeadConfig(layer_norm=norm(), bias=False, dtype=DType.float32), embedding_norm=norm(), dtype=DType.float32, init_method="normal",
        init_seed=INIT_SEED, init_std=INIT_STD, embed_scale=math.sqrt(D_MODEL), tie_word_embeddings=False, two_batch_overlap=False,
        recompute_all_blocks_by_chunk=False, recompute_each_block=False)
    assert all(1 <= i < N_LAYERS for i in WHOLE_LAYERS), WHOLE_LAYERS
    model.validate()
    got = (model.num_active_params, model.num_active_non_embedding_params, model.num_params)
    if NUM_EXPERTS == 512 and got != EXPECTED_PARAMS: raise SystemExit(f"parameter counts {got} != the ladder's {EXPECTED_PARAMS}")
    return model


def build_common(cli_context, **kw) -> CommonComponents:
    return CommonComponents(run_name=cli_context.run_name, root_dir="/weka/oe-training-default/ai2-llm", work_dir=WORK_DIR, save_folder=f"{SAVE_ROOT}/{cli_context.run_name}", launch=None,
                            tokenizer=kw["tokenizer"], max_sequence_length=kw["max_sequence_length"], global_batch_size=kw["global_batch_size"])


def build_data(common: CommonComponents) -> DataComponents:
    return DataComponents(
        dataset=NumpyFSLDatasetConfig.from_data_mix(
            Dolma3p5.full, tokenizer=common.tokenizer, mix_base_dir=DATA_ROOT, work_dir=common.work_dir, sequence_length=SEQ_LEN, max_target_sequence_length=SEQ_LEN,
            generate_doc_lengths=False, instance_filter_config=InstanceFilterConfig(repetition_max_period=13, repetition_min_period=1, repetition_max_count=32)),
        data_loader=NumpyDataLoaderConfig(global_batch_size=BATCH, seed=LOADER_SEED, num_workers=8, prefetch_factor=8, num_threads=4))


def build_train_module(common: CommonComponents) -> OLMoDDPTrainModuleConfig:
    return OLMoDDPTrainModuleConfig(
        rank_microbatch_size=RANK_MB * SEQ_LEN, max_sequence_length=SEQ_LEN,
        optim=OLMoDDPOptimizerConfig(
            lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95),
            group_overrides=[OptimGroupOverride(params=["*embeddings.weight"], opts={"weight_decay": 0.0}),
                             OptimGroupOverride(params=["*routed_experts.w_up_gate", "*routed_experts.w_down"], opts={}),
                             *([OptimGroupOverride(params=["*routed_experts_router.weight"], opts={})] if LR_MULT["router"] != LR_MULT["trunk"] else [])],
            compile=True, dtype=DType.float32, sigma_factor=6, max_grad_norm=1.0, use_distributed=True),
        scheduler=(RewarmWSD if REWARM else WSD)(warmup=WARMUP, decay=DECAY, decay_fraction=None) if DECAY else (RewarmConstant if REWARM else ConstantWithWarmup)(warmup=WARMUP),
        compile_model=True, dp_config=TransformerDataParallelConfig(name=DataParallelType.ddp, reduce_grads_in_fp32=True, accumulate_grads_in_fp32=True),
        z_loss_multiplier=1e-5, max_grad_norm=1.0)


def build_trainer(common: CommonComponents) -> TrainerConfig:
    tags = ["pretraining", "paper_ready", "tiny275m", ("emo" + (f"_mix{round(100 * EMO_RANDOM_FRAC)}" if EMO_RANDOM_FRAC else "")) if EMO else "std", f"experts{NUM_EXPERTS}", "decay" if DECAY else "trunk", f"lr{LR:g}", *[t for t in env("OLMOE3_WANDB_TAGS", "").split(",") if t]]
    t = TrainerConfig(
        load_strategy=LoadStrategy.always if LOAD_PATH else LoadStrategy.if_available, load_path=LOAD_PATH, save_folder=common.save_folder, work_dir=common.work_dir,
        save_overwrite=False, checkpointer=CheckpointerConfig(save_thread_count=3, load_thread_count=8, throttle_uploads=True), metrics_collect_interval=10,
        cancel_check_interval=1000, async_bookkeeping=False, max_duration=Duration.steps(STEPS), hard_stop=Duration.steps(HARD_STOP) if HARD_STOP else None)
    return (
        t.with_callback("checkpointer", TrainCheckpointer(
            save_interval=None, ephemeral_save_interval=int(env("OLMOE3_EPHEMERAL", "1000")), fixed_steps=FIXED_STEPS or None, max_checkpoints=None, save_async=False,
            pre_train_checkpoint=False, remove=CheckpointRemovalStrategy.ephemeral_only, keep_final=KEEP_FINAL))
        .with_callback("heldout", HeldoutCE(paths=HELDOUT, out_dir=f"{common.save_folder}/heldout", steps=sorted({*FIXED_STEPS, *EVAL_STEPS}), on_start=LOAD_PATH is not None, batch_size=min(4, RANK_MB)))
        .with_callback("check_setup", CheckSetup())
        .with_callback("speed_monitor", SpeedMonitorCallback())
        .with_callback("beaker", BeakerCallback())
        .with_callback("wandb", WandBCallback(name=common.run_name, group=common.run_name, project="emo-extension", entity="ryanyxw", cancel_check_interval=1000, enabled=True, tags=tags)))


@dataclass
class TrainCheckpointer(CheckpointerCallback):
    """keep_final=False: do not write the last step (40 GB) of a run that only reports a score."""
    keep_final: bool = True

    def post_train(self):
        if self.keep_final: return super().post_train()
        self._await_last_checkpoint()


if __name__ == "__main__":
    if len(sys.argv) < 4: raise SystemExit(__doc__)
    print(f"[tiny275m] lr={LR:g} steps={STEPS:,} ({STEPS * BATCH:,} tokens) decay_steps={DECAY} load={LOAD_PATH} emo={EMO} random_pools={EMO_RANDOM_FRAC} experts={NUM_EXPERTS} whole_layers={WHOLE_LAYERS} lb={LB_WEIGHT} wd={WEIGHT_DECAY} "
          f"nodes={NODES} gpus={GPUS} rank_mb={RANK_MB} fixed={FIXED_STEPS} local_sgd={LOCAL_SGD}", flush=True)
    main(config_builder=partial(build_config, global_batch_size=BATCH, max_sequence_length=SEQ_LEN, num_nodes=NODES, common_config_builder=build_common, data_config_builder=build_data,
                                model_config_builder=build_model, train_module_config_builder=build_train_module, trainer_config_builder=build_trainer, include_default_evals=False, num_execution_units=1, process_group_timeout_seconds=PG_TIMEOUT))
