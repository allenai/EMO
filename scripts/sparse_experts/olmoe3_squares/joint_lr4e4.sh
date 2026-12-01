#!/usr/bin/env bash
# Joint control at LR 4e-4 (user request 2026-12-01): olmoe3_275m_mix20_lr4e-4_130b, the mixed-pool EMO 512e model continued jointly from its
# 10B checkpoint at a constant LR 4e-4 to 130B (config: model_scripts/olmoe3_275m_mix20_lr4e-4_130b_baseline.sh). This driver
#   - submits the 4-node job by re-creating the spec of an earlier 4-node joint job (REF) with the run name, LR, checkpoint list, load path and
#     GIT_REF replaced (the Python launcher needs a logged-in gh CLI, which this host does not have), and re-submits it whenever it has ended
#     before the final checkpoint (8 h multi-node cut, preemption): the trainer resumes from the run folder's latest checkpoint;
#   - scores every matched checkpoint on the 300B held-out sample and the ppl sets (8-GPU batch jobs);
#   - keeps the 30B and 130B checkpoints, deletes the other matched ones once everything is scored.
#   bash scripts/sparse_experts/olmoe3_squares/joint_lr4e4.sh      (idempotent; detach; commit + push first)
set -u; cd "$(git rev-parse --show-toplevel)"; export PATH=/root/.conda/envs/emo/bin:$PATH
S=sparse_experts; W=/weka/oe-training-default/ryanwang/EMO/sparse_experts; RUN=olmoe3_275m_mix20_lr4e-4_130b; REF=01M832A0A4QF5VQYPG5T8QAJEE
STEPS="30000 38148 57221 76295 95368 114442 116479 133513 152589 171661 190737 209809 228881 247956"; KEEPS="57221 247956"; FINAL=247956
HR=runs_heldout300b_mix20lr4e-4; H=$S/olmoe3_routing/$HR; SQN=olmoe3_squares_mix20rand8; LOG=$S/$SQN/logs; URLF=$S/olmoe3_routing/baseline_keeper/mix20_lr4e-4_130b.url
SP=/tmp/claude-0/-root-EMO/c7db74f2-bbe3-4a2c-9d37-93c64250d7c6/scratchpad; mkdir -p $SP $H $LOG
say() { echo "$(date -u +%m-%d\ %H:%M) [joint4e-4] $*"; }
ended() { beaker experiment get "$1" --format json 2>/dev/null | python3 -c "import json,sys; js=json.load(sys.stdin)[0]['jobs']; sys.exit(0 if js and all('exited' in j['status'] or 'canceled' in j['status'] for j in js) else 1)"; }
submit() { local head r id; head=$(git rev-parse HEAD); [ "$(git ls-remote origin refs/heads/ryanyxw/emo_extend | cut -c1-40)" = "$head" ] || { say "HEAD is not pushed"; return 1; }
  beaker experiment spec $REF --format json > $SP/joint4e4_ref.json 2>/dev/null || return 1
  python3 - "$head" <<'PY' || return 1
import json, sys
SP = "/tmp/claude-0/-root-EMO/c7db74f2-bbe3-4a2c-9d37-93c64250d7c6/scratchpad"; s = open(f"{SP}/joint4e4_ref.json").read(); d = json.loads(s[s.index("{"):]); t = d["tasks"][0]
assert all({k: v for k, v in x.items() if k != "name"} == {k: v for k, v in t.items() if k != "name"} for x in d["tasks"]), "replica tasks differ"
n = len(d["tasks"]); t["name"] = "train"; t["replicas"] = n; t["leaderSelection"] = True; t["context"]["minRuntime"] = "8h"; t["synchronizedStartTimeout"] = "90m"
a = [str(x) for x in t["arguments"]]; i = a.index("train"); a[i + 1] = "olmoe3_275m_mix20_lr4e-4_130b"
a = [("--trainer.load_path=/weka/oe-training-default/ryanwang/EMO/debug_validation/olmoe3_275m_emo_mix20_10b/step19074" if x.startswith("--trainer.load_path=") else x) for x in a]; t["arguments"] = a
new = {"GIT_REF": sys.argv[1], "OLMOE3_LR": "4e-4", "OLMOE3_TOKENS": "130000355328", "OLMOE3_EMO_POOL_SELECT": "mix:0.2", "OLMOE3_WANDB_TAGS": "130b,joint_lr4e-4,pool_select_mix0.2",
       "OLMOE3_FIXED_STEPS": "30000,38148,57221,76295,95368,114442,116479,133513,152589,171661,190737,209809,228881,247956"}
for e in t["envVars"]:
    if e["name"] in new: e["value"] = new.pop(e["name"])
t["envVars"] += [{"name": k, "value": v} for k, v in new.items()]
d["tasks"] = [t]; d["description"] = "olmoe3_275m_mix20_lr4e-4_130b (joint control at LR 4e-4; spec re-created)"; json.dump(d, open(f"{SP}/joint4e4_spec.json", "w"))
PY
  r=$(beaker experiment create $SP/joint4e4_spec.json --name "$RUN-train-$(date +%m%d%H%M%S)" --workspace ai2/flex2 2>&1 | sed 's/\x1b\[[0-9;]*m//g'); id=$(echo "$r" | grep -oE '01[A-Z0-9]{24}' | head -1)
  [ -n "$id" ] && { echo "beaker.org/ex/$id" >> $URLF; say "submitted beaker.org/ex/$id (launch $(wc -l < $URLF); latest checkpoint $(ls $S/$RUN 2>/dev/null | grep -E '^step[0-9]+$' | sed 's/step//' | sort -n | tail -1))"; } || { say "SUBMIT FAILED: $(echo "$r" | tail -n 1 | cut -c1-200)"; return 1; }; }
keep_alive() { [ -f $S/$RUN/step$FINAL/train/rank0.pt ] && return 0; local e; e=$(tail -n 1 $URLF 2>/dev/null | grep -o '01[A-Z0-9]\{20,\}')
  if [ -z "$e" ] || ended $e; then [ "$(cat $URLF 2>/dev/null | wc -l)" -ge 15 ] && { say "ABORT: 15 launches"; exit 1; }
    # 2026-12-01: the shared filesystem filled up and the job died on a checkpoint write (ENOSPC): do not burn launches while it is full
    if [ "$(df --output=avail -BG /root | tail -n 1 | tr -dc 0-9)" -lt 500 ]; then [ "${fullsaid:-}" = 1 ] || say "less than 500 GB free on the shared filesystem: not re-submitting until space returns"; fullsaid=1; return 0; fi; fullsaid=0
    rm -rf $S/$RUN/*-tmp 2>/dev/null; submit; fi; }
have() { [ -s "$H/$1/none/meta.json" ] || [ -f "$H/$1/none/rank0/DONE" ]; }
evals() { local e st tries u; CF=$LOG/evals_joint4e4_cur.txt
  e=$(tail -n 1 $LOG/evals_joint4e4.launched 2>/dev/null | grep -o '01[A-Z0-9]\{20,\}' | head -1); if [ -n "$e" ] && ! ended $e; then return 0; fi
  : > $CF; for st in $STEPS; do [ -f $S/$RUN/step$st/train/rank0.pt ] || continue
    have baseline_step$st || echo "python scripts/sparse_experts/olmoe3_routing/extract_routing.py --checkpoint $W/$RUN/step$st --instances $W/olmoe3_routing/sample_8k_300b.npz --out-dir $W/olmoe3_routing/$HR/baseline_step$st/none/rank0 --restrict none --batch-size 8 --log-every 100" >> $CF
    [ -f $S/$SQN/ppl_validation/$RUN/step$st.json ] || echo "python scripts/debug_validation/eval_ppl_validation.py --checkpoints $W/$RUN/step$st --out-dir $W/$SQN/ppl_validation --batch-size 8" >> $CF; done
  [ -s $CF ] || return 0; tries=$(cat $LOG/evals_joint4e4.launched 2>/dev/null | wc -l); [ $tries -ge 40 ] && return 0; cp $CF $LOG/evals_joint4e4_try$tries.txt
  u=$(python3 scripts/sparse_experts/olmoe3_beaker_cmd_cli.py --name "joint4e4-evals-$(date +%m%d%H%M%S)" --gpus 8 -- bash scripts/sparse_experts/olmoe3_squares/eval_batch_8gpu.sh $W/$SQN/logs/evals_joint4e4_try$tries.txt 2>&1 | tail -n 1)
  say "evals ($(wc -l < $CF) commands): $u"; echo "$u" | grep -q beaker.org && echo "$u" >> $LOG/evals_joint4e4.launched; }
ce() { python -c "import json, os; d = '$H/baseline_step$1/none/'; f = d + 'meta.json' if os.path.exists(d + 'meta.json') else d + 'rank0/meta.json'; print(round(json.load(open(f))['mean_ce'], 4))" 2>/dev/null; }
scored() { have baseline_step$1 && [ -f $S/$SQN/ppl_validation/$RUN/step$1.json ]; }
while true; do keep_alive; evals; ok=1
  for st in $STEPS; do if scored $st; then [ -f $LOG/joint4e4_$st.done ] || { touch $LOG/joint4e4_$st.done; say "step $st ($(python3 -c "print(round($st * 524288 / 1e9, 1))")B): held-out CE $(ce $st)"; }; else ok=0; fi; done
  [ $ok = 1 ] && break
  l=$(ls $S/$RUN 2>/dev/null | grep -E '^step[0-9]+$' | sed 's/step//' | sort -n | tail -1); b=$(( ${l:-0} / 10000 )); [ "$b" != "${last:-}" ] && { say "latest checkpoint: step ${l:-none}"; last=$b; }; sleep 300; done
for d in $H/*/none; do [ -f $d/rank0/DONE ] && [ ! -f $d/meta.json ] && python scripts/sparse_experts/olmoe3_routing/merge_routing.py $d 2>&1 | tail -1; done
for st in $STEPS; do case " $KEEPS " in *" $st "*) ;; *) rm -rf "$S/${RUN:?}/step$st";; esac; done
say done
