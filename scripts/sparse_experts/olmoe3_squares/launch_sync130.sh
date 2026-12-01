#!/usr/bin/env bash
# Mixed-pool EMO 512e, layers 1,3,5,9 whole, sync every 2B, sub-model LR 4e-4, to 130B (user request 2026-11-30; squares_sync12.sh):
#   8 sub-models: the finished 10B -> 30B run continued (ext130);   4 sub-models: a new run 10B -> 30B (run), then continued (ext130).
#   bash scripts/sparse_experts/olmoe3_squares/launch_sync130.sh 8|4      (detach; commit + push first; idempotent)
set -u; cd "$(git rev-parse --show-toplevel)"; K="${1:?8|4}"; export SYNC_MODEL=mix20 SYNC_K=$K SYNC_WHOLESET=1,3,5,9
A=sparse_experts/olmoe3_squares_mix20sync${K}ws1359_lr4e-4
# the 10B -> 30B leg is finished only when its driver said so (its evaluations and clean-up come after the last merge; 2026-12-01: a session
# restart killed the driver between the two, and the old test "the 30B merge exists" would have skipped them)
grep -q "run 4e-4\] done$" $A/logs_driver.log 2>/dev/null || [ "$(awk '{ if ($1 > m) m = $1 } END { print m + 0 }' $A/plan.tsv 2>/dev/null)" -gt 10 ] || bash scripts/sparse_experts/olmoe3_squares/squares_sync12.sh run 4e-4 || exit 1
exec bash scripts/sparse_experts/olmoe3_squares/squares_sync12.sh ext130 4e-4
