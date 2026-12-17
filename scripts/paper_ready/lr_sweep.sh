#!/usr/bin/env bash
# Launch / keep alive the paper-ready LR x length sweep; every setting is hardcoded in lr_sweep.py. Commit and push first.
#   bash scripts/paper_ready/lr_sweep.sh --submit
cd "$(git rev-parse --show-toplevel)" && exec python3 scripts/paper_ready/lr_sweep.py "$@"
