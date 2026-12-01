##############################################################
# PARENT: "scripts/sparse_experts/model_scripts/olmoe3_275m_mix20_30b_baseline.sh"
# DESCRIPTION:
#     Joint-training control at the sub-models' learning rate (user request 2026-12-01): the mixed-pool EMO 512e model
#     (20% random pools) continued from its 10B checkpoint (trained at LR 8e-4; optimizer state carried) as ONE jointly
#     trained model at a constant LR 4e-4 to 130B (step 247,956), 4 nodes. Same switch as the sub-model runs make at 10B,
#     without any split or sync: the K = 1 member of the layers-1,3,5,9 family (squares_sync12.sh). Checkpoints at the
#     matched points 15.7B / 20B / 30B / 40B / ... / 130B and 61B.
#     On hosts where the gh CLI is not logged in the Python launcher cannot submit; use the driver, which re-creates the
#     job from an earlier 4-node job's spec:   bash scripts/sparse_experts/olmoe3_squares/joint_lr4e4.sh
#
#   bash scripts/sparse_experts/model_scripts/olmoe3_275m_mix20_lr4e-4_130b_baseline.sh [dry_run]
##############################################################
export OLMOE3_NUM_EXPERTS=512
export OLMOE3_EMO=1
export OLMOE3_EMO_POOL_SELECT=mix:0.2
export OLMOE3_LR=4e-4
export OLMOE3_TOKENS=130000355328   # 247,956 steps x 524,288 tokens
export OLMOE3_NUM_NODES="${OLMOE3_NUM_NODES:-4}"
export OLMOE3_FIXED_STEPS=30000,38148,57221,76295,95368,114442,116479,133513,152589,171661,190737,209809,228881,247956
export OLMOE3_RUNNAME="${OLMOE3_RUNNAME:-olmoe3_275m_mix20_lr4e-4_130b}"
export OLMOE3_WANDB_TAGS=130b,joint_lr4e-4,pool_select_mix0.2
source "$(dirname "${BASH_SOURCE[0]}")/olmoe3_275m_10b.sh" "${1:-launch}" \
    --trainer.load_path=/weka/oe-training-default/ryanwang/EMO/debug_validation/olmoe3_275m_emo_mix20_10b/step19074 \
    --trainer.load_strategy=always
