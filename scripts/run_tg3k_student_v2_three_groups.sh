#!/usr/bin/env bash
set -euo pipefail


# ============================================================
# TG3K Student V2 three-group protocol
#
# Groups:
#   1. Baseline V2
#      Original MedSAM V2 pseudo -> Student
#
#   2. Idea1 V2
#      Active-Learning-V2 MedSAM supervision -> Student
#
#   3. Upper V2
#      Full GT -> Student
#
# All three groups share EXACTLY the same:
#   - target-domain MIM checkpoint
#   - Student architecture
#   - optimizer / LR / WD
#   - encoder freeze
#   - crop policy
#   - deep supervision
#   - epochs
#   - seed
#
# Usage:
#
#   Audit only:
#       bash scripts/run_tg3k_student_v2_three_groups.sh --dry-run
#
#   Full run:
#       bash scripts/run_tg3k_student_v2_three_groups.sh
# ============================================================


DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
elif [[ $# -gt 0 ]]; then
    echo "Unknown argument: $1" >&2
    exit 2
fi


# ============================================================
# Environment
# ============================================================

PYTHON=/home/baiyuting/anaconda3/envs/swin_umamba/bin/python

SWIN_GIT=/storage/baiyuting/data/git_repos/Swin-UMamba-research

V2_ROOT=/storage/baiyuting/data/out_data_idea1/formal_runs/idea1_student_v2_mim_protocol

# ------------------------------------------------------------
# IMPORTANT:
# Student V2 must consume supervision from the NEW MedSAM V2
# workspace. It must not write/read new V2 pseudo labels from
# the frozen V1 formal tree.
# ------------------------------------------------------------

TG_FOLD=$V2_ROOT/medsam_workspace/tg3k/fold_0

IMAGENET_CKPT=/storage/baiyuting/data/Swin-UMamba-main/data/pretrained/vmamba/vmamba_tiny_e292.pth


# ============================================================
# V2 supervision
# ============================================================

BASE_PSEUDO=tri_train_baseline_v2_probability_arbitration

IDEA_PSEUDO=tri_train_idea1_v2_probability_arbitration

BASE_PSEUDO_DIR=$TG_FOLD/pseudo_student/$BASE_PSEUDO

IDEA_PSEUDO_DIR=$TG_FOLD/pseudo_student/$IDEA_PSEUDO


# Upper supervision is resolved by StudentPatchDataset:
#
#   mode=upper
#       -> manifest record["student_gt"]
#
# No pseudo directory is required for Upper V2.


# ============================================================
# Outputs
# ============================================================

MIM_OUT=$V2_ROOT/student_v2_mim_adaptation/tg3k/fold_0

BASE_OUT=$V2_ROOT/baseline_v2_mim_protocol/tg3k/fold_0

IDEA_OUT=$V2_ROOT/idea1_v2_mim_protocol/tg3k/fold_0

UPPER_OUT=$V2_ROOT/upper_v2_mim_protocol/tg3k/fold_0

MIM_CKPT=$MIM_OUT/adapted_encoder_for_train_last.pth


mkdir -p "$V2_ROOT"


# ============================================================
# Helper
# ============================================================

run_cmd() {
    echo
    echo "------------------------------------------------------------"
    printf '%q ' "$@"
    echo
    echo "------------------------------------------------------------"

    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$@"
    fi
}


# ============================================================
# Stage 0: protocol audit
# ============================================================

echo
echo "============================================================"
echo "TG3K Student V2 three-group protocol"
echo "============================================================"

echo
echo "SWIN_GIT      = $SWIN_GIT"
echo "TG_FOLD       = $TG_FOLD"
echo "V2_ROOT       = $V2_ROOT"
echo "IMAGENET_CKPT = $IMAGENET_CKPT"

echo
echo "BASE_PSEUDO   = $BASE_PSEUDO"
echo "IDEA_PSEUDO   = $IDEA_PSEUDO"

echo
echo "MIM_OUT       = $MIM_OUT"
echo "MIM_CKPT      = $MIM_CKPT"

echo
echo "BASE_OUT      = $BASE_OUT"
echo "IDEA_OUT      = $IDEA_OUT"
echo "UPPER_OUT     = $UPPER_OUT"

echo
echo "DRY_RUN       = $DRY_RUN"


test -f "$IMAGENET_CKPT" || {
    echo "ERROR: ImageNet VMamba checkpoint not found:"
    echo "$IMAGENET_CKPT"
    exit 1
}


# ------------------------------------------------------------
# During dry-run the MedSAM V2 workspace may legitimately not
# exist yet because Teacher V2 has not been executed.
#
# During a real Student run it MUST exist.
# ------------------------------------------------------------

if [[ -d "$TG_FOLD" ]]; then
    echo
    echo "[READY] TG3K MedSAM V2 fold:"
    echo "$TG_FOLD"
else
    echo
    echo "[PENDING] TG3K MedSAM V2 fold:"
    echo "$TG_FOLD"

    if [[ "$DRY_RUN" -eq 0 ]]; then
        echo "ERROR:"
        echo "Run MedSAM Baseline V2 / Idea1 V2 supervision generation first."
        exit 1
    fi
fi


echo
echo "===== supervision availability ====="

if [[ -d "$BASE_PSEUDO_DIR" ]]; then
    echo "[READY] Baseline V2 pseudo:"
    echo "$BASE_PSEUDO_DIR"
else
    echo "[PENDING] Baseline V2 pseudo:"
    echo "$BASE_PSEUDO_DIR"
fi

if [[ -d "$IDEA_PSEUDO_DIR" ]]; then
    echo "[READY] Idea1 V2 pseudo:"
    echo "$IDEA_PSEUDO_DIR"
else
    echo "[PENDING] Idea1 V2 pseudo:"
    echo "$IDEA_PSEUDO_DIR"
fi

echo
echo "[INFO] Upper V2 supervision:"
echo "student_gt from manifest"


# ============================================================
# Stage 1: shared target-domain MIM
# ============================================================

echo
echo "============================================================"
echo "Stage 1: Shared target-domain MIM"
echo "============================================================"

run_cmd \
    "$PYTHON" \
    "$SWIN_GIT/pipeline/adapt_student_mim.py" \
    --fold_root "$TG_FOLD" \
    --dataset tg3k \
    --split train \
    --epochs 50 \
    --batch_size 16 \
    --num_workers 4 \
    --lr 2e-4 \
    --weight_decay 0.05 \
    --mask_ratio 0.60 \
    --mask_patch_size 16 \
    --image_size 192 \
    --freeze_encoder_epochs 10 \
    --pretrained_ckpt "$IMAGENET_CKPT" \
    --out_dir "$MIM_OUT" \
    --save_every 10 \
    --seed 3407 \
    --amp


if [[ "$DRY_RUN" -eq 0 ]]; then
    test -f "$MIM_CKPT" || {
        echo "ERROR: final shared MIM checkpoint was not created:"
        echo "$MIM_CKPT"
        exit 1
    }
fi


# ============================================================
# Student supervision gate
# ============================================================

if [[ "$DRY_RUN" -eq 0 ]]; then

    test -d "$BASE_PSEUDO_DIR" || {
        echo "ERROR:"
        echo "Baseline V2 pseudo has not been generated:"
        echo "$BASE_PSEUDO_DIR"
        exit 1
    }

    test -d "$IDEA_PSEUDO_DIR" || {
        echo "ERROR:"
        echo "Idea1 V2 pseudo has not been generated:"
        echo "$IDEA_PSEUDO_DIR"
        exit 1
    }

fi


# ============================================================
# Stage 2: Baseline V2 Student
# ============================================================

echo
echo "============================================================"
echo "Stage 2: Baseline V2 Student"
echo "============================================================"

run_cmd \
    "$PYTHON" \
    "$SWIN_GIT/pipeline/train_student.py" \
    --fold_root "$TG_FOLD" \
    --dataset tg3k \
    --mode baseline \
    --student_pseudo_name "$BASE_PSEUDO" \
    --epochs 50 \
    --batch_size 8 \
    --num_workers 4 \
    --lr 1e-4 \
    --weight_decay 0.05 \
    --freeze_encoder_epochs 10 \
    --grad_clip 12 \
    --crop_policy full_image \
    --fg_sample_prob 0.0 \
    --min_valid_ratio_for_baseline 0.0 \
    --deep_supervision \
    --ds_num_outputs 3 \
    --pretrained_ckpt "$MIM_CKPT" \
    --out_dir "$BASE_OUT" \
    --save_every 10 \
    --seed 3407 \
    --amp


# ============================================================
# Stage 3: Idea1 V2 Student
# ============================================================

echo
echo "============================================================"
echo "Stage 3: Idea1 V2 Student"
echo "============================================================"

run_cmd \
    "$PYTHON" \
    "$SWIN_GIT/pipeline/train_student.py" \
    --fold_root "$TG_FOLD" \
    --dataset tg3k \
    --mode baseline \
    --student_pseudo_name "$IDEA_PSEUDO" \
    --epochs 50 \
    --batch_size 8 \
    --num_workers 4 \
    --lr 1e-4 \
    --weight_decay 0.05 \
    --freeze_encoder_epochs 10 \
    --grad_clip 12 \
    --crop_policy full_image \
    --fg_sample_prob 0.0 \
    --min_valid_ratio_for_baseline 0.0 \
    --deep_supervision \
    --ds_num_outputs 3 \
    --pretrained_ckpt "$MIM_CKPT" \
    --out_dir "$IDEA_OUT" \
    --save_every 10 \
    --seed 3407 \
    --amp


# ============================================================
# Stage 4: Upper V2 Student
# ============================================================

echo
echo "============================================================"
echo "Stage 4: Upper V2 Student"
echo "============================================================"

run_cmd \
    "$PYTHON" \
    "$SWIN_GIT/pipeline/train_student.py" \
    --fold_root "$TG_FOLD" \
    --dataset tg3k \
    --mode upper \
    --epochs 50 \
    --batch_size 8 \
    --num_workers 4 \
    --lr 1e-4 \
    --weight_decay 0.05 \
    --freeze_encoder_epochs 10 \
    --grad_clip 12 \
    --crop_policy full_image \
    --fg_sample_prob 0.0 \
    --min_valid_ratio_for_baseline 0.0 \
    --deep_supervision \
    --ds_num_outputs 3 \
    --pretrained_ckpt "$MIM_CKPT" \
    --out_dir "$UPPER_OUT" \
    --save_every 10 \
    --seed 3407 \
    --amp


echo
echo "============================================================"
echo "TG3K Student V2 three-group training protocol complete"
echo "============================================================"

echo
echo "Shared MIM:"
echo "$MIM_CKPT"

echo
echo "Baseline V2:"
echo "$BASE_OUT"

echo
echo "Idea1 V2:"
echo "$IDEA_OUT"

echo
echo "Upper V2:"
echo "$UPPER_OUT"
