# Reproducibility

This document describes how to reproduce the Student-side experiments without relying on machine-specific paths or internal batch runners.

## 1. Provenance

The exact Student source snapshot associated with the archived formal experiments is preserved by:

```text
formal-student-v2-20260816
```

The public release branch is cleaned separately.

This intentionally distinguishes:

```text
historical formal experiment snapshot
                from
clean public source release
```

The formal tag should not be moved.

## 2. Environment

The Student code is based on Swin-UMamba and nnU-Net.

The archived experiments used a Python 3.10 / PyTorch environment compatible with the Swin-UMamba implementation.

A typical environment requires:

```text
Python 3.10
PyTorch
timm
mamba-ssm
causal-conv1d
nnU-Net dependencies
```

Refer to the upstream Swin-UMamba project for backbone-specific installation requirements.

Install the local Swin-UMamba package as required by the checkout.

## 3. Data Preparation Interface

This repository assumes that Teacher-side processing has already produced a Student fold.

Conceptually:

```text
/path/to/fold_0/
├── meta/
│   └── manifest.json
├── student_npy/
├── native_npy/
└── pseudo_student/
    └── <pseudo_name>/
```

The Teacher-side repository is responsible for constructing the pseudo-label and supervision assets.

The Student repository does not regenerate Teacher pseudo-labels.

## 4. Target-Domain MIM

Run the MIM stage once for each dataset:

```bash
python pipeline/adapt_student_mim.py \
  --fold_root /path/to/fold_0 \
  --dataset <dataset> \
  --split train \
  --epochs 50 \
  --batch_size 16 \
  --num_workers 4 \
  --lr 2e-4 \
  --weight_decay 0.05 \
  --mask_ratio 0.6 \
  --mask_patch_size 16 \
  --mask_fill zero \
  --image_size 192 \
  --pretrained_ckpt /path/to/vmamba_tiny_e292.pth \
  --out_dir /path/to/mim_output \
  --amp \
  --seed 3407
```

Use the following checkpoint for downstream Student training:

```text
/path/to/mim_output/adapted_encoder_for_train_last.pth
```

Do not substitute `best.pth` for the paper protocol.

The final-epoch encoder is deliberately used. The best training-loss state is only an audit artifact, and no validation-set checkpoint selection is used for MIM.

## 5. Baseline Training

```bash
python pipeline/train_student.py \
  --fold_root /path/to/fold_0 \
  --dataset <dataset> \
  --mode baseline \
  --student_pseudo_name <baseline_pseudo_name> \
  --epochs 50 \
  --batch_size 8 \
  --num_workers 4 \
  --lr 1e-4 \
  --weight_decay 0.05 \
  --freeze_encoder_epochs 10 \
  --grad_clip 12 \
  --seed 3407 \
  --amp \
  --deep_supervision \
  --ds_num_outputs 3 \
  --crop_policy full_image \
  --fg_sample_prob 0 \
  --min_valid_ratio_for_baseline 0 \
  --pretrained_ckpt /path/to/adapted_encoder_for_train_last.pth \
  --out_dir /path/to/baseline_run
```

## 6. Idea1 Training

Run the same Student protocol and change only the pseudo-label source and output directory:

```bash
python pipeline/train_student.py \
  --fold_root /path/to/fold_0 \
  --dataset <dataset> \
  --mode baseline \
  --student_pseudo_name <idea1_pseudo_name> \
  --epochs 50 \
  --batch_size 8 \
  --num_workers 4 \
  --lr 1e-4 \
  --weight_decay 0.05 \
  --freeze_encoder_epochs 10 \
  --grad_clip 12 \
  --seed 3407 \
  --amp \
  --deep_supervision \
  --ds_num_outputs 3 \
  --crop_policy full_image \
  --fg_sample_prob 0 \
  --min_valid_ratio_for_baseline 0 \
  --pretrained_ckpt /path/to/adapted_encoder_for_train_last.pth \
  --out_dir /path/to/idea1_run
```

Baseline and Idea1 must use the same MIM checkpoint for a given dataset.

## 7. Upper-Bound Training

```bash
python pipeline/train_student.py \
  --fold_root /path/to/fold_0 \
  --dataset <dataset> \
  --mode upper \
  --epochs 50 \
  --batch_size 8 \
  --num_workers 4 \
  --lr 1e-4 \
  --weight_decay 0.05 \
  --freeze_encoder_epochs 10 \
  --grad_clip 12 \
  --seed 3407 \
  --amp \
  --deep_supervision \
  --ds_num_outputs 3 \
  --crop_policy full_image \
  --fg_sample_prob 0 \
  --min_valid_ratio_for_baseline 0 \
  --pretrained_ckpt /path/to/adapted_encoder_for_train_last.pth \
  --out_dir /path/to/upper_run
```

## 8. Weak-Supervision Loss Contract

Baseline and Idea1 use labels:

```text
0       background
1..K    foreground classes
255     unknown / ignore
```

The Student uses nnU-Net's combined Dice and cross-entropy loss with:

```text
ignore_label = 255
```

Thus unknown pixels are excluded from both terms.

Upper uses full GT supervision.

## 9. Inference

```bash
python pipeline/infer_student.py \
  --fold_root /path/to/fold_0 \
  --dataset <dataset> \
  --mode baseline \
  --deep_supervision \
  --ckpt /path/to/student_run/last.pth \
  --out_dir /path/to/predictions \
  --amp
```

Use `--mode upper` when evaluating an Upper model.

## 10. 2D Evaluation

```bash
python pipeline/eval_2d.py \
  --fold_root /path/to/fold_0 \
  --pred_dir /path/to/predictions \
  --save_dir /path/to/eval_output \
  --split test \
  --require_native_gt
```

Add:

```bash
--report_mae
```

when MAE is part of the dataset's reported metrics.

Reported results must use native-space evaluation.

Debug resize behavior is for diagnostics only and must not be used for paper metrics.

## 11. 3D Evaluation

Use:

```bash
python pipeline/eval_3d.py --help
```

for the dataset-specific 3D evaluation interface.

The archived 3D evaluation behavior should remain unchanged when reproducing frozen results.

## 12. Test-Split Isolation

The test split is used only for inference and final evaluation.

It must not be used for:

```text
Teacher adaptation
pseudo-label construction
annotation acquisition
MIM adaptation
hyperparameter tuning
threshold tuning
checkpoint selection
```

This separation is required to preserve the experimental protocol.

## 13. Release Validation

The clean public release can be validated without machine-specific data by checking syntax and CLI construction:

```bash
python -m py_compile \
  pipeline/adapt_student_mim.py \
  pipeline/train_student.py \
  pipeline/infer_student.py \
  pipeline/eval_2d.py \
  pipeline/eval_3d.py \
  pipeline/student_patch_dataset.py \
  pipeline/stage_timer_utils.py
```

Then:

```bash
python pipeline/adapt_student_mim.py --help
python pipeline/train_student.py --help
python pipeline/infer_student.py --help
python pipeline/eval_2d.py --help
python pipeline/eval_3d.py --help
```

Finally audit the Git tree:

```bash
git diff --check
git status --short
```

The public repository should not contain personal filesystem paths, formal result directories, local GPU queue scripts, cached model outputs, or machine-specific experiment runners.

## 14. Formal Artifacts

Model checkpoints, formal experiment outputs, final-lock directories, and large generated datasets are intentionally not committed to the source repository.

Reproducibility therefore has two distinct layers:

```text
Git source/tag provenance
+
archived experiment artifact provenance
```

The repository records the source protocol. Archived formal artifacts should be checksummed and preserved independently.

## 15. Release Tags

Recommended release structure:

```text
formal-student-v2-20260816
    exact historical source associated with archived formal experiments

v1.0-paper
    cleaned public release after final validation
```

The formal tag and public release tag are expected to point to different commits.
