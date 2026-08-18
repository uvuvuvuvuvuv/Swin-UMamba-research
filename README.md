# Swin-UMamba Student Pipeline for Weakly Supervised Segmentation

This repository contains the **Student-side training, inference, and evaluation pipeline** used in our weakly supervised segmentation framework.

The Student network is built upon **Swin-UMamba**. This repository is a research derivative and is **not** the official Swin-UMamba repository.

The Teacher-side annotation selection, Teacher adaptation, pseudo-label generation, and supervision assembly pipeline is maintained separately in the corresponding MedSAM research repository.

## Overview

The Student pipeline supports three supervision arms while keeping the Student architecture and optimization protocol fixed:

```text
                         Swin-UMamba Student
                                |
              +-----------------+-----------------+
              |                 |                 |
          Baseline            Idea1             Upper
              |                 |                 |
      baseline pseudo     adapted pseudo          GT
              |                 |                 |
       mode=baseline      mode=baseline       mode=upper
```

Baseline and Idea1 differ only in the supervision source. They use the same Student architecture, loss implementation, target-domain MIM initialization, optimizer settings, training schedule, inference procedure, and evaluation protocol.

The Upper arm uses full ground-truth supervision and serves as an upper-bound reference.

## Core Pipeline

```text
pipeline/
├── adapt_student_mim.py
├── train_student.py
├── infer_student.py
├── eval_2d.py
├── eval_3d.py
├── student_patch_dataset.py
└── stage_timer_utils.py
```

The main Student-side workflow is:

```text
Target-domain training images
        |
        v
Masked Image Modeling
adapt_student_mim.py
        |
        v
adapted_encoder_for_train_last.pth
        |
        +-----------------------------+
        |                             |
        v                             v
Baseline / Idea1 pseudo             Full GT
        |                             |
        +-------------+---------------+
                      |
                      v
              train_student.py
                      |
                      v
                   last.pth
                      |
                      v
              infer_student.py
                      |
                      v
          eval_2d.py / eval_3d.py
```

## Supervision Contract

For weakly supervised Baseline and Idea1 training, Student labels use:

```text
0       background
1..K    foreground classes
255     unknown / ignore
```

Pixels labeled `255` are excluded from both the cross-entropy and Dice terms.

Baseline and Idea1 therefore both use:

```bash
--mode baseline
```

and select their supervision source through:

```bash
--student_pseudo_name <pseudo_name>
```

There is intentionally no separate `idea1` training mode: Idea1 changes the pseudo-label source, not the Student architecture or optimization logic.

Upper-bound training uses:

```bash
--mode upper
```

and reads full ground-truth supervision.

See [`docs/protocol.md`](docs/protocol.md) for the complete protocol.

## Data Interface

A prepared fold is expected to follow the Student data contract:

```text
<fold_root>/
├── meta/
│   └── manifest.json
├── student_npy/
├── native_npy/
└── pseudo_student/
    └── <pseudo_name>/
```

- `student_npy/` provides Student-space inputs and labels required by the training/inference data interface.
- `pseudo_student/<pseudo_name>/` provides weak supervision for Baseline and Idea1.
- `native_npy/` contains native-space evaluation assets and is required when strict native-space evaluation is requested.
- `meta/manifest.json` defines the dataset split and per-sample metadata.

The test split is evaluation-only. It must not be used to generate training pseudo-labels, select annotations, tune hyperparameters, adapt the Teacher, adapt the MIM encoder, or select checkpoints.

## Target-Domain MIM Adaptation

The Student encoder is first adapted using masked image modeling on target-domain **training images only**.

Example:

```bash
python pipeline/adapt_student_mim.py \
  --fold_root /path/to/dataset/fold_0 \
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

The downstream Student checkpoint exported by the MIM stage is:

```text
adapted_encoder_for_train_last.pth
```

It is exported from the **final MIM epoch**. `best.pth` is retained only for optimization-trajectory auditing and is not the downstream checkpoint used by the paper protocol.

## Student Training

The paper training configuration is passed explicitly on the command line rather than relying on CLI defaults.

### Baseline

```bash
python pipeline/train_student.py \
  --fold_root /path/to/dataset/fold_0 \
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

### Idea1

Idea1 uses the same command and changes only the pseudo-label source and output directory:

```bash
python pipeline/train_student.py \
  --fold_root /path/to/dataset/fold_0 \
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

### Upper Bound

```bash
python pipeline/train_student.py \
  --fold_root /path/to/dataset/fold_0 \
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

For a given dataset, Baseline, Idea1, and Upper must use the same target-domain MIM checkpoint.

## Loss

Student training uses nnU-Net's combined Dice and cross-entropy loss.

For weak supervision (`mode=baseline`):

```text
ignore_label = 255
```

Therefore unknown pixels contribute neither the cross-entropy term nor the Dice term.

For Upper training (`mode=upper`), full GT is used and no weak-supervision ignore label is required.

## Inference

Example:

```bash
python pipeline/infer_student.py \
  --fold_root /path/to/dataset/fold_0 \
  --dataset <dataset> \
  --mode baseline \
  --deep_supervision \
  --ckpt /path/to/student_run/last.pth \
  --out_dir /path/to/predictions \
  --amp
```

Use `--mode upper` when inferring an Upper model.

## 2D Evaluation

Strict native-space evaluation:

```bash
python pipeline/eval_2d.py \
  --fold_root /path/to/dataset/fold_0 \
  --pred_dir /path/to/predictions \
  --save_dir /path/to/evaluation \
  --split test \
  --require_native_gt
```

For datasets where MAE is reported, add:

```bash
--report_mae
```

The formal evaluation protocol uses native geometry. Debug resizing is diagnostic-only and must not be used for reported results.

## 3D Evaluation

3D evaluation is implemented in:

```text
pipeline/eval_3d.py
```

Use:

```bash
python pipeline/eval_3d.py --help
```

to inspect the supported dataset-specific interface.

The frozen 3D evaluation logic should not be changed when reproducing archived results.

## Repository Structure

```text
.
├── pipeline/                 # paper Student pipeline
├── swin_umamba/              # Swin-UMamba / nnU-Net implementation
├── scripts/                  # retained upstream training scripts
├── evaluation/
├── docs/
│   ├── protocol.md
│   ├── repository_structure.md
│   └── reproducibility.md
├── README.md
└── LICENSE
```

The scripts under `scripts/` are retained from the upstream Swin-UMamba project for compatibility and attribution. They are not the paper-specific Baseline/Idea1 orchestration scripts.

## Reproducibility and Provenance

The exact Student source snapshot associated with the archived formal experiments is preserved by the Git tag:

```text
formal-student-v2-20260816
```

The public release branch is cleaned separately so that the formal experiment snapshot and the public source layout remain distinguishable.

See [`docs/reproducibility.md`](docs/reproducibility.md).

## Upstream Swin-UMamba

This repository builds upon:

> Jiarun Liu, Hao Yang, Hong-Yu Zhou, Yan Xi, Lequan Yu, Yizhou Yu, Yong Liang, Guangming Shi, Shaoting Zhang, Hairong Zheng, and Shanshan Wang. *Swin-UMamba: Mamba-based UNet with ImageNet-based pretraining.*

Original repository:

`https://github.com/JiarunLiu/Swin-UMamba`

We also acknowledge the projects used by or inherited through Swin-UMamba, including nnU-Net, Mamba, U-Mamba, VMamba, and Swin-Unet.

Please cite the original Swin-UMamba work when using this Student backbone:

```bibtex
@article{Swin-UMamba,
    title={Swin-UMamba: Mamba-based UNet with ImageNet-based pretraining},
    author={Jiarun Liu and Hao Yang and Hong-Yu Zhou and Yan Xi and Lequan Yu and Yizhou Yu and Yong Liang and Guangming Shi and Shaoting Zhang and Hairong Zheng and Shanshan Wang},
    journal={arXiv preprint arXiv:2402.03302},
    year={2024}
}
```

## License

See [`LICENSE`](LICENSE). The repository retains the applicable upstream licensing and attribution information.
