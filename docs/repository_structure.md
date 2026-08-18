# Repository Structure

The public repository separates the paper-specific Student pipeline from the inherited Swin-UMamba implementation.

```text
.
├── pipeline/
│   ├── adapt_student_mim.py
│   ├── train_student.py
│   ├── infer_student.py
│   ├── eval_2d.py
│   ├── eval_3d.py
│   ├── student_patch_dataset.py
│   └── stage_timer_utils.py
│
├── swin_umamba/
│   └── ...                       # inherited backbone / nnU-Net code
│
├── scripts/
│   ├── train_AbdomenMR.sh
│   ├── train_Endoscopy.sh
│   └── train_Microscopy.sh
│
├── evaluation/
├── docs/
│   ├── protocol.md
│   ├── repository_structure.md
│   └── reproducibility.md
│
├── README.md
└── LICENSE
```

## `pipeline/adapt_student_mim.py`

Performs target-domain masked image modeling before supervised Student training.

Its input includes a prepared dataset fold and an initialization checkpoint.

The downstream export used by the Student is:

```text
adapted_encoder_for_train_last.pth
```

This checkpoint is exported from the final MIM epoch.

`best.pth` is retained only for optimization-trajectory auditing.

## `pipeline/train_student.py`

Single Student training entry point.

Supported modes:

```text
baseline
upper
```

Baseline and Idea1 both use:

```text
mode=baseline
```

Their pseudo-label source is selected through:

```text
--student_pseudo_name
```

This avoids maintaining separate copies of the Student trainer for different pseudo-label generation methods.

## `pipeline/infer_student.py`

Loads a trained Student checkpoint and performs inference using the same Student architecture used during training.

For models trained with deep supervision, the corresponding inference flag must be enabled so that the checkpoint/model interface remains consistent.

## `pipeline/eval_2d.py`

Evaluates 2D Student predictions.

The strict paper protocol restores predictions to native geometry and can require native GT explicitly.

Debug resizing is diagnostic-only.

## `pipeline/eval_3d.py`

Evaluates the supported 3D datasets using the frozen 3D evaluation logic.

The archived 3D protocol should not be changed when reproducing previously reported results.

## `pipeline/student_patch_dataset.py`

Defines the Student data interface.

Weak-supervision labels are read from:

```text
pseudo_student/<student_pseudo_name>
```

Upper-bound supervision is read from the GT data interface.

The paper protocol explicitly uses:

```text
crop_policy = full_image
fg_sample_prob = 0
min_valid_ratio_for_baseline = 0
```

even if backward-compatible CLI defaults differ.

## `pipeline/stage_timer_utils.py`

Shared lightweight timing utilities required by multiple pipeline entry points.

This file remains part of the core pipeline because it is imported by training, inference, evaluation, and MIM code.

## `scripts/`

The shell scripts under `scripts/` are inherited upstream Swin-UMamba helpers:

```text
scripts/train_AbdomenMR.sh
scripts/train_Endoscopy.sh
scripts/train_Microscopy.sh
```

They are retained for upstream compatibility and attribution.

They are **not** the paper-specific Baseline/Idea1 orchestration scripts.

Machine-specific batch runners, GPU queue scripts, one-off analysis utilities, historical custom losses, and obsolete dataset wrappers are intentionally excluded from the public source layout.

## Expected Fold Layout

A prepared Student fold follows the conceptual structure:

```text
<fold_root>/
├── meta/
│   └── manifest.json
├── student_npy/
├── native_npy/
└── pseudo_student/
    ├── <baseline_pseudo_name>/
    └── <idea1_pseudo_name>/
```

Not every training arm reads every directory.

- Baseline reads the requested baseline pseudo directory.
- Idea1 reads the requested adapted pseudo directory.
- Upper reads full GT through the dataset interface.
- Native-space evaluation reads the native geometry and GT assets.

## Separation from the Teacher Repository

This repository contains the Student stage only.

Teacher adaptation, annotation acquisition, pseudo-label generation, and supervision assembly are maintained in the corresponding MedSAM research repository.

Keeping Teacher and Student code in separate repositories makes the interface explicit:

```text
Teacher repository
       |
       | prepared fold + pseudo_student/<pseudo_name>
       v
Student repository
```

## Formal Snapshot vs Public Release

The exact historical source used for the archived Student experiments is preserved by the formal Git tag.

The cleaned public branch may remove:

```text
machine-specific shell runners
historical analysis scripts
obsolete custom loss code
temporary diagnostics
personal filesystem paths
internal runbooks
```

Such cleanup does not redefine the archived formal experiment snapshot.
