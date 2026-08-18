# Student Experimental Protocol

This document defines the Student-side protocol used for the reported experiments.

## 1. Experimental Arms

The Student experiments contain three supervision arms:

| Arm | Training mode | Supervision |
|---|---|---|
| Baseline | `baseline` | baseline pseudo-labels |
| Idea1 | `baseline` | adapted pseudo-labels |
| Upper | `upper` | full ground truth |

Baseline and Idea1 use the same Student architecture and optimization protocol. Their only intended difference is the pseudo-label source.

There is no separate `idea1` model mode.

## 2. Weak-Supervision Label Semantics

For Baseline and Idea1:

```text
0       background
1..K    semantic foreground classes
255     unknown / ignore
```

The Student loss is based on nnU-Net's combined Dice and cross-entropy loss.

For weakly supervised training:

```text
ignore_label = 255
```

Therefore pixels labeled `255` contribute neither cross-entropy nor Dice supervision.

For Upper training, full GT is used and no weak-supervision ignore label is required.

## 3. Shared Target-Domain MIM

All comparison arms for a dataset use the same target-domain MIM initialization.

Paper MIM settings:

```text
epochs                  50
batch size              16
workers                 4
optimizer               AdamW
learning rate           2e-4
weight decay            0.05
mask ratio              0.6
mask patch size         16
mask fill               zero
image size              192
seed                    3407
```

The MIM stage uses target-domain **training images only**.

The downstream checkpoint is:

```text
adapted_encoder_for_train_last.pth
```

It is exported from the final MIM epoch.

`best.pth` and the best training-loss epoch are retained only for optimization auditing. No validation-set checkpoint selection is used for the MIM stage.

## 4. Student Training

Paper Student settings:

```text
epochs                          50
batch size                      8
workers                         4
optimizer                       AdamW
learning rate                   1e-4
weight decay                    0.05
encoder freeze epochs           10
gradient clipping               12
seed                            3407
AMP                             enabled
deep supervision                enabled
deep-supervision outputs        3
crop policy                     full_image
foreground sampling probability 0
minimum valid ratio             0
```

The encoder is frozen during epochs 1-10 and unfrozen from epoch 11.

The same MIM checkpoint is used by Baseline, Idea1, and Upper for a given dataset.

## 5. Baseline and Idea1 Control

Baseline and Idea1 must not differ in:

```text
Student architecture
loss implementation
MIM initialization
optimizer
learning-rate schedule
training epochs
random seed
crop policy
deep supervision
inference procedure
evaluation procedure
```

They differ only in:

```text
pseudo_student/<pseudo_name>
```

selected through:

```bash
--student_pseudo_name <pseudo_name>
```

Both arms use:

```bash
--mode baseline
```

This is intentional: Idea1 modifies the supervision source rather than the Student architecture.

## 6. Upper Control

Upper uses the same Student training configuration but trains from full ground-truth supervision:

```bash
--mode upper
```

The Upper arm is a reference upper bound and does not use the weak-supervision pseudo-label directory.

## 7. Test-Split Contract

The test split is read-only evaluation data.

The test split must not be used to:

```text
generate training pseudo-labels
select annotation samples
adapt the Teacher
adapt MIM using test images
tune thresholds
select checkpoints
select hyperparameters
```

Test images may undergo deterministic preprocessing required for inference.

Test GT may only be read for final evaluation and geometry alignment.

## 8. Evaluation Space

Reported evaluation uses native-space geometry.

Geometry restoration is controlled by dataset metadata rather than ad-hoc resizing.

Debug resize fallbacks must not be enabled for reported results.

For 2D experiments the primary metrics are:

```text
Dice / DSC
IoU
MAE where applicable
```

The 3D evaluator additionally supports the dataset-specific volumetric and boundary metrics implemented in `pipeline/eval_3d.py`.

## 9. Reproducibility Principle

The paper protocol is defined by the **explicit command-line arguments** used for each run. CLI defaults should not be interpreted as the paper configuration unless they match the values stated above.

This distinction preserves backward compatibility of the code while keeping the reported protocol explicit.
