# Swin-UMamba Student V2 实验协议与复现说明

> 对应 MedSAM V2：`idea1-student-v2-mim-protocol`  
> 目标：对 Baseline V2、Idea1 V2、Upper V2 使用完全一致的 Student 训练与评估协议，仅改变监督来源。

---

## 1. 三组实验定义

| 组别 | Teacher / 监督来源 | Student 监督 |
|---|---|---|
| **Baseline V2** | Original MedSAM + V2 probability-aware resolver | 全部训练样本使用 Box 三值伪标签 |
| **Idea1 V2** | Active Learning V2 微调后的 MedSAM + 同一个 V2 resolver | Full 样本使用 GT；剩余 Box 样本使用三值伪标签 |
| **Upper V2** | 不依赖 MedSAM Teacher | 全部训练样本使用 GT |

三组必须保持：

- 相同 Student 网络；
- 相同 MIM 初始化；
- 相同训练轮数；
- 相同 optimizer / LR / weight decay；
- 相同 encoder freeze；
- 相同 crop policy；
- 相同 deep supervision；
- 相同 seed；
- 相同 test evaluation。

---

## 2. Shared MIM

三组不分别训练 MIM。

统一流程：

```text
VMamba-Tiny ImageNet checkpoint
        ↓
target-domain MIM × 1
        ↓
adapted_encoder_for_train_last.pth
        ↓
 ┌──────────────┬──────────────┬──────────────┐
 │              │              │
Baseline V2   Idea1 V2       Upper V2
```

ImageNet checkpoint：

```text
/storage/baiyuting/data/Swin-UMamba-main/
└── data/pretrained/vmamba/vmamba_tiny_e292.pth
```

当前项目级 MIM 设置：

```text
epochs                = 50
image_size            = 192
mask_ratio            = 0.6
mask_patch_size       = 16
optimizer             = AdamW
lr                    = 2e-4
weight_decay          = 0.05
freeze_encoder_epochs = 10
```

正式初始化采用：

```text
adapted_encoder_for_train_last.pth
```

说明：

- `50 epochs` 是当前项目级 V2 预算；
- 不应表述为 Swin-UMamba 原论文对 TG3K 的固定规定；
- best-train-loss checkpoint 只做审计，不作为三组不同 early stopping 的来源。

---

## 3. Student V2 训练协议

统一设置：

```text
epochs                = 50
optimizer             = AdamW
lr                    = 1e-4
weight_decay          = 0.05
freeze_encoder_epochs = 10
crop_policy           = full_image
seed                   = 3407
deep supervision      = top 3 highest-resolution outputs
```

Deep supervision 权重：

```text
4/7, 2/7, 1/7
```

Encoder freeze：

- 前 10 个 epoch：完整 encoder 冻结；
- 之后解冻；
- 不允许只留下 `patch_embed` 可训练的旧行为。

TG3K：

- 输入原始大小与训练 patch 都为 `256×256` 时；
- `crop_policy=full_image` 必须保持原图与原 mask 一一对应；
- 不再通过随机 crop center 产生平移 / padding。

---

## 4. 三值监督语义

Baseline V2 / Idea1 V2 的 Box pseudo：

```text
0   = confirmed background
1..K = confirmed foreground class
255 = unknown / ignore
```

训练中：

- CE 必须 ignore `255`；
- Dice 也必须正确排除 `255`；
- 不允许把 `255` 当背景。

Idea1 V2：

```text
Full samples
→ GT

remaining Box samples
→ V2 tri pseudo
```

Upper V2：

```text
all train samples
→ GT
```

---

## 5. V2 pseudo 名称

推荐固定：

```text
tri_train_baseline_v2_probability_arbitration
tri_train_idea1_v2_probability_arbitration
```

Baseline V2 不得复用旧：

```text
tri_train_boxonly
```

因为 V2 的 multiclass conflict resolver 已更新为 probability arbitration。

---

## 6. 输出目录

统一 V2 根目录：

```text
/storage/baiyuting/data/out_data_idea1/formal_runs/
└── idea1_student_v2_mim_protocol/
```

MIM：

```text
student_v2_mim_adaptation/
└── <dataset>/fold_0/
```

Baseline：

```text
baseline_v2_mim_protocol/
└── <dataset>/fold_0/
```

Idea1：

```text
idea1_v2_mim_protocol/
└── <dataset>/fold_0/
```

Upper：

```text
upper_v2_mim_protocol/
└── <dataset>/fold_0/
```

---

## 7. TG3K 正式三组流程

```text
Stage 0
检查 Baseline V2 pseudo / Idea1 V2 pseudo / GT 可用性
        ↓
Stage 1
Shared target-domain MIM
        ↓
Stage 2
Baseline V2 Student
        ↓
Stage 3
Idea1 V2 Student
        ↓
Stage 4
Upper V2 Student
        ↓
Stage 5
同一 test protocol 评估三组
        ↓
Stage 6
汇总结果
```

三组训练时只允许监督源与输出目录不同。

---

## 8. 公平性检查

正式运行前必须确认：

```text
MIM checkpoint:
Baseline == Idea1 == Upper

Student code commit:
Baseline == Idea1 == Upper

epochs:
50 / 50 / 50

lr:
1e-4 / 1e-4 / 1e-4

weight_decay:
0.05 / 0.05 / 0.05

freeze:
10 / 10 / 10

crop_policy:
full_image / full_image / full_image

ds_num_outputs:
3 / 3 / 3

seed:
3407 / 3407 / 3407
```

若其中任意一项不同，不能作为正式三组对比。

---

## 9. Evaluation

三组必须使用相同 test set 与相同 prediction/evaluation pipeline。

2D 正式汇总至少：

```text
DSC
IoU
```

3D 正式汇总：

```text
DSC
HD95
ASSD
```

3D 必须沿用已审计协议：

- native reconstruction；
- real spacing；
- no resize；
- connectivity = 1；
- empty-class NaN policy 保持一致。

---

## 10. 必留审计信息

每组至少保存：

- Git branch / commit；
- MIM checkpoint path；
- pseudo / GT source；
- train config；
- seed；
- Student checkpoint；
- train log；
- test prediction；
- metrics。

Shared MIM 额外保存：

- ImageNet init path；
- final adapted encoder path；
- MIM config；
- MIM train log。

---

## 11. 禁止事项

- 不让三组分别训练 MIM；
- 不让 Upper 使用不同 Student 超参数；
- 不把旧 V1 pseudo 当 Baseline V2；
- 不在 V2 正式结果目录覆盖 V1；
- 不把 `255` 当背景；
- 不重新引入随机 crop 破坏 TG3K full-image 对齐；
- 不使用不同 deep-supervision 输出数；
- 不基于训练 loss 为不同组选择不同 early-stopping checkpoint。

---

## 12. 当前 Swin V2 冻结状态

当前 V2 分支：

```text
idea1-student-v2-mim-protocol
```

Student V2 核心文件：

```text
pipeline/adapt_student_mim.py
pipeline/student_patch_dataset.py
pipeline/train_student.py
```

正式 TG3K 三组训练 runner：

```text
scripts/run_tg3k_student_v2_three_groups.sh
```

该 runner 已完成以下训练流程：

```text
Stage 0  V2 路径与监督检查
Stage 1  Shared target-domain MIM
Stage 2  Baseline V2 Student
Stage 3  Idea1 V2 Student
Stage 4  Upper V2 Student
```

三组 Student 共享同一个 MIM 初始化：

```text
adapted_encoder_for_train_last.pth
```

统一 Student 协议：

```text
epochs                = 50
batch_size            = 8
lr                    = 1e-4
weight_decay          = 0.05
freeze_encoder_epochs = 10
grad_clip             = 12
crop_policy           = full_image
fg_sample_prob        = 0.0
deep_supervision      = enabled
ds_num_outputs        = 3
seed                   = 3407
```

三组仅监督来源不同：

```text
Baseline V2:
mode=baseline
tri_train_baseline_v2_probability_arbitration

Idea1 V2:
mode=baseline
tri_train_idea1_v2_probability_arbitration

Upper V2:
mode=upper
student_gt from manifest
```

当前 three-group runner 负责 Shared MIM 与三组 Student 训练。
正式 test inference 与 evaluation 在训练完成后使用统一评估流程单独执行。
