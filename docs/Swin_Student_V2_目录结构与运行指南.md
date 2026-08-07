# Swin-UMamba Student V2 目录结构与运行指南

> 目标：让 Student V2 的代码、MIM、三组训练、评估和结果能够脱离聊天记录独立复现。

---

## 1. 代码仓库

```text
/storage/baiyuting/data/git_repos/Swin-UMamba-research
```

V2 分支：

```text
idea1-student-v2-mim-protocol
```

核心文件：

```text
pipeline/
├── adapt_student_mim.py
├── student_patch_dataset.py
└── train_student.py

scripts/
└── run_tg3k_student_v2_three_groups.sh   # 正式三组 runner
```

---

## 2. 冻结主仓与 pretrained checkpoint

冻结 Swin 主仓：

```text
/storage/baiyuting/data/Swin-UMamba-main
```

VMamba-Tiny ImageNet checkpoint：

```text
/storage/baiyuting/data/Swin-UMamba-main/
└── data/pretrained/vmamba/vmamba_tiny_e292.pth
```

V2 runner 不应把 checkpoint 指向 Git clone 中不存在的 `data/pretrained/...`。

---

## 3. V2 根目录

```text
V2_ROOT=/storage/baiyuting/data/out_data_idea1/formal_runs/idea1_student_v2_mim_protocol
```

推荐：

```text
$V2_ROOT/
├── student_v2_mim_adaptation/
│   └── <dataset>/fold_0/
│
├── baseline_v2_mim_protocol/
│   └── <dataset>/fold_0/
│
├── idea1_v2_mim_protocol/
│   └── <dataset>/fold_0/
│
├── upper_v2_mim_protocol/
│   └── <dataset>/fold_0/
│
├── evaluation/
│   └── <dataset>/fold_0/
│       ├── baseline_v2/
│       ├── idea1_v2/
│       ├── upper_v2/
│       └── summary/
│
├── logs/
└── run_manifests/
```

---

## 4. Shared MIM 目录

```text
$V2_ROOT/student_v2_mim_adaptation/<dataset>/fold_0/
```

必须包含最终正式初始化：

```text
adapted_encoder_last.pth
adapted_encoder_for_train_last.pth
```

三组统一引用：

```text
MIM_CKPT=$V2_ROOT/student_v2_mim_adaptation/<dataset>/fold_0/adapted_encoder_for_train_last.pth
```

---

## 5. Baseline V2

输出：

```text
$V2_ROOT/baseline_v2_mim_protocol/<dataset>/fold_0/
```

监督：

```text
tri_train_baseline_v2_probability_arbitration
```

Teacher 来源：

```text
Original MedSAM
```

---

## 6. Idea1 V2

输出：

```text
$V2_ROOT/idea1_v2_mim_protocol/<dataset>/fold_0/
```

监督：

```text
tri_train_idea1_v2_probability_arbitration
```

其中：

```text
Full → GT
remaining Box → final FT MedSAM V2 tri pseudo
```

---

## 7. Upper V2

输出：

```text
$V2_ROOT/upper_v2_mim_protocol/<dataset>/fold_0/
```

监督：

```text
全部 GT
```

Upper 不需要 MedSAM Teacher，也不需要 pseudo resolver。

但 Upper 必须使用：

```text
同一个 MIM_CKPT
同一个 train_student.py
同一个 epochs / lr / wd / freeze / crop / DS / seed
```

---

## 8. TG3K 路径约定

MedSAM/processed fold 中建议至少能定位：

```text
<TG_FOLD>/
├── pseudo_student/
│   ├── tri_train_baseline_v2_probability_arbitration/
│   └── tri_train_idea1_v2_probability_arbitration/
├── GT / label source
├── manifest
└── split metadata
```

具体 GT 路径由 `student_patch_dataset.py` / manifest 合同决定，runner 不应自行复制或重编码 GT。

---

## 9. Runner 设计

正式 runner：

```text
scripts/run_tg3k_student_v2_three_groups.sh
```

建议支持：

```text
--dry-run / DRY_RUN
```

训练 runner 按以下顺序：

```text
1. 环境 / checkpoint / dataset path 检查
2. Baseline pseudo availability
3. Idea1 pseudo availability
4. GT availability
5. Shared MIM
6. Baseline V2
7. Idea1 V2
8. Upper V2
9. 三组 checkpoint 检查
10. evaluation（由独立统一评估流程执行）
11. summary（由独立统一评估流程执行）
```

如果 Baseline / Idea1 pseudo 尚未生成：

- 允许先完成 dry-run；
- 不应误启动 Student；
- 不应自动回退到旧 V1 pseudo。

---

## 10. Student loader 职责

`student_patch_dataset.py` 负责：

- 读取图像；
- 读取 pseudo / GT；
- 255 ignore；
- full-image policy；
- foreground sampling policy；
- patch shape。

TG3K V2 正式训练：

```text
crop_policy = full_image
fg_sample_prob = 0
min_valid_ratio = 0
```

目的是消除随机 patch sampling 对 Baseline / Idea1 差异的放大或削弱。

---

## 11. train_student.py 职责

必须统一：

```text
SwinUMambaD
AdamW
lr=1e-4
weight_decay=0.05
50 epochs
freeze encoder first 10
deep supervision top 3
DS weights 4/7, 2/7, 1/7
seed=3407
```

监督源由 mode / dataset contract 决定，不通过复制训练器实现三组。

---

## 12. adapt_student_mim.py 职责

负责一次 target-domain MIM。

V2 正式输出：

```text
adapted_encoder_for_train_last.pth
```

三组均从该文件开始 Student segmentation。

---

## 13. Evaluation 目录

推荐：

```text
$V2_ROOT/evaluation/tg3k/fold_0/
├── baseline_v2/
│   ├── predictions/
│   └── metrics.*
├── idea1_v2/
│   ├── predictions/
│   └── metrics.*
├── upper_v2/
│   ├── predictions/
│   └── metrics.*
└── summary/
    ├── main_metrics.csv
    └── comparison.json
```

不得三组使用不同 test preprocessing。

---

## 14. 运行清单

正式启动前：

```text
[ ] Swin Git working tree clean
[ ] V2 branch locked
[ ] VMamba checkpoint exists
[ ] Baseline V2 pseudo exists
[ ] Idea1 V2 pseudo exists
[ ] GT source exists
[ ] Shared MIM output root is new
[ ] Baseline output root is new
[ ] Idea1 output root is new
[ ] Upper output root is new
[ ] V1 result roots untouched
```

运行后：

```text
[ ] MIM final checkpoint exists
[ ] Baseline Student final checkpoint exists
[ ] Idea1 Student final checkpoint exists
[ ] Upper Student final checkpoint exists
[ ] three test prediction sets complete
[ ] three metric files complete
[ ] config / branch / commit / seed archived
```

---

## 15. 与 MedSAM V2 的接口

MedSAM V2 输出：

```text
Baseline V2 pseudo
Idea1 V2 pseudo
```

Swin V2 消费：

```text
Baseline V2 pseudo → Baseline Student
Idea1 V2 pseudo    → Idea1 Student
GT                 → Upper Student
```

两仓库共同形成：

```text
MedSAM V2
   ↓
Student supervision views
   ↓
Shared MIM
   ↓
Baseline / Idea1 / Upper
   ↓
same evaluation
```

---

## 16. 后续扩展

新增数据集时：

- 复用同一 Student trainer；
- 复用同一三组 protocol；
- 仅增加 dataset path / manifest / evaluation adapter；
- 不复制出 dataset-specific train_student.py。

新增 Student V3 时：

- 新 branch；
- 新 output root；
- 新 protocol name；
- V2 保持冻结。
