# 实验流程与可复现性说明

## 结论

现有产物可以复核论文表格中的多数数值，但还不能证明这些数值来自严格 clean evaluation。原因是：0419 主结果训练时跳过了 Stage1 prior 构建，而当前 prior 缓存 meta 显示 targetmini/testing_loader 曾参与 prior autotune/calibration。

因此本文档分成两套流程：

1. **reported 流程**：用于复核当前论文表格数值从哪里来。
2. **clean 流程**：用于生成可写进论文且协议更安全的结果。

## 关键路径

项目根目录：

```text
D:\fenxuan\fenxuan\2nd-EBDSC-main
```

论文文件：

```text
D:\fenxuan\初稿3.docx
D:\fenxuan\初稿3.pdf
```

核心结果：

```text
D:\fenxuan\output\finial\本文结果\TSF_51KS5_128D24L2R5dp_PosAll80Hr_0419_04-09_final_report.json
D:\fenxuan\output\finial\本文结果\TSF_51KS5_128D24L2R5dp_PosAll80Hr_0419_04-09_mloss_eval_report.json
```

当前 prior 缓存：

```text
D:\fenxuan\fenxuan\2nd-EBDSC-main\twostage\artifacts\priors\meta.json
```

## 数据与分割

代码配置：

| 项 | 位置 | 值 |
|---|---|---|
| 类别数 | `twostage/config.py` | `12` |
| 窗口长度 | `twostage/config.py` | `1024` |
| 输入通道 | Stage1/Stage2 | `TOA/RF/PW/PA/DOA` |
| train size | `twostage/config.py` | source1 100, source2 100 |
| valid size | `twostage/config.py` | source1 20, source2 50 |
| testing mini | `twostage/config.py` | source1 20, source2 50 |
| targetmini | `twostage/config.py` | target1 10, target2 100 |

当前协议名：

```text
baseline-source-aligned
```

## Stage1 流程

### 输入

- 已构造好的 split windows。
- 每个 window 形状约为 `[1024,5]`。

### 处理步骤

1. 对每个窗口计算鲁棒统计特征。
2. 用 train 或 train+valid 拟合 robust scaling。
3. UMAP 降维。
4. HDBSCAN 聚类。
5. 用 fit split 的 majority label 建立 cluster-to-class soft mapping。
6. 对所有 split 生成：
   - `prior_vec`
   - `prior_confidence`
   - `prior_entropy`
   - `prior_margin`
   - `all_noise_flag`
   - `fallback_flag`
7. 可选执行 prior autotune、prior calibration、PRI bin1 specialization、weak-zone backfill。

### 当前缓存的协议风险

当前 `meta.json` 显示：

```text
stage1_prior_fit_pool.fit_splits = train + valid
stage1_robust_fit_pool.fit_splits = train + valid
stage1_prior_autotune.tune_splits = valid + testing_loader_mini + targetmini + testing_loader
stage1_prior_calibration.calib_splits = train + valid + testing_loader_mini + targetmini + testing_loader
```

这不是 clean final-test 协议。

## Stage2 流程

### 输入

每个 batch 由 `twostage/dataset.py` 输出：

- `x_main`: WVE 后用于 ModernTCN 的输入。
- `y`: pulse-wise label。
- `prior_vec`: `[B,12]`。
- `prior_meta`: `[B,6]`，顺序为 confidence、entropy、all_noise、fallback、margin、largest_cluster_ratio。

### 模型

0419 主结果配置：

| 项 | 值 |
|---|---|
| backbone | ModernTCNnew |
| 层数 | 24 |
| D | 128 |
| ffn_ratio | 2 |
| kernels | 9, 21, 51 |
| head dropout | 0.5 |
| use_attention | false |
| enable_rcvg | true |
| g_prior_cap | 0.22 |
| RCVG | cutoff 0.70, temp 0.12, max_suppress 0.08, min_keep 0.92 |

### 训练

0419 日志中的关键设置：

```text
seed = 3407
batch_size = 32
max_epoch = 100
lr = 0.00256
scheduler = MultiStepLR(milestones=[45,75], gamma=0.5)
checkpoint_select = mini_loss
targetmini_soft_guard = 0
pair_sampler_enable = 0
best_mode_policy = no_harm
```

## Reported 数值复核

用于复核当前论文表格，不代表 clean 协议。

### 主结果

从 `0419_04-09_final_report.json` 可得到：

| split | Acc | F1 | loss |
|---|---:|---:|---:|
| valid | 99.040 | 99.040 | 0.02477 |
| targetmini | 92.177 | 92.170 | 0.22036 |
| testing_loader | 84.475 | 84.565 | 1.09217 |

### 消融

从归档 final report 可得到：

| 配置 | valid Acc/F1 | targetmini Acc/F1 | testing_loader Acc/F1 |
|---|---:|---:|---:|
| two-stage prior only, 0412 | 97.598 / 97.603 | 88.979 / 89.058 | 82.303 / 82.422 |
| two-stage + RCVG, 0417 | 98.494 / 98.492 | 90.479 / 90.462 | 83.332 / 83.404 |
| full, 0419 | 99.040 / 99.040 | 92.177 / 92.170 | 84.475 / 84.565 |

### baseline

`baseline/logs/baseline_2026-04-06_17-08-40.log` 中可复核：

| split | Acc | F1 |
|---|---:|---:|
| valid | 96.921 | 96.912 |
| testing_loader | 79.021 | 78.738 |
| targetmini | 83.015 | 83.167 |

## Clean 论文实验流程

目标：确保 targetmini/testing_loader 不参与 prior tuning、prior calibration、weak-zone reference 和 checkpoint selection。

### 推荐环境变量

在 Linux/WSL/Git Bash 中进入：

```bash
cd /path/to/2nd-EBDSC-main/twostage
```

推荐 clean run 环境：

```bash
FORCE_BUILD_PRIORS=1 \
USE_VALID_FOR_PRIOR_FIT=0 \
USE_VALID_FOR_ROBUST_STATS=0 \
PRIOR_TUNE_USE_TARGET=0 \
PRIOR_TUNE_USE_TESTING_LOADER=0 \
USE_TARGET_FOR_WEAKZONE_REF=0 \
CHECKPOINT_SELECT=joint \
JOINT_VALID_WEIGHT=1 \
JOINT_MINI_WEIGHT=0 \
TARGETMINI_SOFT_GUARD=0 \
USE_ATTENTION=0 \
ENABLE_RCVG=1 \
BATCH_SIZE=32 \
MAX_EPOCH=100 \
LR=-1 \
LR_SCHEDULER_MODE=fixed \
LR_MILESTONES=45,75 \
LR_GAMMA=0.5 \
TRAIN_POOL_COUNT=8 \
PAIR_SAMPLER_ENABLE=0 \
bash run.sh
```

说明：

- 当前 `train.py` 没有 `checkpoint_select=valid_loss` 选项，所以用 `joint + JOINT_MINI_WEIGHT=0` 近似 valid-only selection。
- 更严格的做法是改代码新增 `valid_loss`，并让 clean run 不在训练过程中评估 targetmini/testing_loader。

### Clean run 后必须检查

检查 `twostage/artifacts/priors/meta.json`：

```text
stage1_prior_autotune.tune_splits 不应包含 targetmini/testing_loader/testing_loader_mini
stage1_prior_calibration.calib_splits 不应包含 targetmini/testing_loader/testing_loader_mini
stage1_prior_fit_pool.fit_splits 需与论文定义一致
stage1_robust_fit_pool.fit_splits 需与论文定义一致
```

检查 final report：

```text
selected_by 不应为 testing_loader_mini_loss(legacy)
targetmini_soft_guard 应为 false
best checkpoint 只能由 valid 或明确的 validation split 选择
```

## 最小验证命令

在项目根目录运行：

```powershell
git status --short
```

目的：记录代码是否有未提交修改。

读取主结果：

```powershell
$code = @'
import json
from pathlib import Path
p = next(Path(r'D:\fenxuan\output\finial').rglob('*0419_04-09_final_report.json'))
d = json.loads(p.read_text(encoding='utf-8'))
print(d['selected_by'])
print(d['selection_rule'])
for split, m in d['eval'].items():
    print(split, round(m['acc']*100, 3), round(m['f1']*100, 3), m['loss'])
'@
$code | python -
```

读取 prior 协议：

```powershell
$code = @'
import json
from pathlib import Path
p = Path(r'D:\fenxuan\fenxuan\2nd-EBDSC-main\twostage\artifacts\priors\meta.json')
d = json.loads(p.read_text(encoding='utf-8'))
print(d['stage1_prior_fit_pool'])
print(d['stage1_robust_fit_pool'])
print(d['stage1_prior_autotune']['tune_splits'])
print(d['stage1_prior_calibration']['calib_splits'])
'@
$code | python -
```

## 结果归档规范

每次 paper run 必须保存：

```text
command.txt
env.txt
git_status.txt
git_diff.patch
twostage/artifacts/priors/meta.json
twostage/logs/data_audit_latest.json
twostage/saved_models/*_final_report.json
twostage/saved_models/*_eval_report.json
train log
```

如果使用缓存 prior，必须明确写：

```text
Stage1 was skipped.
Prior artifact came from: <path>
Prior meta timestamp: <time>
Prior tune/calibration splits: <splits>
```

## 判定标准

一版结果可以写进论文，至少要满足：

1. targetmini 不参与 Stage1 prior tuning/calibration。
2. testing_loader 不参与 Stage1 prior tuning/calibration。
3. targetmini 不参与 checkpoint selection。
4. testing_loader 或 testing_loader_mini 不参与 checkpoint selection，除非论文明确把它定义成 validation split。
5. baseline、two-stage、+RCVG、full method 使用同一数据协议。
6. 每个表格数值能追溯到 report/log。
7. 保存 seed、命令、git 状态、prior meta。

当前 reported 0419 数值满足第 6 点，但不满足第 1、2、4 点的可证性要求。
