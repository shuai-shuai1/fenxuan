# 技术路线审查问题清单

## 结论

当前方法实现本身是连贯的，论文中的主要结构叙事也基本能对应代码。但实验协议存在高风险问题：当前可见 Stage1 prior 缓存包含 targetmini/testing_loader 参与调参和校准的证据，而 0419 主结果日志显示 Stage1 被跳过、直接使用已有 prior。若论文把 targetmini/testing_loader 定义为最终评估集，这一点必须优先修复。

严重性定义：

- P0：会直接影响论文结论可信度或构成评估污染。
- P1：会造成方法边界不清、复现实验不稳或被审稿人质疑。
- P2：表述、文档或工程一致性问题，不一定改变结果但会降低可信度。

## P0-1：Stage1 prior 缓存存在 target/test 参与调参和校准

### 问题

当前可见 prior 元信息显示：

- `stage1_prior_autotune.tune_splits = ["valid", "testing_loader_mini", "targetmini", "testing_loader"]`
- `stage1_prior_calibration.calib_splits = ["train", "valid", "testing_loader_mini", "targetmini", "testing_loader"]`

0419 主结果日志又显示：

- `Stage1 skipped (existing priors found)`

这说明 0419 训练时没有按当次命令重新构建 Stage1，而是复用了已有 prior。若复用的就是当前 `twostage/artifacts/priors/meta.json` 对应的 prior，则 targetmini/testing_loader 已经影响了 Stage1 的 prior 参数选择和校准。

### 影响

论文如果声称：

- targetmini 只用于最终测试；
- testing_loader 只用于最终测试；
- 主结果是严格 inductive / clean evaluation；

那么当前证据不支持这个结论。

### 根因

`twostage/build_priors.py` 的逻辑允许：

- `--prior_tune_use_target=1` 时把 `testing_loader_mini` 和 `targetmini` 加入 `prior_tune_splits`；
- `--prior_tune_use_testing_loader=1` 时把 `testing_loader` 加入 `prior_tune_splits`；
- prior calibration 也使用同样开关扩展 `calib_splits`。

同时 `run.sh` 和 `run_current_best_mainline.sh` 的默认/冻结配置没有把这些边界关死。

### 最小修复

重建一版 clean prior 并重跑主结果：

- `FORCE_BUILD_PRIORS=1`
- `PRIOR_TUNE_USE_TARGET=0`
- `PRIOR_TUNE_USE_TESTING_LOADER=0`
- `USE_TARGET_FOR_WEAKZONE_REF=0`
- 建议同时关闭 `targetmini` 逐 epoch 选择逻辑。

如果 clean 重跑结果明显下降，论文必须改写为 target-adaptive / transductive prior calibration 设置，并且不能把 targetmini/testing_loader 当作完全独立最终测试集。

## P0-2：checkpoint 选择使用 `testing_loader_mini_loss(legacy)`

### 问题

0419 final report 显示：

- `selected_by = testing_loader_mini_loss(legacy)`
- `checkpoint_select = mini_loss`
- `targetmini_soft_guard = false`

targetmini 没有通过 soft guard 参与 checkpoint 更新，这是好事。但 `testing_loader_mini` 仍然参与了 best checkpoint 选择。

### 影响

如果 `testing_loader_mini` 是从测试域抽出的 mini split，则最终 `testing_loader` 指标不是严格独立测试。即使 full `testing_loader` 没有直接用于 checkpoint selection，mini split 也会给模型选择提供目标域反馈。

### 最小修复

短期可用现有参数绕开：

- `CHECKPOINT_SELECT=joint`
- `JOINT_VALID_WEIGHT=1`
- `JOINT_MINI_WEIGHT=0`
- `TARGETMINI_SOFT_GUARD=0`

长期建议在 `train.py` 中新增明确的 `checkpoint_select=valid_loss`，并在 clean paper run 中不把 `testing_loader_mini` 和 `targetmini` 用于每 epoch 选择。

## P1-1：valid 被用于 prior fit 和 robust stats fit

### 问题

当前配置和 meta 显示：

- `use_valid_for_prior_fit = true`
- `use_valid_for_robust_stats = true`
- fit splits 为 `train + valid`

### 影响

这不等同于 test leakage，但 valid 不再是纯模型选择验证集。若论文用 valid 指标证明泛化能力，需要说明 valid 在 Stage1 prior/statistics 拟合中被使用。

### 最小修复

两种选择：

1. 严格实验：`USE_VALID_FOR_PRIOR_FIT=0`、`USE_VALID_FOR_ROBUST_STATS=0`。
2. 工程协议：保留 train+valid fit，但论文中把 valid 定义为 Stage1 calibration/fit pool 的一部分，不再把它作为独立验证泛化证据。

## P1-2：baseline 与当前 backbone 文件边界不清

### 问题

论文表 4-3 把 baseline 标为“无多尺度主干”，但当前 `baseline/ModernTCN.py` 已经设置：

- `USE_MULTISCALE_DW=True`
- `MULTISCALE_KERNELS=(9,21,51)`
- `MULTISCALE_FUSION="softmax"`

历史 baseline 指标可以在 `baseline/logs/baseline_2026-04-06_17-08-40.log` 中找到，数值与论文一致：

- valid Acc/F1 = 96.921/96.912
- testing_loader Acc/F1 = 79.021/78.738
- targetmini Acc/F1 = 83.015/83.167

但当前文件状态已经不是“历史单尺度 baseline”的逐文件状态。

### 影响

审稿人或复现实验者如果直接运行当前 baseline 文件，可能得到与论文 baseline 定义不同的模型。

### 最小修复

- 保存历史 baseline 代码快照或 tag。
- 在论文复现说明中明确 baseline 使用的 commit/config。
- 如果没有历史代码，至少在附录说明 baseline 结果来自 `0406_17-08` 日志，当前主干文件已被后续 multi-scale PoC 修改。

## P1-3：Stage1 不是纯无监督 prior

### 问题

代码在 HDBSCAN 聚类后，用 fit split 的 `majority label` 建立 `cluster -> class_prob` 映射。

### 影响

如果论文写成“完全无监督先验生成”，会被质疑。正确身份是：

> unsupervised clustering structure + supervised cluster-to-class soft mapping on allowed fit split.

### 最小修复

修改论文方法表述，不需要改代码。

## P1-4：0419 结果依赖缓存 Stage1，命令日志不足以证明 prior 干净

### 问题

0419 日志中虽然写了：

- `prior_tune_use_testing_loader: 0`
- `targetmini_soft_guard: 0`

但同一日志显示 Stage1 被跳过。也就是说这些当次环境变量没有真正重新作用到 prior 构建。

### 影响

仅凭 0419 日志不能证明最终 prior 未使用 testing_loader。必须看 prior 缓存的 meta，而当前 meta 显示使用过 testing_loader。

### 最小修复

每个 paper run 必须把以下文件归档到结果目录：

- `twostage/artifacts/priors/meta.json`
- `twostage/logs/data_audit_latest.json`
- train args json
- final report
- git commit hash 或完整 diff

并要求 Stage1 重建日志存在。

## P1-5：当前脚本默认值不能稳定复现 0419 主结果

### 问题

`twostage/run.sh` 默认：

- `ENABLE_RCVG=0`
- `CHECKPOINT_SELECT=joint`
- `TARGETMINI_SOFT_GUARD=1`
- `PRIOR_TUNE_USE_TARGET=1`
- `USE_TARGET_FOR_WEAKZONE_REF=1`

0419 主结果日志实际为：

- `ENABLE_RCVG=1`
- `CHECKPOINT_SELECT=mini_loss`
- `TARGETMINI_SOFT_GUARD=0`
- `USE_ATTENTION=0`
- `MultiStepLR(45,75)`

### 影响

直接运行默认脚本不等于复现论文主结果。

### 最小修复

新增一个只用于论文主结果的冻结脚本，例如：

- `twostage/run_paper_0419_clean.sh`
- `twostage/run_paper_0419_reported.sh`

两个脚本分别表示“严格 clean 协议”和“复现当前报告数值协议”，不要混用。

## P1-6：单 seed 结果缺少方差

### 问题

当前主结果基于固定 seed `3407`。论文中虽然可先报告单 seed，但如果没有多 seed 方差，方法稳定性不足。

### 影响

审稿人可能质疑：

- 是否只对当前数据划分调参；
- 多尺度/RCVG 的增益是否稳定；
- targetmini 上的提升是否偶然。

### 最小修复

至少补 3 个 seed：

- `3407`
- `2026`
- `42`

报告 mean/std。若算力不足，至少对 full method 与 baseline 做多 seed，小消融可保留单 seed并说明。

## P2-1：RCVG 表述需要更精确

### 问题

代码中的 RCVG 是 suppressive gate：

- 高 quality：少抑制；
- 低 quality：多抑制；
- 不会放大 high value dims；
- 不是学习式 attention。

### 最小修复

论文写作中避免“增强高质量先验维度”这种容易误解的表述。建议写：

> RCVG uses prior reliability to suppress unstable high value-dimension responses while preserving a lower-bound keep ratio.

## P2-2：Attention 相关文档容易误导

### 问题

`twostage/model.py` docstring 和 `twostage/README.md` 仍容易让人以为 prior-guided attention 是主线。

### 影响

论文贡献边界会混乱，尤其当前主结果 `use_attention=False`。

### 最小修复

在文档中统一改成：

- attention branch is optional / disabled in paper main run；
- main gain comes from Stage1 soft prior, RCVG, rejectable late fusion, multi-scale backbone。

## P2-3：论文结果表可对齐，但缺少完整产物链

### 问题

主结果、消融、baseline 多数数值能在日志/报告中找到。但 Transformer 的完整训练产物、历史 baseline 代码版本、Stage1 clean/protocol 元信息没有统一归档。

### 最小修复

建立 `experiments/paper_runs/`：

```text
experiments/paper_runs/
  0406_baseline/
  transformer/
  0412_two_stage_prior/
  0417_two_stage_rcvg/
  0419_full/
    command.txt
    git_status.txt
    config.env
    meta.json
    data_audit.json
    final_report.json
    eval_report.json
```

## 优先处理顺序

1. 先重跑 clean Stage1 + clean checkpoint selection。
2. 再确认 full method 在 clean 协议下的 valid/targetmini/testing_loader 指标。
3. 再用同一协议补 two-stage prior only、+RCVG、+multi-scale 消融。
4. 最后再决定论文是否保留当前 0419 数值，还是改成 clean 数值。

不要先润色论文。当前最大风险是实验协议，不是文字。

