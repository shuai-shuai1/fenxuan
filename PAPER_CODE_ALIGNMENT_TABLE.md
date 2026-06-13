# 论文-代码一致性对照表

## 结论

论文中的核心方法结构与当前代码大体一致：Stage1 soft prior、prior quality meta、RCVG、三分支多尺度 ModernTCN、late prior fusion 都能在代码中找到。主要不一致不在模型结构，而在实验协议：target/test 是否参与 Stage1 prior 构建与 checkpoint selection 的边界需要修正或披露。

一致性等级：

- 一致：论文说法与代码/产物直接对应。
- 基本一致：方向一致，但表述需要更精确。
- 部分一致：有实现证据，但实验边界或历史版本需要补充。
- 不一致/高风险：按当前证据不能支持论文说法。

## 方法结构对照

| 论文主张 | 代码/产物证据 | 一致性 | 审查意见 |
|---|---|---|---|
| 输入为长度 1024 的 PDW 窗口 | `twostage/config.py`：`WINDOW_SIZE=1024`；Stage1/Stage2 处理 `[1024,5]` | 一致 | 可保留。 |
| 类别数为 12 | `twostage/config.py`：`NUM_CLASSES=12`；prior_vec 校验 `[B,12]` | 一致 | 可保留。 |
| 使用 TOA/RF/PW/PA/DOA 五类 PDW 特征 | `build_priors.py` 和 `my_datastes.py` 读取 5 通道 | 一致 | 可保留。 |
| Stage1 使用窗口级鲁棒统计特征 | `_window_feature_block` 计算 mean/std/q10/q50/q90 | 一致 | 需补充实际包含 PRI 和 `PW/PRI` 派生统计。 |
| 使用 PRI 信息 | `build_priors.py` 中 `pri=np.diff(toa)`，并构造 `pri_safe` | 一致 | 论文应写清楚 PRI 是由 TOA 差分得到。 |
| 使用 `PW/PRI` 比率或类似结构统计 | `ratio_raw=pw/pri_safe`，再 log 与 clip | 一致 | 论文若没写，建议补充；这是 Stage1 prior 的重要统计来源。 |
| UMAP 降维 | `_fit_prior_model` 使用 `UMAP(...)` 和 `fit_transform` | 一致 | 可保留。 |
| optimized HDBSCAN | `_prior_tune_candidates` 与 `_fit_prior_with_optional_autotune` 搜索 HDBSCAN/UMAP 参数 | 基本一致 | “optimized”成立，但需说明优化 split 的协议；当前 target/test 参与是高风险。 |
| soft prior 是类别概率向量 | `class_prob[cid]` 和 `prior_vec = membership_vector @ class_prob` | 一致 | 可保留。 |
| Stage1 是无监督先验 | HDBSCAN 本身无监督，但 cluster-to-class 使用 `majority label` | 部分一致 | 不能写“完全无监督分类”。应写“聚类结构 + 有标签 fit split 的 soft mapping”。 |
| prior quality meta 包括 confidence、entropy、margin | `_predict_priors` 与 `dataset.py` 明确生成/读取 | 一致 | 可保留。 |
| all-noise/fallback 低质量 prior 会被抑制 | `_predict_priors` 设置 `all_noise`、`fallback`；`model.py` 使用 `hard_ok` | 一致 | 可保留。 |
| largest cluster ratio 用于 prior 质量诊断 | `largest_cluster_ratio` 写入 meta 并进入 dataset meta | 一致 | 可保留为质量诊断，不宜夸大为核心学习模块。 |
| Stage2 以 ModernTCN 为主干 | `twostage/model.py` 实例化 `ModernTCNnew` | 一致 | 可保留。 |
| WVE 表征维度 D=128 | `baseline/my_datastes.py` 默认 `pos_d=128`；0419 配置 D=128 | 一致 | 可保留。 |
| RCVG 作用在主干前 | `model.py` 在 `_extract_main_tokens` 前调用 `_apply_rcvg` | 一致 | 可保留。 |
| RCVG 依据 prior quality 调控表征 | `_apply_rcvg(x_main, quality)` | 基本一致 | 当前是 suppressive gate，不是放大门控或 attention。 |
| 三分支多尺度 ModernTCN | `baseline/ModernTCN.py`：`MULTISCALE_KERNELS=(9,21,51)` | 一致 | 对 full method 一致。 |
| 多尺度分支 softmax 融合 | `branch_logits` 经 `torch.softmax` | 一致 | 可保留。 |
| structural reparameterization 保留 | `MultiScaleReparamLargeKernelConv` 有 merge kernel 路径 | 基本一致 | 可写，但不建议作为主要实验贡献，除非有部署/推理验证。 |
| late prior fusion | `logits = logits_main_attn + g_prior * delta_token` | 一致 | 可保留。 |
| prior 不直接覆盖主干输出 | `g_prior` 受 hard_ok、quality、prior_suppress、cap 控制 | 一致 | 可强调“可拒绝/受控”。 |
| no-harm / anchor 保护 | anchor top1 与 prior top1 不一致时降低 `prior_suppress` | 一致 | 可保留。 |
| attention 是核心模块 | 0419 日志：`use_attention: False` | 不一致 | 不应作为核心贡献写。 |

## 实验结果对照

| 论文结果 | 代码/产物证据 | 一致性 | 审查意见 |
|---|---|---|---|
| baseline valid 96.921 / F1 96.912 | `baseline_2026-04-06_17-08-40.log` | 一致 | 数值可追溯。 |
| baseline targetmini 83.015 / F1 83.167 | 同上 | 一致 | 数值可追溯。 |
| baseline testing_loader 79.021 / F1 78.738 | 同上 | 一致 | 数值可追溯。 |
| Transformer valid 92.021 / targetmini 77.009 / testing_loader 61.427 | 论文源文本与提取表格有记录 | 部分一致 | 当前审查未找到完整 Transformer 训练产物；建议补归档。 |
| two-stage prior only 97.598 / 88.979 / 82.303 | `0412_09-45_final_report.json` | 一致 | 可追溯。 |
| two-stage + RCVG 98.494 / 90.479 / 83.332 | `0417_16-38_final_report.json` | 一致 | 可追溯。 |
| full method 99.040 / 92.177 / 84.475 | `0419_04-09_final_report.json` | 一致 | 数值可追溯，但协议风险需处理。 |
| full method 使用 fused inference | final report：`best_infer_mode=fused` | 一致 | 可保留。 |
| full method 不依赖 attention | 0419 日志：`use_attention: 0` | 一致 | 建议论文中明确。 |
| full method 使用 RCVG | 0419 final report：`enable_rcvg=true` | 一致 | 可保留。 |
| full method 使用 MultiStepLR(45,75) | 0419 final report 与日志 | 一致 | 属于训练策略，不应写成方法贡献。 |

## 消融边界对照

| 消融项 | 当前证据 | 一致性 | 风险 |
|---|---|---|---|
| baseline 无 Stage1 prior | baseline 日志来自单阶段训练 | 一致 | 需要保留旧 baseline 代码/配置。 |
| two-stage prior only | 0412 report 中无 RCVG gate_config | 基本一致 | 需确认当时 backbone 是否单尺度/多尺度，避免与后续代码混淆。 |
| +RCVG | 0417 report 中 `enable_rcvg=true`，scheduler 为 StepLR | 一致 | 与 full method 不只差 RCVG，训练策略也有差异，写消融时需谨慎。 |
| +multi-scale full | 0419 当前 backbone 启用 multi-scale，结果最高 | 基本一致 | 0419 相比 0417 同时改变了 MultiStepLR 和多尺度，严格 one-factor 证据不足。 |
| targetmini 提升 1.698 来自多尺度 | 表格差值 92.177-90.479 | 部分一致 | 差值成立，但不是纯 one-factor，因 0419 还变更了 scheduler/训练设置。 |
| testing_loader 提升 1.143 来自多尺度 | 表格差值 84.475-83.332 | 部分一致 | 同上，建议重跑只替换 multi-scale 的对照。 |

## 数据协议对照

| 论文/应有口径 | 当前证据 | 一致性 | 处理建议 |
|---|---|---|---|
| targetmini 只用于最终评估 | `targetmini_soft_guard=false`，但 Stage1 meta 使用 targetmini tune/calib | 不一致/高风险 | 必须重跑 clean prior 或改写为 target-adaptive 设置。 |
| testing_loader 只用于最终评估 | final selection 未直接用 full testing_loader，但 Stage1 meta 使用 testing_loader tune/calib | 不一致/高风险 | 同上。 |
| testing_loader_mini 可用于模型选择 | final report `selected_by=testing_loader_mini_loss(legacy)` | 部分一致 | 如果它是 validation split，需要论文定义；若来自测试域，则不 clean。 |
| valid 是验证集 | meta 显示 valid 用于 prior fit 和 robust stats fit | 部分一致 | 论文需说明 valid 的角色，或改成只用 train fit。 |
| Stage1 当次按配置重建 | 0419 日志显示 Stage1 skipped | 不一致/高风险 | paper run 必须强制重建并归档 meta。 |

## 建议论文改写点

### 方法部分

推荐写法：

> Stage1 first extracts robust window-level statistics from PDW windows, including TOA/RF/PW/PA/DOA, PRI derived from adjacent TOA differences, and a log-clipped PW/PRI ratio. UMAP and HDBSCAN are then used to discover window-level structural clusters. The cluster-to-class soft mapping is estimated on the allowed fit split, yielding a class-level soft prior and reliability meta features.

避免写法：

> Stage1 unsupervisedly predicts radar classes.

### RCVG 部分

推荐写法：

> RCVG uses prior reliability to suppress unstable high value-dimension responses before the temporal backbone, with a lower-bound keep ratio to avoid destructive masking.

避免写法：

> RCVG learns an attention mask to enhance reliable dimensions.

### Attention 部分

推荐写法：

> The optional prior-guided attention branch is disabled in the main reported run; the reported gains are attributed to soft prior construction, reliability-controlled gating, rejectable late fusion, and the multi-scale ModernTCN backbone.

避免写法：

> The proposed attention module is the key reason for the improvement.

### 实验部分

如果不重跑 clean 协议，不能写：

> targetmini and testing_loader are only used for final evaluation.

如果重跑 clean 协议并通过检查，可以写：

> During model selection and prior construction, targetmini and testing_loader are excluded. They are used only for final reporting.

## 最终判定

| 模块 | 可否写入论文主线 | 条件 |
|---|---|---|
| UMAP + HDBSCAN soft prior | 可以 | 说明 label-assisted cluster mapping。 |
| prior quality meta | 可以 | 保持 soft/rejectable 表述。 |
| RCVG | 可以 | 写成 suppressive reliability gate。 |
| late prior fusion | 可以 | 强调受控 residual delta。 |
| multi-scale ModernTCN | 可以 | 补充更严格 one-factor 消融更好。 |
| attention | 不建议作为贡献 | 主结果关闭。 |
| 当前 0419 指标 | 暂不建议作为 clean final | 先修复 prior/cache/selection 协议。 |

