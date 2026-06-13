# 技术路线审查与整理文档

## 结论

当前项目的真实技术路线可以写成：

> 面向复杂电磁环境下雷达脉冲序列分选的 two-stage 框架：Stage1 基于窗口级鲁棒 PDW 统计特征构建 UMAP + HDBSCAN soft prior 与 prior quality meta；Stage2 以 WVE-ModernTCN 为主分类分支，在输入表征处使用 RCVG 做质量约束，在输出端通过可拒绝 late prior fusion 将先验作为受控辅助信息注入最终 logits。

这条路线与论文主体叙事基本一致，但必须明确三个边界：

1. `attention` 不是当前主结果的核心贡献；0419 主结果中 `use_attention=False`。
2. 当前代码中的 Stage2 backbone 已是 `{9,21,51}` 三分支多尺度 ModernTCN；历史 baseline 结果来自旧实验日志，不能直接等同于当前 `baseline/ModernTCN.py` 的逐文件状态。
3. 当前可见 Stage1 prior 缓存存在 target/test 参与调参和校准的证据；若论文宣称 targetmini/testing_loader 只用于最终评估，必须重新跑干净协议或在论文中改写实验口径。

## 审查范围

- 论文：`D:\fenxuan\初稿3.docx`、`D:\fenxuan\初稿3.pdf`
- 项目：`D:\fenxuan\fenxuan\2nd-EBDSC-main`
- 关键代码：
  - `baseline/my_datastes.py`
  - `baseline/ModernTCN.py`
  - `twostage/build_priors.py`
  - `twostage/config.py`
  - `twostage/dataset.py`
  - `twostage/model.py`
  - `twostage/train.py`
  - `twostage/run.sh`
  - `twostage/run_current_best_mainline.sh`
- 关键产物：
  - `twostage/artifacts/priors/meta.json`
  - `twostage/logs/data_audit_latest.json`
  - `twostage/logs/twostage_2026-04-19_04-09-51.log`
  - `D:\fenxuan\output\finial\本文结果\*_final_report.json`
  - `D:\fenxuan\output\finial\two-stage结果\*_final_report.json`
  - `D:\fenxuan\output\finial\Two-stage + RCVG结果\*_final_report.json`
  - `baseline/logs/baseline_2026-04-06_17-08-40.log`

## 总体架构

```mermaid
flowchart LR
  A["PDW window<br/>L=1024, M=5"] --> B["Stage1 robust window statistics"]
  B --> C["Robust scaling"]
  C --> D["UMAP embedding"]
  D --> E["Optimized HDBSCAN"]
  E --> F["Class-level soft prior<br/>prior_vec [C=12]"]
  E --> G["Prior quality meta<br/>confidence / entropy / margin / noise / fallback / LCR"]
  A --> H["WVE embedding<br/>[L,M] -> [L,M,D=128]"]
  G --> I["RCVG quality gate"]
  H --> I
  I --> J["Multi-scale ModernTCN<br/>kernels 9/21/51"]
  J --> K["Main logits / anchor logits"]
  F --> L["Delta-prior MLP"]
  G --> M["Rejectable prior gate"]
  K --> N["Late fusion<br/>logits = main + g_prior * delta"]
  L --> N
  M --> N
  N --> O["Pulse-wise 12-class output"]
```

## Stage1：soft prior 构建

### 输入与窗口统计

代码事实：

- `twostage/config.py` 中 `NUM_CLASSES=12`、`WINDOW_SIZE=1024`。
- `twostage/build_priors.py` 的 `_window_feature_block` 读取 5 个 PDW 通道：`TOA/RF/PW/PA/DOA`。
- 额外构造 `PRI = diff(TOA)`，并对 `PW/PRI` 做 log 与硬裁剪。
- 每个变量使用 5 个统计量：`mean/std/q10/q50/q90`。
- 当前窗口级特征由 7 组变量组成：`TOA/RF/PW/PA/DOA/PRI/PW_PRI_ratio_log`，即 35 维。

论文对齐判断：

- 与论文中“基于 PDW 窗口鲁棒统计构建先验”的叙述一致。
- 论文若写“仅使用原始 5 个 PDW 通道统计”，应补充 PRI 与 `PW/PRI` 派生统计，否则会低估 Stage1 实际输入。

### UMAP + HDBSCAN

代码事实：

- `_fit_prior_model` 使用 UMAP：
  - `metric="euclidean"`
  - `n_components=min(10, feature_dim//2)`
  - `n_neighbors`、`min_dist` 可调
  - 可设置随机种子；固定随机种子时 UMAP 单线程
- HDBSCAN 使用：
  - `prediction_data=True`
  - `cluster_selection_method=eom/leaf`
  - `min_cluster_size` 和 `min_samples` 按候选参数与样本量动态确定
- cluster 到类别的映射不是纯无监督：代码用 fit split 的 `majority label` 统计每个 cluster 的类别分布，得到 `class_prob[cid]`。

论文对齐判断：

- “UMAP + optimized HDBSCAN soft prior”成立。
- 但不应把 Stage1 写成完全无监督分类器。更准确的写法是：无监督结构发现 + 有标签 fit split 上的 cluster-to-class soft mapping。

### prior_vec 与 quality meta

代码事实：

- `_predict_priors` 使用 `hdbscan.approximate_predict` 和 `membership_vector`。
- `prior_vec = membership_vector @ class_prob`，再做非有限值处理和行归一化。
- 派生 meta：
  - `prior_confidence`
  - `prior_entropy`
  - `prior_margin`
  - `all_noise_flag`
  - `fallback_flag`
  - `largest_cluster_ratio`
- 低质量 prior 会被回退为均匀分布。
- `twostage/dataset.py` 将 meta 组织为 `[confidence, entropy, all_noise, fallback, margin, largest_cluster_ratio]`。

论文对齐判断：

- 与论文中的 prior quality meta、fallback、entropy/margin/confidence 控制一致。
- 需要避免把 prior 描述成硬标签或强约束。代码中 prior 是 soft vector，并且有显式拒绝机制。

## Stage2：主干、RCVG 与 late fusion

### WVE 表征

代码事实：

- `baseline/my_datastes.py` 将输入 `[1024,5]` 扩展为 `[1024,5,128]`。
- 使用 `d_model=128`、`d_step=8`、`mod_max=65536`。
- `hard` 模式下对 RF/PW/PA/DOA 等通道注入随机 mask 值。

论文对齐判断：

- 可写为 WVE / value embedding 作为 Stage2 输入表征。
- 不应把 hard mask 写成 prior 控制；它是 baseline inherited stochastic masking，RCVG 才是基于 prior quality 的控制。

### Multi-scale ModernTCN

代码事实：

- `baseline/ModernTCN.py` 当前设置：
  - `USE_MULTISCALE_DW=True`
  - `MULTISCALE_KERNELS=(9,21,51)`
  - `MULTISCALE_FUSION="softmax"`
- `MultiScaleReparamLargeKernelConv` 使用多个 depthwise temporal convolution 分支。
- 分支权重为全局可学习 `branch_logits`，通过 softmax 得到。
- `Block` 要求 `large_size=max(MULTISCALE_KERNELS)=51`。

论文对齐判断：

- 论文写“三分支多尺度 ModernTCN，核大小 9/21/51，softmax 融合”与当前代码一致。
- 但 baseline 消融边界必须小心：当前共享文件已经开启多尺度，历史 baseline 日志对应的旧模型状态需要保留配置证据。

### RCVG

代码事实：

- `twostage/model.py` 在 `_apply_rcvg` 中实现 RCVG。
- 作用位置：WVE 之后、ModernTCN 主干 token 提取之前。
- 作用方式：
  - 根据 prior quality 计算高维 value-dim 的 suppress 强度。
  - 低质量 prior 时对高 value-dim 响应做更强抑制。
  - 通过 `rcvg_min_keep` 保留下界，避免过度清零。
- 0419 主结果中 `enable_rcvg=True`，参数为：
  - `rcvg_cutoff=0.70`
  - `rcvg_temp=0.12`
  - `rcvg_max_suppress=0.08`
  - `rcvg_min_keep=0.92`

论文对齐判断：

- “RCVG 根据 prior quality 调节输入表征”成立。
- 更准确地说，当前实现是 quality-conditioned suppressive gate，不是学习式放大门控，也不是逐 pulse 自适应注意力。

### Late prior fusion

代码事实：

- `model.py` 中最终融合为：
  - `delta_window = delta_prior([prior_vec, conf, entropy])`
  - `g_prior = sigmoid(gate_prior(...)) * hard_ok * quality * prior_suppress`
  - `g_prior` 被限制到 `g_prior_cap`
  - `logits = logits_main_attn + g_prior * delta_token`
- `hard_ok` 由 `all_noise/fallback/entropy` 控制。
- `prior_suppress` 由 anchor 预测与 prior top1 是否一致控制，避免高置信主干被错误 prior 拉偏。
- 0419 主结果中 `g_prior_cap=0.22`。

论文对齐判断：

- “late fusion / rejectable prior fusion / no-harm anchor”与代码一致。
- prior 不是早期拼接特征，也不是直接替换主分类器输出。

### Attention 分支

代码事实：

- `TwoStageFusionModel` 仍保留 optional prior-guided attention。
- 但 0419 主结果日志显示：
  - `use_attention: 0`
  - `use_attention: False`
- 因此最终主结果不依赖 attention。

论文对齐判断：

- 论文主体不应把 attention 写成核心方法。
- 若需要保留，可写成可选分支或历史探索，不应放在贡献点。

## 主结果配置

0419 主结果对应的关键配置：

| 项 | 值 |
|---|---|
| 实验名 | `TSF_51KS5_128D24L2R5dp_PosAll80Hr_0419_04-09` |
| 协议名 | `baseline-source-aligned` |
| seed | `3407` |
| batch size | `32` |
| LR | `0.00256` |
| scheduler | `MultiStepLR(milestones=[45,75], gamma=0.5)` |
| max epoch | `100` |
| backbone | ModernTCN, 24 layers, D=128, ffn_ratio=2 |
| multi-scale kernels | `9/21/51` |
| use_attention | `False` |
| enable_rcvg | `True` |
| best checkpoint | `*_0419_04-09_mloss.pth` |
| selected_by | `testing_loader_mini_loss(legacy)` |
| targetmini_soft_guard | `False` |
| best_infer_mode | `fused` |

## 结果整理

论文表 4-2 主对比结果：

| 方法 | valid Acc | valid F1 | targetmini Acc | targetmini F1 | testing_loader Acc | testing_loader F1 |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 92.021 | 92.018 | 77.009 | 76.326 | 61.427 | 61.769 |
| baseline | 96.921 | 96.912 | 83.015 | 83.167 | 79.021 | 78.738 |
| 本文方法 | 99.040 | 99.040 | 92.177 | 92.170 | 84.475 | 84.565 |

论文表 4-3 消融结果：

| 配置 | valid Acc | valid F1 | targetmini Acc | targetmini F1 | testing_loader Acc | testing_loader F1 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 96.921 | 96.912 | 83.015 | 83.167 | 79.021 | 78.738 |
| two-stage prior only | 97.598 | 97.603 | 88.979 | 89.058 | 82.303 | 82.422 |
| two-stage + RCVG | 98.494 | 98.492 | 90.479 | 90.462 | 83.332 | 83.404 |
| full method | 99.040 | 99.040 | 92.177 | 92.170 | 84.475 | 84.565 |

数值与现有 final report、baseline 日志基本能对齐。

## 论文可写贡献边界

可以写：

1. 基于 UMAP + optimized HDBSCAN 的窗口级 soft prior 构建。
2. prior quality meta 与 fallback/rejectable 机制。
3. RCVG：在输入表征层按 prior quality 控制高 value-dim 响应。
4. 三分支多尺度 ModernTCN：`9/21/51` depthwise temporal convolution + softmax fusion。
5. late prior fusion：prior 作为受控 residual delta，不替代主干预测。

不建议写：

1. “attention 是核心贡献”。
2. “Stage1 是纯无监督分类器”。
3. “targetmini/testing_loader 完全未参与任何模型选择或先验调参”，除非重跑干净协议。
4. “baseline 与当前 `baseline/ModernTCN.py` 完全同构”，因为当前文件已开启 multi-scale。

## 当前最大阻塞点

当前最大问题不是模型结构，而是实验协议边界：

- 0419 日志显示 Stage1 被跳过：`Stage1 skipped (existing priors found)`。
- 当前可见 `twostage/artifacts/priors/meta.json` 显示 prior autotune 使用了 `valid/testing_loader_mini/targetmini/testing_loader`。
- 同一 meta 还显示 prior calibration 使用了 `train/valid/testing_loader_mini/targetmini/testing_loader`。
- 因此，若 0419 主结果确实使用该缓存 prior，则 targetmini/testing_loader 已影响 Stage1 prior 选择和校准。

这会直接影响论文实验可信度。最小修复不是改文字，而是重建一版 clean Stage1 prior 并重跑主结果。

