# PROJECT_TECHNICAL_AUDIT

> 审查日期：2026-04-23  
> 审查范围：`D:\fenxuan\fenxuan\2nd-EBDSC-main` 当前工作区真实代码状态  
> 目标：为后续 Claude Code / 论文助手 / 代码助手提供长期可复用的项目技术地图、参数说明书和流程索引

---

## 快速索引

- 想看项目方法身份与主线定位：看“1. 项目目标与主线方法身份”
- 想快速定位代码文件职责：看“2. 代码目录与关键文件职责”
- 想看真实执行链路：看“3. 真实执行流程”
- 想看 `TwoStageFusionModel`：看“4. 核心模型：TwoStageFusionModel”
- 想看 `ModernTCNnew` / 当前 backbone：看“5. Backbone：ModernTCN / ModernTCNnew”
- 想看 Stage1 prior 构建：看“6. Stage1：prior 构建链路”
- 想看融合、RCVG、anchor-safe：看“7. Stage2：融合、RCVG、anchor-safe 机制”
- 想看数据与窗口生成：看“8. 数据、数据集与窗口生成”
- 想看训练入口与策略：看“9. 训练入口与关键训练策略”
- 想看评估与 postrun：看“10. 评估与后处理分析”
- 想查默认参数与主线配置：看“11. 参数总表与默认/主线配置”
- 想写论文方法部分：看“12. 论文写作可用事实 / 慎写内容 / 不应夸大内容”
- 想改某个模块：看“13. 修改定位指南”
- 想避免误读和踩坑：看“14. 风险点与易误读点”

---

## 审查原则与事实分层

### 事实分层

本文件按以下优先级认定事实：

1. **代码事实优先**：`train.py / build_priors.py / model.py / dataset.py / baseline/ModernTCN.py` 等。
2. **生成物其次**：`saved_models/*_final_report.json`、`logs/data_audit_latest.json`、`artifacts/priors/meta.json`。
3. **项目内文档再次**：`twostage/docs/CURRENT_BEST.md`、`twostage/docs/MAINLINE_FREEZE.md`、README。
4. **项目外部快照最后**：例如 `D:\fenxuan\output\4.18结果\...0417_16-38_final_report.json`。

### 当前审查中确认的关键分层结论

- 当前 Stage2 真正导入的 backbone 文件是 `baseline/ModernTCN.py`，由 `twostage/model.py` 直接导入。
- 当前 `baseline/ModernTCN.py` 已经不是历史单大核版本，而是**开启了 MultiScale PoC** 的版本。
- 因此：
  - **当前代码事实** 更接近 `twostage/docs/CURRENT_BEST.md` 所描述的 `0419_04-09` 多尺度主线。
  - **历史 `0417_16-38` 结果** 是一个清晰的强基线快照，但**不再与当前 `baseline/ModernTCN.py` 逐文件一致**。
- 根目录 `README.md`、`twostage/run_current_best_mainline.sh`、`twostage/docs/MAINLINE_FREEZE.md` 都包含明显的**历史冻结信息**，不能直接当作当前唯一主线事实。

### 后续助手必须先区分的三类对象

1. **当前代码状态**：今天这份仓库里的真实实现是什么。
2. **当前仓库文档声称的 current best**：目前是 `0419_04-09`。
3. **历史稳定快照**：例如 `0417_16-38`、`0411_02-01`、`0418_14-21` 等。

如果后续问题不先区分这三者，极容易把“当前代码”“旧结果”“冻结脚本”混为一谈。

---

# 1. 项目目标与主线方法身份

## 1.1 项目解决的问题

该项目面向**复杂电磁条件下的雷达信号智能分选**。输入是按窗口组织的雷达脉冲描述序列（PDW-like features，当前主要使用 5 个通道：`TOA/RF/PW/PA/DOA` 或其变体），目标是在强混叠、复杂域偏移和目标域差异存在的情况下，对窗口内每个时间位置进行 12 类逐 token 分类。

## 1.2 整体方法范式

当前项目的真实方法范式是：

- **two-stage**
- **prior-guided**
- **baseline-like temporal conv backbone + rejectable late fusion**

更具体地说：

1. **Stage1** 用 UMAP + HDBSCAN 在窗口级 robust features 上构建 soft prior。
2. **Stage2** 用 baseline-like ModernTCN 主干提取主 token 表征。
3. prior 不是硬约束，而是通过 gate 以**可拒绝**的方式影响 Stage2。
4. 当前代码中还存在一个**可选 prior-guided attention 分支**，但它是可关闭的，且强结果并不都依赖它。

## 1.3 当前项目的方法身份应该怎么写

比较稳妥的技术身份表述是：

> 一个以 baseline-like ModernTCN 为主干、以 Stage1 soft prior 为辅助信号、通过 rejectable late fusion 与可选 prior-guided attention 提升稳健性的 two-stage 雷达信号分选框架。

如果描述当前代码状态，还应再补一句：

> 当前 `baseline/ModernTCN.py` 已包含一个最小多尺度 backbone PoC：`{9,21,51}` 并行 depthwise 时序卷积 + 全局 softmax 融合 + structural reparam 保留。

## 1.4 不应该把项目误写成什么

不应误写成：

- 纯 attention 模型
- 纯聚类模型
- 纯 Stage1 prior 模型
- 从零开始的全新 backbone 架构
- 仅靠 pair sampler 或某个工程训练技巧取得提升的系统

## 1.5 当前主线与可选分支的边界

### 当前主线中的核心组件

- `baseline/my_datastes.py` 中的 **WVE（Wide-Value Embeddings）**
- 高 value-dim masking / hard sample mining
- Stage1 robust feature + UMAP/HDBSCAN soft prior
- Stage2 main backbone
- prior sanitize
- quality / hard_ok / prior_suppress / rejectable late fusion
- `testing_loader_mini` 参与 best checkpoint 选择的 baseline-source-aligned 协议

### 存在但不一定属于当前主线收益来源的组件

- prior-guided attention 分支
- pair sampler
- `mix_data_pos_all_PRI.py`
- `mix_data_pos_all_manual.py`
- baseline 的 Transformer / iTransformer / TimesNet 入口
- 各类 `run_*.sh` 对实验流程的保护壳

---

# 2. 代码目录与关键文件职责

## 2.1 顶层目录真实状态

当前仓库实际可见的关键目录主要是：

- `baseline/`
- `twostage/`
- `训练数据集/`
- `验证数据集/`

需要特别注意：

- 根目录 `README.md` 仍提到 `two_stage/`、`orchestrator/`、`outputs/`，但这些**不是当前树上的实际目录结构**。
- 当前真实主目录名称是 `twostage/`，不是 `two_stage/`。

## 2.2 主线文件职责总表

### Twostage 主线

| 文件 | 角色 | 主要输入/输出 | 直接耦合 | 修改时优先看什么 |
|---|---|---|---|---|
| `twostage/train.py` | Stage2 训练主入口 | 输入：缓存 windows + priors；输出：ckpt、loss 曲线、final_report | `dataset.py`、`model.py`、`utils.py`、`config.py` | 改训练策略、scheduler、best checkpoint 规则、pair sampler、early stop |
| `twostage/eval.py` | Stage2 独立评估入口 | 输入：checkpoint；输出：eval_report + confusion fig | `dataset.py`、`model.py`、`utils.py` | 改离线评估逻辑、推理模式、eval 参数复现 |
| `twostage/model.py` | `TwoStageFusionModel` 实现 | 输入：`x_main/prior_vec/prior_meta`；输出：fused logits 和 aux | `baseline/ModernTCN.py`、`config.py` | 改融合逻辑、RCVG、attention、gate、prior sanitize |
| `twostage/dataset.py` | 缓存数据加载与 prior 包装 | 输入：`artifacts/windows`、`artifacts/priors`；输出：`TwoStageDataset` / DataLoader | `baseline/my_datastes.py`、`config.py`、`utils.py` | 改 prior_meta 组织、split 加载、WVE 与 learnable_emb 切换 |
| `twostage/config.py` | 常量与路径中心 | 输入：无；输出：全局常量与路径解析 | 所有 twostage 主文件 | 改 split 大小、Stage1 gate/weakzone/pri_bin1 默认值、路径 |
| `twostage/build_priors.py` | Stage1 全流程入口 | 输入：原始 txt 数据；输出：windows、priors、audit、train pools | `config.py`、`utils.py`、`baseline/mix_data_pos_all.py` | 改窗口生成、Stage1 特征、prior 构建、校准、质量门 |
| `twostage/postrun_auto_analysis.py` | 训练后自动分析与图包 | 输入：final_report、ckpt、data_audit；输出：analysis bundle | `eval.py`、`dataset.py`、`model.py`、`utils.py` | 改 postrun 报告、回归门、paper-ready 图表 |
| `twostage/utils.py` | 通用工具 | seeds、json、plot、entropy、margin | `build_priors.py`、`train.py`、`eval.py`、`postrun_auto_analysis.py` | 改通用统计与画图工具 |
| `twostage/run.sh` | 一键串 Stage1 + Stage2 | 输入：环境变量；输出：调用 build_priors + train | `build_priors.py`、`train.py` | 改一键执行默认口径 |

### Baseline 依赖层

| 文件 | 角色 | 主要输入/输出 | 直接耦合 | 修改时优先看什么 |
|---|---|---|---|---|
| `baseline/ModernTCN.py` | Stage2 backbone 源文件 | 输入：WVE 后序列或 raw 序列；输出：逐 token logits | `twostage/model.py` | 改 backbone 结构、block、structural reparam |
| `baseline/my_datastes.py` | WVE + masking 数据集实现 | 输入：窗口 `[L,5]`；输出：`[L,5,128]` 或 raw normalized tensor | `twostage/dataset.py`、`baseline/tcn_pos_all.py` | 改 WVE、value-dim masking、learnable_emb 输入格式 |
| `baseline/my_datastes_old.py` | 旧版 dataset 逻辑 | 同上 | 历史参考 | 仅在追溯旧行为时看 |
| `baseline/mix_data_pos_all.py` | 当前 Stage1 默认窗口生成器 | 输入：原始 txt DataFrame；输出：混合窗口样本 | `twostage/build_priors.py`、`baseline/tcn_pos_all.py` | 改 TOA 版窗口生成与重采样 |
| `baseline/mix_data_pos_all_PRI.py` | PRI 变体窗口生成器 | 输入：原始 txt；输出：PRI 版窗口样本 | `baseline/tcn_pos_all.py` | 改 PRI 版 baseline 对照 |
| `baseline/mix_data_pos_all_manual.py` | manual interleave 变体 | 输入：原始 txt；输出：手工归一化/交织窗口 | `baseline/tcn_pos_all.py` | 改手工构造 baseline 分支 |
| `baseline/my_tools.py` | baseline 训练工具库 | checkpoint、loss plot、confusion、TSNE 等 | `baseline/tcn_pos_all.py` | 改 baseline 老脚本工具 |
| `baseline/tcn_pos_all.py` | baseline 训练入口 | 输入：baseline 数据生成 + dataset + backbone；输出：baseline ckpt/report | baseline 全套 | 做 baseline 重跑或对照时看 |

### 文档与辅助脚本层

| 文件 | 角色 | 说明 |
|---|---|---|
| `README.md` | 根级工作区说明 | **部分已过期**，目录名与当前树不完全一致 |
| `baseline/README.md` | baseline 方法说明 | 更像方法/竞赛说明，不是当前 two-stage 执行事实源 |
| `twostage/README.md` | twostage 最简说明 | 指出 Stage1/Stage2 方法身份与 run.sh 一键入口 |
| `twostage/docs/CURRENT_BEST.md` | 当前仓库自述的 current best | 当前写的是 `0419_04-09` |
| `twostage/docs/MAINLINE_FREEZE.md` | 历史冻结说明 | **已标明 deprecated / archived** |
| `twostage/run_current_best_mainline.sh` | 冻结旧主线复现实验脚本 | 不应直接当当前唯一主线 |
| `twostage/run_postrun_auto.sh` | postrun 包装脚本 | 等待训练完成后跑 `postrun_auto_analysis.py` |
| `twostage/run_e1_pair_sampler_guarded.sh` | pair sampler 侧支实验脚本 | Guarded E1 实验，不是默认主线 |
| `twostage/run_stage13_plan.sh` | 老阶段化 orchestration 脚本 | 体现某一历史口径，不是当前唯一标准 |

## 2.3 各关键文件详细说明

### `twostage/train.py`

这是当前 Stage2 的**真正训练入口**。它负责：

- 解析训练参数
- 构建 `train/valid/testing_loader_mini/testing_loader/targetmini` DataLoader
- 实例化 `TwoStageFusionModel`
- 配置 optimizer / scheduler / amp / grad clipping
- 维护 best checkpoint 选择
- 可选 pair sampler
- 训练过程中保存 `*_mloss.pth`、`*_cp-*.pth`、`*_final_report.json`

直接耦合：

- `dataset.py`：决定训练/评估时喂给模型的数据格式
- `model.py`：决定 forward 行为
- `config.py`：提供默认 attention 开关和路径
- `utils.py`：画图、保存 json、seed

如果以后想改：

- **checkpoint 选择**：先看这里
- **scheduler / lr 逻辑**：先看这里
- **pair sampler**：先看这里
- **loss 组合**：先看这里

### `twostage/eval.py`

这是独立评估入口，用给定 checkpoint 对 `valid/testing_loader/targetmini` 三个 split 做评估，并输出：

- `saved_figs/*.png`
- `saved_models/*_eval_report.json`

直接耦合：

- `dataset.py`
- `model.py`
- `utils.py`

特别注意：

- `eval.py` 的默认参数**并不完全等于** `train.py` 默认参数。
- 最明显的差异是 `eval.py` 默认 `enable_rcvg = 0`，而 `train.py` 默认是 `1`。
- 因此如果直接手工跑 `eval.py` 而不带训练时同样的 gate/RCVG 参数，**结果可能与训练时 final_report 不完全一致**。

### `twostage/model.py`

这是当前 two-stage 方法的核心实现文件。`TwoStageFusionModel` 定义了：

- 主 backbone 路径
- prior sanitize
- quality 计算
- RCVG
- anchor path
- 可选 attention path
- rejectable late fusion

如果以后想改：

- **融合公式**
- **gate_prior / gate_attn**
- **prior_suppress**
- **RCVG**
- **prior sanitize / reliability**

都应先看这里。

### `twostage/dataset.py`

这个文件不是原始数据生成器，而是**Stage2 的缓存加载层**。它做三件事：

1. 从 `artifacts/windows/` 读取已经生成好的 split 数据。
2. 从 `artifacts/priors/` 读取对应 split 的 soft prior。
3. 调用 baseline 的 `my_datastes.py`，把原始 5 维窗口再转换为 WVE 表示或 learnable_emb 输入。

它还负责把 prior 信息整理为：

- `prior_vec`: `[N, 12]`
- `prior_meta`: `[N, 6]`

`prior_meta` 的列顺序是：

1. `prior_confidence`
2. `prior_entropy`
3. `all_noise_flag`
4. `fallback_flag`
5. `prior_margin`
6. `largest_cluster_ratio`

### `twostage/config.py`

这是全局常量文件。当前所有 Stage1 默认超参数、split 大小、路径解析都集中在这里。  
后续如果要改：

- split 窗口数量
- Stage1 robust feature 默认值
- pri_bin1 / weakzone / quality gate 默认阈值
- 输出路径

先看这个文件。

### `twostage/build_priors.py`

这是 Stage1 的真正总入口，负责从原始 txt 到先验缓存的全部流程。它是整个工程里最复杂的单文件之一，内容包括：

- raw txt 读入
- 窗口生成
- Stage1 35 维 robust feature 提取
- robust scaling
- UMAP + HDBSCAN prior model
- autotune
- calibration
- `pri_bin=1` 专项增强
- weak-zone backfill
- Stage1 quality gate
- train pool 生成
- windows/priors/meta/audit 保存

如果以后要改：

- **Stage1 prior 是怎么来的**
- **质量门为什么过/不过**
- **targetmini / testing_loader_mini prior 为什么变差**

一定先看这个文件。

### `twostage/postrun_auto_analysis.py`

这是后处理分析文件，不直接参与训练收敛，但会生成比较适合论文或实验记录的分析包，包括：

- loss 曲线 raw / smooth
- 各 split confusion matrix
- per-class metrics
- top-k confusion pairs
- 与 4.11 stable run 的对照 diff
- regression guard 结果
- `analysis_report.json`
- `summary.txt`

它是**实验整理器**，不是训练主线的一部分。

### `baseline/ModernTCN.py`

这是当前 Stage2 backbone 的真实来源文件。  
注意两点：

1. `twostage/model.py` 直接 `from ModernTCN import ModernTCNnew`。
2. 当前这份文件**已经不是历史原始 baseline**，而是引入了 MultiScale PoC 的版本。

因此以后任何关于“当前主干长什么样”的问题，都应先看这个文件，而不是旧报告或旧论文草稿。

### `baseline/my_datastes.py`

这是 WVE 与 masking 的关键实现文件。  
Two-stage 当前的输入并不是简单原始数值，而是这里在 `__getitem__` 里把 `[L,5]` 转成 `[L,5,128]` 的 wide-value embedding。

如果以后想改：

- WVE 的维度设计
- 高维 masking 策略
- `hard=80` 的具体含义
- `fmask = r/m/c`

先看这里。

### `baseline/my_datastes_old.py`

这是旧版 dataset 实现。和当前 `my_datastes.py` 最主要的差别是：

- `f_mask` 逻辑是硬写在类内部的
- `woEmb` 路径更老、更简单

它更适合用于“追溯旧行为”，不应当作当前主线入口。

### `baseline/mix_data_pos_all.py`

这是当前 Stage1 默认使用的数据生成器。  
`build_priors.py` 明确 `import mix_data_pos_all as mixmod`，所以：

- 默认 first channel 是 `TOA`，不是 `PRI`
- 当前 Stage1 主线窗口构建逻辑来源于这个文件

### `baseline/mix_data_pos_all_PRI.py`

这是 baseline 里的 PRI 变体数据生成器。  
它**存在于仓库中**，但当前 two-stage 主线的 `build_priors.py` 没有默认调用它。

### `baseline/mix_data_pos_all_manual.py`

这是手工构造 interleave / mod-normalize 的另一套数据生成逻辑。  
当前 two-stage 主线也**没有默认调用**。

### `baseline/my_tools.py`

这是 baseline 老训练脚本使用的工具库。  
current twostage 主线不用它；current twostage 主线用的是 `twostage/utils.py`。

### `baseline/tcn_pos_all.py`

这是 baseline 的训练脚本，保留了：

- baseline 数据生成路径
- baseline `ModernTCNnew` 训练
- Transformer / iTransformer / TimesNet 对照入口

它对理解 baseline 来源很有帮助，但不是 current twostage 主入口。

---

# 3. 真实执行流程（数据 → Stage1 → Stage2 → 训练 → 评估 → 分析）

## 3.1 主流程图式说明

```text
原始 txt 数据
  -> build_priors.py
    -> 生成 train / valid / testing_loader_mini / targetmini / testing_loader 窗口
    -> 提取 Stage1 robust features
    -> robust scaling
    -> UMAP + HDBSCAN 构建 global prior
    -> optional autotune / calibration / pri_bin1 / weakzone
    -> 保存 windows + priors + meta + data_audit + train_pools
  -> dataset.py
    -> 读取 windows / priors
    -> 调用 baseline/my_datastes.py 生成 WVE 或 raw 输入
  -> train.py
    -> 构建 TwoStageFusionModel
    -> 训练并选择 best checkpoint
    -> 保存 final_report
  -> eval.py
    -> 用 checkpoint 独立评估
  -> postrun_auto_analysis.py
    -> 生成回归检查、混淆矩阵、summary、analysis_report
```

## 3.2 从原始数据到窗口缓存

Stage1 入口是 `twostage/build_priors.py`。若不显式传入 `--train_data_dir / --test_data_dir`，它会通过 baseline 的 `mix_data_pos_all.py::read_dfs()` 读取默认目录下的 txt：

- 训练集：`训练数据集`
- 验证/目标域集：`验证数据集`

### 当前真实 split 生成方式

`build_priors.py::_generate_windows()` 生成五个 split：

- `train`
- `valid`
- `testing_loader_mini`
- `targetmini`
- `testing_loader`

具体生成逻辑：

- `train = mix_data_gen(df_list, TRAIN_SIZE1, TRAIN_SIZE2, ...)`
- `valid = mix_data_gen(df_list, VALID_SIZE1, VALID_SIZE2, ...)`
- `testing_loader_mini = target_domain_data_gen(test_df_list[2], TESTING_MINI_SIZE1, TESTING_MINI_SIZE2, ...)`
- `targetmini = target_domain_data_gen(test_df_list[2], TARGETMINI_SIZE1, TARGETMINI_SIZE2, ...)`
- `testing_loader =` 对 `test_df_list` 中每个文件做**顺序非重叠**的 full-window 切分

默认 split 数量来自 `config.py`：

- `TRAIN_SIZE1 = 100`
- `TRAIN_SIZE2 = 100`
- `VALID_SIZE1 = 20`
- `VALID_SIZE2 = 50`
- `TESTING_MINI_SIZE1 = 20`
- `TESTING_MINI_SIZE2 = 50`
- `TARGETMINI_SIZE1 = 10`
- `TARGETMINI_SIZE2 = 100`

### 一个重要事实

`testing_loader_mini` 与 `targetmini` 都来自 `test_df_list[2]`，只是抽样规模不同；  
而 `testing_loader` 是所有 test/valid 文件的 full-window 顺序拼接。

这意味着：

- `testing_loader_mini` 是**训练时 best checkpoint 选择的关键 split**
- `targetmini` 是更靠近目标域的小集，常被用作 soft guard 或最终展示
- `testing_loader` 才是更完整的 full evaluation

## 3.3 Stage1 真实处理链

Stage1 在 `build_priors.py` 中依次做：

1. 原始窗口生成
2. 35 维 robust feature 提取
3. complexity / domain bin 计算
4. train split 的分层抽样标签构建
5. 把 canonical `train` split 按抽样结果重写
6. robust scaling
7. UMAP + HDBSCAN global prior fit
8. prior autotune
9. prior calibration
10. `pri_bin=1` 专项增强
11. weak-zone backfill
12. Stage1 quality gate
13. train pools 生成
14. windows / priors / meta / audit 保存

## 3.4 Stage2 真实训练链

Stage2 入口是 `twostage/train.py`。它实际执行：

1. 用 `dataset.py` 读取 Stage1 产出的 caches
2. 用 `baseline/my_datastes.py` 做 WVE / masking 或 raw 输入整理
3. 构建 `TwoStageFusionModel`
4. 在每个 epoch 开头先评估 `valid + testing_loader_mini + targetmini`
5. 基于 `checkpoint_select` 与 `best_mode_policy` 选择本轮 active mode
6. 必要时应用 `fused_prefer near-tie` 规则
7. 如 best score 改善，则保存 `*_mloss.pth`
8. 再进入该 epoch 的训练 batch loop
9. 周期性保存 `*_cp-*.pth`
10. 结束后再加载 best checkpoint，对 `valid/testing_loader/targetmini` 生成 official `final_report`

## 3.5 推理/评估模式

Stage2 实际存在三套输出：

- `anchor`
- `attn`
- `fused`

但对外常用两种 active mode：

- `anchor`
- `fused`

`attn` 更多是中间链路诊断值。

### `best_infer_mode`

最终 eval 会根据 checkpoint 中保存的 `best_infer_mode` 决定 active mode。  
也就是说：

- 最终 official report 不是“永远 fused”
- 而是“按 best checkpoint 选择时记录下来的 infer mode”

## 3.6 postrun 分析链

`postrun_auto_analysis.py` 会：

- 找到最新 final_report
- 回读 best checkpoint / final checkpoint
- 重新评估 best checkpoint
- 输出混淆矩阵、loss 图、error analysis、regression guard
- 可选与 `0411_02-01` stable reference 做对比

它是**分析层**，不是训练协议本体。

## 3.7 目录产物职责边界

### `twostage/artifacts/windows/`

- 缓存 split 的 `*_inputs.npy`
- 缓存 split 的 `*_targets.npy`
- `split_meta.json`
- `train_sampling_tags.npz`
- `train_pools/pool_XX/`

### `twostage/artifacts/priors/`

- 各 split 的 `*_priors.npz`
- `meta.json`
- `prior_cache_meta.json`

### `twostage/logs/`

- `twostage_*.log`：run.sh 级别日志
- `two_stage_train_*.log`：train.py 级别日志
- `data_audit_*.json` / `data_audit_latest.json`：Stage1 审计结果

### `twostage/saved_models/`

- `*_mloss.pth`：best checkpoint
- `*_cp-*.pth`：周期或 final checkpoint
- `*_final_report.json`：官方 final report
- `*_eval_report.json`：独立 eval 输出

### `twostage/saved_figs/`

- loss 曲线
- confusion matrix
- eval figure

### `twostage/artifacts/experiments/`

- postrun_auto_analysis 或实验脚本归档出的分析包

---

# 4. 核心模型：TwoStageFusionModel

## 4.1 方法身份

`TwoStageFusionModel` 定义在 `twostage/model.py`。其 docstring 明确给出方法身份：

1. baseline-like backbone 产生 main token features
2. prior-guided attention 增强 Stage2 主分类链（可选）
3. soft prior bias 通过 rejectable reliability gate 进行 late fusion

其核心公式在代码中是：

```text
logits_fused = logits_main_attn + g_prior * delta_prior
```

## 4.2 输入输出接口

### 输入

- `x_main`
  - `stem=False` 时：`[B, L, M, D]`
  - `stem=True` 时：`[B, L, M]`
- `prior_vec`: `[B, NUM_CLASSES]`
- `prior_meta`: `[B, 4+]`

当前 two-stage 主线里，常见输入是：

- `x_main = [B, L, 5, 128]`
- `prior_vec = [B, 12]`
- `prior_meta = [B, 6]`

### 输出

- 默认返回 `logits`
- `return_aux=True` 时返回：
  - `logits`
  - `logits_anchor`
  - `logits_main_attn`
  - `g_prior`
  - `g_attn`

## 4.3 forward 真实链路

### 第一步：校验与 sanitize

先执行：

- `_validate_prior_inputs`
- `_sanitize_prior_inputs`

`_sanitize_prior_inputs` 做的是**硬安全锚点**：

- 非有限 prior 值会被中和成均匀分布
- 非法 meta 会被修正
- 损坏 prior row 会被 fallback

这一步对论文写作很重要，因为它说明 prior 不是无条件可信输入，而是先经过安全清洗。

### 第二步：从 prior_meta 计算 reliability

`_compute_reliability_from_meta()` 从 `prior_meta` 中取出：

- `conf`
- `ent`
- `all_noise`
- `fallback`
- `margin`（如果有第 5 列）

再构造：

- `hard_ok`
- `quality`

当前定义：

- `hard_ok = (all_noise < 0.5) & (fallback < 0.5) & (ent < entropy_off_threshold)`
- `quality_conf = conf * (1 - ent)`
- `quality_mix = w_conf * quality_conf + w_margin * margin`
- `quality = 0` 或 `quality_floor + (1-quality_floor)*quality_mix`

### 第三步：RCVG

`_apply_rcvg()` 在 current code 中只作用于：

- `stem=False`
- `x_main.ndim == 4`
- 即 **WVE 输入路径**

RCVG 的位置是：

```text
prior sanitize
  -> quality / hard_ok
  -> RCVG
  -> _extract_main_tokens()
```

这与后续主干分离得非常清楚，不能把它误写成 backbone 内部机制。

### 第四步：主 backbone token 提取

`_extract_main_tokens()` 调用 `self.main_model.stages(x_emb)`，即调用 `baseline/ModernTCN.py` 中的 `ModernTCNnew` backbone stage。

输出 token 形状：

- `tokens_main: [B, L, M*D]`

当前主线下就是：

- `[B, L, 640]`

### 第五步：anchor path

anchor path 是：

```text
tokens_main -> classificationhead -> logits_main_anchor
```

然后代码会在 `torch.no_grad()` 下计算：

- `anchor_prob`
- `anchor_conf`
- `anchor_cls`
- `prior_cls`
- `agree`
- `prior_suppress`

这里的 `prior_suppress` 很关键：

- 若 anchor 与 prior 一致，优先保留 prior 影响
- 若 anchor 很自信且与 prior 不一致，则抑制 prior 影响

这体现的是 **anchor-safe / no-harm** 思想。

### 第六步：可选 prior-guided attention path

当 `use_attention=True` 时才创建并启用：

- `prior_to_tokens`
- `prior_guided_attn`
- `attn_post_norm`
- `gate_attn`

输入给 attention gate 的是：

- `gate_in = [prior_vec, prior_meta[:,:4]]`

attention 分支逻辑是：

1. 用 `gate_attn` 生成 `g_attn_learned`
2. 与 `hard_ok / quality / prior_suppress_attn` 相乘
3. 裁剪到 `[g_attn_floor, g_attn_cap]`
4. 把 prior 映射成 `num_prior_tokens` 个 token
5. 对 `tokens_main` 做 prior-guided cross-attention
6. 得到 `tokens_attn`

如果 `use_attention=False`：

- `g_attn = 0`
- `tokens_attn = tokens_main`

也就是说，attention 分支**在代码里存在**，但**在关闭时不参与当前主链收益**。

### 第七步：rejectable late fusion

late fusion 分支由两个模块构成：

- `delta_prior`
- `gate_prior`

其中：

- `delta_prior` 的输入是 `[prior_vec, conf, ent]`
- `gate_prior` 的输入是 `[prior_vec, prior_meta[:,:4]]`

代码先生成：

- `delta_window -> delta_token`
- `g_prior_learned`
- `g_prior = g_prior_learned * hard_ok * quality * prior_suppress`

再做：

```text
prior_delta = g_prior * delta_token
logits = logits_main_attn + prior_delta
```

这就是当前项目最核心的 rejectable late fusion 公式。

## 4.4 关键变量解释

| 变量 | 位置 | 作用 |
|---|---|---|
| `gate_prior` | `model.py` | 学习 prior bias 分支的强度 |
| `delta_prior` | `model.py` | 把 window-level prior 映射成类别偏置 |
| `g_attn` | `model.py` | 控制 prior-guided attention 分支强度 |
| `quality` | `model.py` | 从 prior_conf / entropy / margin 组合出的软质量分数 |
| `hard_ok` | `model.py` | 对明显不可信 prior 的硬门 |
| `prior_suppress` | `model.py` | 当 anchor 与 prior 冲突且 anchor 置信高时，抑制 prior |
| `all_noise_flag` | Stage1 -> dataset -> model | 表示该 prior 基本无有效聚类支撑 |
| `fallback_flag` | Stage1 -> dataset -> model | 表示该 prior 被回退为近均匀或不可信状态 |
| `largest_cluster_ratio` | Stage1 -> dataset | 反映聚类塌缩风险；当前 Stage2 forward **不直接使用** |

## 4.5 当前真正影响主线结果的模块

如果看 current code + current strong results，真正影响主线结果的通常是：

- backbone 主链
- WVE + masking
- Stage1 prior 质量
- quality / hard_ok / prior_suppress / gate_prior
- RCVG（在启用的 run 中）
- checkpoint 选择策略

## 4.6 存在但不一定是当前主线收益来源的模块

- attention 分支
- pair sampler
- `largest_cluster_ratio` 在 Stage2 forward 中的直接作用

---

# 5. Backbone：ModernTCN / ModernTCNnew

## 5.1 当前代码中的真实 backbone 状态

当前 `baseline/ModernTCN.py` 文件顶部常量为：

- `USE_MULTISCALE_DW = True`
- `MULTISCALE_KERNELS = (9, 21, 51)`
- `MULTISCALE_FUSION = "softmax"`

这说明**当前代码状态**下，`Block.dw` 已经默认替换为：

- `MultiScaleReparamLargeKernelConv`

而不是旧的单个 `ReparamLargeKernelConv(51 + 5)`。

## 5.2 历史 run 与当前代码的关系

必须明确区分：

- **当前代码**：多尺度 PoC 已启用
- **历史 `0417_16-38`**：来自更早的单大核 backbone 快照
- **当前仓库 docs 声称的 `0419_04-09`**：与当前代码状态更一致

因此以后如果有人问“当前 backbone 是什么”，答案应是：

- **当前代码**：多尺度版本
- **0417 历史 best**：不是当前这份代码逐文件状态

## 5.3 `ModernTCNnew` 整体结构

按当前 two-stage 常用实例化参数，`ModernTCNnew` 是：

- `M = 5`
- `D = 128`
- `num_classes = 12`
- `num_layers = 24`
- `ffn_ratio = 2`
- `large_sizes = 51`
- `small_size = 5`
- `backbone_dropout = 0.0`
- `head_dropout = 0.5`
- `stem = False`

当前结构可概括为：

- 1 个 `Stage`
- 每个 `Stage` 串 24 个 `Block`
- 每个 `Block`：
  - 1 个多尺度 depthwise temporal conv
  - 1 个 `BatchNorm1d`
  - 2 段 grouped pointwise FFN
  - residual

## 5.4 当前 block 的真实组成

### 当前 `dw`

当前 `Block.dw` 实际上是 3 个并行 kernel 分支：

- `k = 9`
- `k = 21`
- `k = 51`

其中：

- `51` 分支保留 `small_kernel = 5` companion path
- `9/21` 分支没有额外 small companion

分支输出用**全局可学习 softmax 权重**加权求和，不是 sample-adaptive gate。

### `ffn1`

`ffn1` 是按变量分组的 pointwise Conv：

- 输入通道：`M*D = 640`
- 中间通道：`M*dff = 1280`
- `groups = M = 5`

等价理解：

- 每个变量内部做 `128 -> 256 -> 128`

### `ffn2`

`ffn2` 是按 embedding 维分组的 pointwise Conv：

- 输入通道：`640`
- 中间通道：`1280`
- `groups = D = 128`

等价理解：

- 每个 embedding 维上，跨 5 个变量做 `5 -> 10 -> 5`

## 5.5 当前卷积层数量

按当前 `USE_MULTISCALE_DW=True` 的训练态物理卷积数统计：

- 单个 block 的 `dw`：
  - `9` 分支 1 个 conv
  - `21` 分支 1 个 conv
  - `51` 主分支 1 个 conv
  - `5` companion 1 个 conv
- 再加 `ffn1pw1 / ffn1pw2 / ffn2pw1 / ffn2pw2`

所以：

- 每个 block 训练态实际执行 **8 个 Conv1d**
- 24 个 block 合计 **192 个 Conv1d**

若执行 `structural_reparam()` 并将多分支折叠，目标是回到：

- 每个 block 1 个 `dw_reparam` + 4 个 pointwise conv
- 即每个 block **5 个 Conv1d**
- 24 个 block 合计 **120 个 Conv1d**

## 5.6 当前参数规模

按当前 Stage2 常用配置统计：

- `ModernTCNnew` 总参数量：`9,721,428`
- 全部可训练参数：`9,721,428`
- 单个 block 参数量：`404,739`
- 分类头参数量：`7,692`

单个 block 内部分布：

| 子模块 | 参数量 |
|---|---:|
| `dw` | 60,163 |
| `norm` | 256 |
| `ffn1pw1` | 165,120 |
| `ffn1pw2` | 164,480 |
| `ffn2pw1` | 7,680 |
| `ffn2pw2` | 7,040 |

结论：

- 参数大头仍然在 pointwise FFN
- 多尺度 depthwise 本身不是参数大头

## 5.7 `stem` 与 WVE 的关系

`ModernTCNnew(stem=False)` 表示：

- 输入已经是 WVE 后的 `[B,L,M,D]`

`ModernTCNnew(stem=True)` 表示：

- 输入是 raw `[B,L,M]`
- 先通过 `Conv1d(1, D, kernel=1) + BN` 变成 embedding

当前 two-stage 主线常见配置是：

- `learnable_emb = False`
- 即 `stem = False`
- 即 backbone 输入来自 `baseline/my_datastes.py` 的 WVE

## 5.8 额外注意点

- 文件里定义了一个 `LayerNorm` 类，但当前主干并未实际使用它。
- 这个 `LayerNorm` 类内部还写成了 `nn.Layernorm`，看起来像拼写问题。
- 由于它**未被调用**，所以当前对运行无影响，但属于后续维护时的易误读点。

---

# 6. Stage1：prior 构建链路

## 6.1 Stage1 的方法身份

当前 Stage1 不是简单地“聚类一下出 prior”，而是一个包含多层修复和保护的 prior 构建链：

- robust feature extraction
- robust scaling
- UMAP + HDBSCAN prior fit
- optional autotune
- optional calibration
- pri_bin1 specialization
- weak-zone backfill
- quality gate

## 6.2 Stage1 特征是什么

`build_priors.py::_window_feature_block()` 从单个窗口提取 35 维 feature：

- `toa`
- `rf`
- `pw`
- `pa`
- `doa`
- `pri_safe`
- `ratio_log_clip`

每一项都取：

- mean
- std
- q10
- q50
- q90

所以一共 `7 * 5 = 35` 维。

另外还单独保留：

- `rf_med`
- `doa_med`
- `pri_med`
- `pri_le_zero_ratio`
- `ratio_raw_extreme_ratio`
- `ratio_log_clip_ratio`
- `rf_std`
- `majority_label`
- `label_entropy`

## 6.3 robust feature 相关默认值

来自 `config.py`：

- `PRI_EPS = 1e-6`
- `PRI_FALLBACK = 1.0`
- `RATIO_RAW_EXTREME = 1e4`
- `RATIO_LOG_HARD_CLIP = 8.0`
- `ROBUST_CLIP_LOW_Q = 0.005`
- `ROBUST_CLIP_HIGH_Q = 0.995`

这些参数控制：

- PRI 的数值稳定化
- `PW/PRI` 比值的极端值截断
- robust scaling 的分位剪裁

## 6.4 complexity / domain bin

Stage1 会额外构建分桶标签，用于：

- train split 的 stratified resampling
- Stage1 prior 的 bucket 诊断

### complexity score

`_compute_complexity_score()` 当前定义为：

- `0.45 * label_entropy`
- `0.40 * local_sparse`
- `0.15 * rf_std`

其中 `local_sparse` 来自 KNN 距离。

### domain bin

通过以下维度量化：

- RF 分桶
- DOA 分桶
- PRI 分桶

默认 bin 数来自 `config.py`：

- `COMPLEXITY_BINS = 3`
- `DOMAIN_BINS_RF = 3`
- `DOMAIN_BINS_DOA = 3`
- `DOMAIN_BINS_PRI = 2`

## 6.5 train sampling tags 与 canonical train 重写

`_build_train_sampling_tags()` 会为 train split 构建：

- `complexity_bin`
- `rf_bin`
- `doa_bin`
- `pri_bin`
- `domain_bin`
- `sampled_idx`

然后 `build_priors.py` 会直接用 `sampled_idx` 重写 `windows["train"]`。

这意味着：

- `artifacts/windows/train_inputs.npy` 保存的不是最初 raw 生成的 train，而是**采样后的 canonical train**
- Stage2 训练实际吃到的是这个被重写后的 train split

### 一个容易忽略的事实

`config.py` 里虽然有 `TRAIN_CANDIDATE_FACTOR`，但当前 `_build_train_sampling_tags()` 实际上把：

- `target_n = n`

因此 `TRAIN_CANDIDATE_FACTOR` 目前更多是**元信息记录**，不是当前代码里的活跃控制量。

## 6.6 global prior fit

Stage1 的 global prior 模型是：

- `UMAP`
- `HDBSCAN`

`_fit_prior_model()` 负责：

- UMAP 降维
- HDBSCAN 聚类
- 用 cluster 内标签分布形成 `class_prob`

然后 `_predict_priors()` 负责对任意 split 输出：

- `prior_vec`
- `prior_confidence`
- `prior_entropy`
- `prior_margin`
- `all_noise_flag`
- `fallback_flag`

fallback 规则当前是：

- `labels < 0` 或 `strength < 0.05`
- 或 `prior_entropy > 0.98`
- 或 `prior_confidence < 1/C + 0.02`

## 6.7 prior autotune

当 `--prior_autotune 1` 时，`_fit_prior_with_optional_autotune()` 会：

- 枚举一组 UMAP/HDBSCAN 候选
- 在 tune splits 上计算 objective
- 对 mode collapse 和 margin 不足进行软/硬约束
- 选择最优候选

默认 tune split 至少包含：

- `valid`

可选再包含：

- `testing_loader_mini`
- `targetmini`
- `testing_loader`

是否启用这些由 CLI 控制：

- `--prior_tune_use_target`
- `--prior_tune_use_testing_loader`

## 6.8 prior calibration

`_fit_prior_calibration()` 在温度和类别权重幂次上做简单网格搜索：

- `temp_grid = [0.70, 0.85, 1.00, 1.15, 1.30, 1.60, 2.00]`
- `power_grid = [0.0, 0.15, 0.30, 0.45]`

目标主要是降低 NLL，但代码里还保留了 margin safety 约束。  
如果没有安全候选，会硬回退到：

- `temp = 1.0`
- `class_power = 0.0`

## 6.9 `pri_bin=1` 专项增强

这是当前 Stage1 的一个定向增强分支。

逻辑：

1. 只抽取 `pri_bin == 1` 的窗口
2. 如果训练窗口数达到门槛，则单独 fit 一个 specialized prior model
3. 用 `_blend_prior_pack()` 与 global prior 按质量提升条件做软融合

核心特点：

- 不是全局替换
- 不是无条件覆盖
- 只有 margin/conf/entropy 同时朝更好方向变化时才会获得较大 `alpha`

默认相关常量来自 `config.py`：

- `PRI_BIN1_SPECIALIZED_ENABLE = 1`
- `PRI_BIN1_MIN_TRAIN_WINDOWS = 400`
- `PRI_BIN1_UMAP_N_NEIGHBORS = 15`
- `PRI_BIN1_UMAP_MIN_DIST = 0.01`
- `PRI_BIN1_MIN_CLUSTER_SIZE_FLOOR = 12`
- `PRI_BIN1_MIN_CLUSTER_SIZE_SCALE = 0.6`
- `PRI_BIN1_BLEND_MAX_ALPHA = 0.35`
- `PRI_BIN1_BLEND_MIN_QUALITY_DELTA = 0.005`
- `PRI_BIN1_BLEND_QUALITY_DENOM = 0.08`

## 6.10 weak-zone backfill

这是另一个 Stage1 定向修复机制。  
当前只针对：

- `pri_bin == 1`
- `complexity_bin >= 2`
- 且 prior 弱/不稳的窗口

触发条件近似是：

- `fallback_flag`
- 或 entropy 太高
- 或 confidence 太低

修复方式：

- 在 UMAP 空间上构建 KNN reference
- 用 `quality` 决定 backfill `alpha`
- 用 backfill prior 和原 prior 融合
- 仅当 backfill prior 足够可信时，才把样本从 `all_noise/fallback` 中提升出来

默认相关常量来自 `config.py`：

- `WEAKZONE_BACKFILL_ENABLE = 1`
- `WEAKZONE_PRI_BIN_TARGET = 1`
- `WEAKZONE_COMPLEXITY_BIN_MIN = 2`
- `WEAKZONE_BACKFILL_K = 25`
- `WEAKZONE_BACKFILL_ALPHA_MAX = 0.65`
- `WEAKZONE_BACKFILL_QUALITY_PIVOT = 0.22`
- `WEAKZONE_BACKFILL_QUALITY_DENOM = 0.10`
- `WEAKZONE_BACKFILL_TRIGGER_ENTROPY = 0.95`
- `WEAKZONE_BACKFILL_TRIGGER_CONF = 1/C + 0.02`
- `WEAKZONE_BACKFILL_TRUST_CONF = 0.30`
- `WEAKZONE_BACKFILL_TRUST_MARGIN = 0.08`

## 6.11 Stage1 quality gate

`_build_stage1_quality_gate()` 是当前 Stage1 的重要保护机制。  
如果 `strict_quality_gate = 1` 且 gate fail，`build_priors.py` 会直接抛异常终止。

当前 hard checks 包括：

- `testing_loader_mini` fallback ratio
- `targetmini` fallback ratio
- `testing_loader_mini` top1 uniform-like collapse
- `targetmini` top1 uniform-like collapse
- `testing_loader_mini` margin mean
- `targetmini` margin mean
- `testing_loader_mini` conf mean
- `targetmini` conf mean

`largest_cluster_ratio` 当前只作为 warning，不是 hard fail。

---

# 7. Stage2：融合、RCVG、anchor-safe 机制

## 7.1 anchor / fused / attention 三条链的关系

### anchor path

```text
WVE / stem
  -> backbone main tokens
  -> classificationhead
  -> logits_anchor
```

这条路径代表 baseline-like 主链，是整个系统的安全锚点。

### attention path

```text
prior_vec + prior_meta
  -> prior_to_tokens
  -> cross-attention(query=tokens_main)
  -> tokens_attn
  -> classificationhead
  -> logits_main_attn
```

如果 `use_attention=0`，这条路径在当前 forward 中退化为：

- `tokens_attn = tokens_main`
- `logits_main_attn = classificationhead(tokens_main)`

### fused path

```text
prior_vec + conf + ent
  -> delta_prior
  -> delta_token

prior_vec + prior_meta[:,:4]
  -> gate_prior
  -> g_prior

logits = logits_main_attn + g_prior * delta_token
```

## 7.2 prior sanitize 在哪里做

在 `model.py::forward()` 的最开始：

1. `_validate_prior_inputs`
2. `_sanitize_prior_inputs`
3. `_compute_reliability_from_meta`
4. `_apply_rcvg`
5. `_extract_main_tokens`

因此：

- sanitize 明确发生在 prior 进入 gate/RCVG/backbone 前
- 不是 Stage1 负责完就结束
- 不是 backbone 内部行为

## 7.3 quality / hard_ok / prior_suppress 的真实作用

### `hard_ok`

负责对**明显不可信**的 prior 做硬关闭。

### `quality`

负责对“并非完全坏掉，但质量一般”的 prior 做软缩放。

### `prior_suppress`

负责在 anchor 与 prior 冲突时保护主链，避免 prior 伤害当前样本。

### 三者叠加的含义

实际 `g_prior` 不仅取决于 learned gate，还取决于：

- hard 是否允许
- quality 是否高
- anchor 是否反对这个 prior

这就是当前项目的 no-harm / rejectable 精髓。

## 7.4 RCVG 的真实语义

RCVG 不是对 prior 做处理，而是对 **WVE 输入的高 value 维** 做按样本质量控制的抑制。

当前实现：

- quality 越低，抑制越强
- 主要压高维 value embedding
- 抑制上限由 `rcvg_max_suppress` 控制
- 最小保留比例由 `rcvg_min_keep` 保底

它和融合公式是两个不同层级：

- RCVG：输入表示层的稳健化
- gate / prior_suppress：late fusion 层的可拒绝控制

## 7.5 当前哪些变量直接决定 final fused 行为

- `quality_floor`
- `quality_conf_weight`
- `quality_margin_weight`
- `prior_suppress_floor`
- `gate_bias_init`
- `g_prior_cap`
- `use_attention`
- `gate_attn_bias_init`
- `attn_suppress_floor`
- `g_attn_floor`
- `g_attn_cap`

---

# 8. 数据、数据集与窗口生成

## 8.1 原始数据格式

baseline 数据生成器假设原始 txt 至少包含 6 列：

- `TOA`
- `RF`
- `PW`
- `PA`
- `DOA`
- `TAG`

## 8.2 baseline 窗口生成逻辑

`baseline/mix_data_pos_all.py` 当前是 two-stage 默认生成器。它会：

- 读入 12 个 train txt + 3 个 test/valid txt
- 通过 `pre_reshape()` 做时间裁剪、丢脉冲、TOA 伸缩与平移
- 通过 `to_dict()` 构造 `[L,5]` 数值窗口与标签窗口

关键常量：

- `WINDOW_SIZE = 1024`
- `TAG_LEN = 12`

## 8.3 WVE 与 masking

`baseline/my_datastes.py` 的核心设置：

- `pos_d = 128`
- `d_step = 8`
- `mod_max = 65536`

在 `__getitem__()` 中：

- 输入窗口 `[1024, 5]`
- 输出 WVE 后张量 `[1024, 5, 128]`

当前 masking 机制：

- 对不同通道使用不同的 `mask_d_min` 范围
- 默认由 `hard` 控制掩码概率
- `f_mask` 支持：
  - `r`: 随机 mask
  - `m`: 均值 mask
  - `c`: 常数零 mask

### `hard` 的真实含义

`train.py` 里传入的是：

- `hard = args.hard * 0.01`

所以 CLI 的 `--hard 80` 实际对应：

- `hard = 0.8`

这不是窗口比例，而是 dataset 内部几种 masking 触发的概率缩放。

## 8.4 learnable_emb 路径

如果 `learnable_emb=True`：

- `dataset.py` 会用 `MyDataSet_woEmb`
- backbone `stem=True`
- 输入给 `ModernTCNnew` 的是 raw `[B,L,M]`

当前 mainline 通常是：

- `learnable_emb=False`
- 即保留 WVE

---

# 9. 训练入口与关键训练策略

## 9.1 `train.py` 的训练参数入口

当前 Stage2 训练参数主要在 `twostage/train.py` 的 argparse 中定义，分为几类：

- 模型结构参数
- 训练参数
- 融合/门控参数
- RCVG 参数
- checkpoint 选择参数
- pair sampler 参数

## 9.2 学习率与 scheduler

### lr 自动缩放

`train.py` 当前逻辑：

- 若 `--lr <= 0`，则
  - `learn_rate = 0.004 * (batch_size / 50)`
- 否则用手动给定 lr

### scheduler 逻辑

- 若 `--lr_milestones` 非空：
  - 使用 `MultiStepLR`
- 否则：
  - 使用 `StepLR`

`StepLR` 又分两种模式：

- `fixed`
- `scaled`

其中 `scaled` 会按 batch size 缩放 step_size。

## 9.3 一个非常关键的训练语义细节

`train.py` 当前是**先 eval，再 train 当前 epoch**。  
也就是说每个 epoch 的顺序是：

1. eval `valid/testing_loader_mini/targetmini`
2. 决定是否更新 best checkpoint
3. 然后再执行本 epoch 的训练 batch

这会带来两个容易误读的点：

- `best_epoch_display` 反映的是循环中的 epoch 编号，不完全等于“常规 end-of-epoch 训练完成后”的编号语义
- best checkpoint 保存的是**本轮训练前**的模型状态，也就是上一轮训练完成后的状态

这个实现并不一定错误，但后续解释结果时必须知道。

## 9.4 损失组合

训练时实际同时计算：

- `loss_fused`
- `loss_anchor`
- `loss_attn`

其中：

- `loss_fused`：无 label smoothing
- `loss_anchor`：无 label smoothing
- `loss_attn`：带 `label_smoothing`

总损失是这些项的加权和：

- fused 始终参与
- anchor 由 `anchor_loss_weight` 控制
- attn 由 `attn_loss_weight` 控制

这是 current code 的真实行为，不能误写成“所有分支都使用相同 CE 配方”。

## 9.5 best mode policy 与 fused_prefer

评估时会得到：

- `mini_loss_fused`
- `mini_loss_anchor`

active mode 选择逻辑：

- `best_mode_policy = fused`：总是 fused
- `best_mode_policy = anchor`：总是 anchor
- `best_mode_policy = no_harm`：谁在 `testing_loader_mini` 上 loss 更小就用谁

然后还有一个 near-tie 修正规则：

- 如果 `fused_prefer_enable=1`
- 且 fused / anchor 在 mini split 上 loss gap 和 acc gap 都足够小
- 即便当前 mode 本该选 anchor，也会强制偏向 fused

这就是 `fused_prefer`。

## 9.6 checkpoint 选择

当前支持两种：

- `checkpoint_select = joint`
- `checkpoint_select = mini_loss`

### `joint`

```text
joint_score = w_valid * valid_loss + w_mini * testing_loader_mini_loss
```

可选再叠加：

- `targetmini_soft_guard`

### `mini_loss`

直接以 `testing_loader_mini_loss` 选 best。

这与根目录 README 中“baseline-source-aligned” 的历史协议是一致的。

## 9.7 early stop

early stop 由：

- `early_stop_patience`
- `early_stop_min_delta`
- `early_stop_min_epoch`

控制。  
当前逻辑不是基于 train loss，而是基于 best checkpoint score 是否继续改善。

## 9.8 train pools

Stage2 的 train pools 与 Stage1 的 `train_pools/` 目录耦合。

如果 `train_pool_count > 1`：

- `train.py` 会按 `pool_cycle_epochs` 周期切换 pool
- pool 数据由 `build_priors.py` 事先生成并保存

这说明：

- train pool 是 **Stage1 + Stage2 联动机制**
- 不是单纯 DataLoader 层随手切分

## 9.9 pair sampler

pair sampler 逻辑全部在 `train.py` 内部。  
它会：

- 根据指定 confusion pair 构造 candidate index
- 依据 model output 或 prior proxy 估计 hard margin
- 用 `WeightedRandomSampler` 强化这些样本

但必须强调：

- 当前强 run 并不一定启用它
- `pair_sampler_enable=0` 时，其余 pair 参数虽然还在命令行里，但不会生效

---

# 10. 评估与后处理分析

## 10.1 `eval.py`

`eval.py` 是最直接的 standalone evaluator。  
它会：

- 加载指定 ckpt
- 选择 infer mode（auto/fused/anchor）
- 对 `valid/testing_loader/targetmini` 三个 split 评估
- 生成：
  - confusion fig
  - `*_eval_report.json`

### 必须注意的默认值不一致

`eval.py` 默认值和 `train.py` 不完全一致，尤其是：

- `enable_rcvg` 默认 `0`
- `rcvg_cutoff/temp/max_suppress/min_keep` 默认也更旧

因此如果用 `eval.py` 做结果复现，务必显式传入训练时的 gate/RCVG 参数，或者直接从 final_report 中取配置。

## 10.2 `postrun_auto_analysis.py`

它是当前实验后处理的集中器，会输出到：

- `twostage/artifacts/experiments/postrun_analysis_*`

产物包括：

- `figs/loss_raw.png`
- `figs/loss_smooth.png`
- 各 split confusion raw / row-norm
- 可选 `*_cm_diff_vs_0411.png`
- `analysis_report.json`
- `summary.txt`
- `regression_guard.txt`

## 10.3 regression guard

`postrun_auto_analysis.py` 内置 `REGRESSION_GUARD`，对：

- `valid`
- `testing_loader`
- `targetmini`

的 `acc/loss` 做底线检查。  
这个 guard 是**实验分析层**的安全阈值，不是训练时优化目标本身。

## 10.4 stable reference 的使用

`postrun_auto_analysis.py` 还会尝试寻找：

- `*0411_02-01_final_report.json`

作为 stable reference，对 per-class 和 confusion diff 做对照。  
这是一种历史比较机制，不应误写为“当前唯一 baseline”。

---

# 11. 参数总表与默认/主线配置

## 11.1 先区分三类“默认”

当前项目不存在一个绝对统一的“默认主线值”。必须区分：

1. **代码默认值**：argparse 或类构造器里写死的默认值
2. **`run.sh` 环境默认值**：一键脚本不设环境变量时的默认口径
3. **历史/当前强 run 配置**：来自具体 final_report 或 docs 的快照

## 11.2 Stage2 结构参数

| 参数 | 位置 | 代码默认 | 说明 |
|---|---|---:|---|
| `d_model` | `model.py` 实例化 `ModernTCNnew` | `128` | 当前没有 CLI 暴露，属于硬编码主线值 |
| `num_layers` | `train.py`/`eval.py` | `24` | backbone block 数 |
| `ratio / ffn_ratio` | `train.py`/`eval.py` | `2` | FFN 扩张倍率 |
| `large_sizes / ls` | `train.py`/`eval.py` | `51` | 主大核尺度 |
| `small_size / ss` | `train.py`/`eval.py` | `5` | companion small kernel |
| `head_dropout / dp` | `train.py`/`eval.py` | `0.5` | 分类头 dropout |
| `learnable_emb` | `train.py`/`eval.py` | `False` | True 时走 raw + stem |

### 当前 backbone 额外顶部常量

这些不在 CLI，而在 `baseline/ModernTCN.py` 文件顶部：

| 常量 | 当前值 | 作用 |
|---|---|---|
| `USE_MULTISCALE_DW` | `True` | 是否启用多尺度 block |
| `MULTISCALE_KERNELS` | `(9, 21, 51)` | 并行 kernel 集合 |
| `MULTISCALE_FUSION` | `"softmax"` | 全局可学习 softmax 融合 |

## 11.3 Stage2 融合/门控参数

### 类构造器默认值（`model.py`）

| 参数 | 类默认值 | 备注 |
|---|---:|---|
| `use_attention` | `True` | 但 CLI 默认并非如此 |
| `gate_bias_init` | `-1.2` | 与 CLI 一致 |
| `gate_attn_bias_init` | `-0.2` | 与 CLI 一致 |
| `quality_floor` | `0.15` | 与 CLI 一致 |
| `quality_conf_weight` | `0.6` | 与 CLI 一致 |
| `quality_margin_weight` | `0.4` | 与 CLI 一致 |
| `prior_suppress_floor` | `0.05` | 与 CLI 一致 |
| `attn_suppress_floor` | `0.30` | 与 CLI 一致 |
| `g_prior_cap` | `0.35` | **与 CLI 默认不一致** |
| `g_attn_cap` | `0.30` | **与 CLI 默认不一致** |
| `g_attn_floor` | `0.01` | 与 CLI 一致 |
| `enable_rcvg` | `True` | 与 `run.sh` 默认不一致 |
| `rcvg_cutoff` | `0.70` | 类默认与 train.py 一致 |
| `rcvg_temp` | `0.12` | 类默认与 train.py 一致 |
| `rcvg_max_suppress` | `0.08` | 类默认与 train.py 一致 |
| `rcvg_min_keep` | `0.92` | 类默认与 train.py 一致 |

### `train.py` 默认值

| 参数 | `train.py` 默认 |
|---|---:|
| `use_attention` | `0` |
| `gate_bias_init` | `-1.2` |
| `gate_attn_bias_init` | `-0.2` |
| `quality_floor` | `0.15` |
| `quality_conf_weight` | `0.6` |
| `quality_margin_weight` | `0.4` |
| `prior_suppress_floor` | `0.05` |
| `attn_suppress_floor` | `0.30` |
| `g_attn_floor` | `0.01` |
| `g_prior_cap` | `0.22` |
| `g_attn_cap` | `0.25` |
| `enable_rcvg` | `1` |
| `rcvg_cutoff` | `0.70` |
| `rcvg_temp` | `0.12` |
| `rcvg_max_suppress` | `0.08` |
| `rcvg_min_keep` | `0.92` |

### `run.sh` 环境默认值

| 参数 | `run.sh` 默认 |
|---|---:|
| `USE_ATTENTION` | `0` |
| `ENABLE_RCVG` | `0` |
| `RCVG_CUTOFF` | `0.65` |
| `RCVG_TEMP` | `0.10` |
| `RCVG_MAX_SUPPRESS` | `0.12` |
| `RCVG_MIN_KEEP` | `0.88` |

这说明一个很重要的事实：

- **直接 `bash run.sh` 的默认口径并不等于 `train.py` 默认口径**
- 更不等于某个历史 strongest run 口径

## 11.4 训练参数

| 参数 | `train.py` 默认 | 说明 |
|---|---:|---|
| `batch_size` | `40` | 不是 current best 必然值 |
| `lr` | `-1` | 触发 auto scale |
| `lr_scheduler_mode` | `fixed` | fixed / scaled |
| `lr_step_size` | `50` | StepLR 基本步长 |
| `lr_milestones` | `""` | 非空则切 MultiStepLR |
| `lr_gamma` | `0.5` | LR 衰减倍率 |
| `max_epoch` | `100` | 最大 epoch |
| `amp` | `off` | run.sh 默认常设成 `auto` |
| `grad_clip` | `0.5` | 梯度裁剪 |
| `nonfinite_policy` | `skip` | stop / skip |
| `label_smoothing` | `0.02` | 只直接用于 attn loss |

### lr auto scale 逻辑

若 `lr <= 0`：

```text
lr = 0.004 * batch_size / 50
```

例如：

- `batch_size = 32` -> `lr = 0.00256`
- `batch_size = 24` -> `lr = 0.00192`

## 11.5 checkpoint / 选择策略参数

| 参数 | `train.py` 默认 | 说明 |
|---|---:|---|
| `checkpoint_select` | `joint` | `joint` 或 `mini_loss` |
| `best_mode_policy` | `no_harm` | `fused` / `anchor` / `no_harm` |
| `joint_valid_weight` | `0.55` | joint 选择时 valid 权重 |
| `joint_mini_weight` | `0.45` | joint 选择时 mini 权重 |
| `targetmini_soft_guard` | `1` | 是否对 joint best 做 targetmini 软守卫 |
| `targetmini_loss_guard` | `0.02` | targetmini 最多允许退化多少 |
| `targetmini_acc_guard` | `0.005` | targetmini acc 最多允许掉多少 |
| `fused_prefer_enable` | `1` | near-tie 偏向 fused |
| `fused_prefer_loss_tol` | `0.0015` | near-tie loss 容忍 |
| `fused_prefer_acc_tol` | `0.0003` | near-tie acc 容忍 |

## 11.6 train pool / sampling / pair sampler 参数

### train pool

| 参数 | `train.py` 默认 | `run.sh` 默认 |
|---|---:|---:|
| `train_pool_count` | `1` | `5` |
| `pool_cycle_epochs` | `4` | `4` |
| `pool_warmup_epochs` | `0` | `0` |

### pair sampler

| 参数 | `train.py` 默认 | 说明 |
|---|---:|---|
| `pair_sampler_enable` | `0` | 默认关闭 |
| `pair_sampler_pairs` | `"2-9,3-4,7-10"` | 无向 hard pairs |
| `pair_sampler_directed_pairs` | `"11-7,11-8"` | 有向 hard pairs |
| `pair_sampler_hard_q` | `0.22` | hard 分位数 |
| `pair_sampler_base_boost` | `1.08` | base boost |
| `pair_sampler_hard_boost` | `1.40` | hard boost |
| `pair_sampler_weight_cap` | `1.80` | 权重上限 |
| `pair_sampler_score_mode` | `auto` | `auto/model/prior` |
| `pair_sampler_refresh_epochs` | `2` | profile 刷新周期 |

### 当前地位

- 这一整组参数**存在且实现完整**
- 但如果 `pair_sampler_enable=0`，它们不属于当前结果主线

## 11.7 Stage1 关键参数（`config.py`）

### fit pool / robust defaults

| 参数 | 值 | 说明 |
|---|---:|---|
| `PRIOR_FIT_USE_VALID` | `1` | prior fit 时是否并入 valid |
| `ROBUST_STATS_USE_VALID` | `1` | robust stats 是否并入 valid |
| `USE_ATTENTION_DEFAULT` | `0` | Stage2 attention 默认关 |

### pri_bin1 专项增强

| 参数 | 值 |
|---|---:|
| `PRI_BIN1_SPECIALIZED_ENABLE` | `1` |
| `PRI_BIN1_MIN_TRAIN_WINDOWS` | `400` |
| `PRI_BIN1_UMAP_N_NEIGHBORS` | `15` |
| `PRI_BIN1_UMAP_MIN_DIST` | `0.01` |
| `PRI_BIN1_MIN_CLUSTER_SIZE_FLOOR` | `12` |
| `PRI_BIN1_MIN_CLUSTER_SIZE_SCALE` | `0.6` |
| `PRI_BIN1_BLEND_MAX_ALPHA` | `0.35` |
| `PRI_BIN1_BLEND_MIN_QUALITY_DELTA` | `0.005` |
| `PRI_BIN1_BLEND_QUALITY_DENOM` | `0.08` |

### weak-zone backfill

| 参数 | 值 |
|---|---:|
| `WEAKZONE_BACKFILL_ENABLE` | `1` |
| `WEAKZONE_PRI_BIN_TARGET` | `1` |
| `WEAKZONE_COMPLEXITY_BIN_MIN` | `2` |
| `WEAKZONE_BACKFILL_K` | `25` |
| `WEAKZONE_BACKFILL_ALPHA_MAX` | `0.65` |
| `WEAKZONE_BACKFILL_QUALITY_PIVOT` | `0.22` |
| `WEAKZONE_BACKFILL_QUALITY_DENOM` | `0.10` |
| `WEAKZONE_BACKFILL_TRIGGER_ENTROPY` | `0.95` |
| `WEAKZONE_BACKFILL_TRIGGER_CONF` | `1/12 + 0.02` |
| `WEAKZONE_BACKFILL_TRUST_CONF` | `0.30` |
| `WEAKZONE_BACKFILL_TRUST_MARGIN` | `0.08` |

### Stage1 quality gate

| 参数 | 值 |
|---|---:|
| `STAGE1_QUALITY_GATE_ENABLE` | `1` |
| `STAGE1_GATE_MAX_FALLBACK_MINI` | `0.45` |
| `STAGE1_GATE_MAX_FALLBACK_TARGET` | `0.45` |
| `STAGE1_GATE_MAX_UNIFORM_MINI` | `0.45` |
| `STAGE1_GATE_MAX_UNIFORM_TARGET` | `0.45` |
| `STAGE1_GATE_MIN_MARGIN_MINI` | `0.10` |
| `STAGE1_GATE_MIN_MARGIN_TARGET` | `0.10` |
| `STAGE1_GATE_MIN_CONF_MINI` | `0.24` |
| `STAGE1_GATE_MIN_CONF_TARGET` | `0.24` |
| `STAGE1_GATE_MAX_LCR` | `0.93` |

## 11.8 当前仓库文档声称的 current best：`0419_04-09`

来自：

- `twostage/docs/CURRENT_BEST.md`
- `twostage/saved_models/TSF_..._0419_04-09_final_report.json`

当前仓库文档层给出的关键信息是：

- 结果身份：current best / current mainline snapshot
- `use_attention = false`
- `pair_sampler_enable = false`
- `best_infer_mode = fused`
- `scheduler = MultiStepLR(milestones=[45,75], gamma=0.5)`
- `selected_by = testing_loader_mini_loss(legacy)`
- docs 文本中还明确把当前 backbone 写成**已包含 `{9,21,51}` 多尺度主干升级**

对应 final report 中的评估结果：

| split | Acc | F1 | Loss |
|---|---:|---:|---:|
| valid | 99.0402% | 99.0398 | 0.02477 |
| testing_loader | 84.4748% | 84.5652 | 1.09217 |
| targetmini | 92.1773% | 92.1702 | 0.22036 |

## 11.9 较早稳定快照：`0417_16-38`

来自项目外快照：

- `D:\fenxuan\output\4.18结果\TSF_..._0417_16-38_final_report.json`

这是一个很清晰的历史稳定 run，关键状态包括：

- `batch_size = 32`
- `use_attention = false`
- `enable_rcvg = true`
- `rcvg_cutoff = 0.70`
- `rcvg_temp = 0.12`
- `rcvg_max_suppress = 0.08`
- `rcvg_min_keep = 0.92`
- `scheduler = StepLR(fixed, step_size=50, gamma=0.5)`
- `best_epoch_display = 72`
- `final_epoch_display = 92`
- `fused_prefer_applied_on_best = true`

评估结果：

| split | Acc | F1 | Loss |
|---|---:|---:|---:|
| valid | 98.4938% | 98.4924 | 0.04173 |
| testing_loader | 83.3319% | 83.4043 | 1.14182 |
| targetmini | 90.4792% | 90.4617 | 0.26000 |

## 11.10 当前“默认主线值”如何理解

最安全的理解方式是：

- **看代码默认值**：查 `train.py` / `build_priors.py` / `run.sh`
- **看当前仓库自述主线**：查 `CURRENT_BEST.md`
- **看历史强控制对照**：查具体 `final_report.json`

不要把三者混成一个“默认主线”。

---

# 12. 论文写作可用事实 / 慎写内容 / 不应夸大内容

## 12.1 可以稳妥写进论文的技术事实

以下内容代码中有清晰实现、且适合作为论文技术事实：

- 项目是 two-stage 框架
- Stage1 通过 robust window features + UMAP/HDBSCAN 构建 soft prior
- Stage2 主体仍是 baseline-like ModernTCN 时序卷积主干
- prior 通过 rejectable gate 影响 Stage2，而不是硬覆盖主链
- anchor-safe 机制通过 `prior_suppress` 限制错误 prior 的伤害
- current code 中 RCVG 位于 prior sanitize 之后、主 token 提取之前
- WVE + masking 仍是输入表示层的重要组成部分
- 当前代码的 backbone 已引入最小多尺度升级：`{9,21,51}` 并行 depthwise + softmax 融合 + reparam 保留

## 12.2 只能谨慎写的内容

以下内容虽然代码里存在，但写论文时应看 run 是否真的启用：

- prior-guided attention 分支
- pair sampler
- `testing_loader` 以外的各种 guard / postrun 比较逻辑
- 某些 side-run 脚本中的受保护实验口径

尤其 attention：

- 代码里完整存在
- 但当前 strong run 并不都依赖 `use_attention=1`
- 所以不能直接把项目方法身份写成“attention-based”

## 12.3 不应写成论文主创新的内容

这些更适合作为工程/训练策略，而不是论文主创新：

- `fused_prefer near-tie`
- `targetmini_soft_guard`
- `pair_sampler_*`
- `run.sh` 的环境变量包装
- `postrun_auto_analysis.py` 的图表与回归检查
- `nonfinite_policy`

## 12.4 工程细节与方法创新要分开

建议论文里区分：

### 可作为方法点

- Stage1 prior 构建方式
- rejectable late fusion
- anchor-safe/no-harm
- RCVG
- 当前代码下的 multiscale backbone PoC

### 更像工程支持项

- scheduler 调度
- early stop
- run 脚本 guard
- 后处理分析包

## 12.5 关于 run 关系的安全表述方式

更安全的说法是：

- `0411_02-01`：较早冻结 mainline / stable reference
- `0417_16-38`：单大核 late-fusion 强快照
- `0419_04-09`：当前仓库 docs 认定的 multiscale-enhanced current best

不要在没有补充说明的情况下直接说：

- “当前 best 一直都是某某 run”
- “当前代码完全等于 0417”
- “当前主线只靠 attention 提升”

## 12.6 当前项目的方法身份最稳妥的论文描述

推荐写法：

> We adopt a two-stage prior-assisted radar signal sorting framework. Stage1 builds soft priors from robust window-level statistics via UMAP and HDBSCAN, while Stage2 keeps a baseline-like temporal convolutional classifier as the main recognition path. The prior only affects Stage2 through rejectable gates and late fusion, so the model can degrade safely toward the main branch when the prior is unreliable.

如果论文要反映当前代码状态，可再补一句：

> In the current implementation, the Stage2 temporal convolution block is minimally upgraded to a multi-scale re-parameterizable variant with parallel kernels `{9,21,51}`.

---

# 13. 修改定位指南

## 13.1 想改 Stage1 prior 构建

优先看：

- `twostage/build_priors.py`
- `twostage/config.py`
- `baseline/mix_data_pos_all.py`

具体按问题再细分：

- 改 raw 窗口生成：看 `mix_data_pos_all.py`
- 改 Stage1 robust feature：看 `build_priors.py::_window_feature_block`
- 改 prior fit/autotune/calibration：看 `build_priors.py::_fit_prior_*`
- 改 Stage1 quality gate：看 `build_priors.py::_build_stage1_quality_gate` + `config.py`

## 13.2 想改 RCVG / 融合逻辑

优先看：

- `twostage/model.py`

具体：

- RCVG：`_apply_rcvg`
- quality/hard_ok：`_compute_reliability_from_meta`
- prior sanitize：`_sanitize_prior_inputs`
- late fusion：`delta_prior / gate_prior / forward`

## 13.3 想改 ModernTCN 主干结构

优先看：

- `baseline/ModernTCN.py`
- `twostage/model.py`

具体：

- 改 block 内部结构：`baseline/ModernTCN.py::Block`
- 改多尺度分支：`MultiScaleReparamLargeKernelConv`
- 改 deploy merge：`merge_kernel()`
- 改 backbone 接线：再回看 `twostage/model.py::_extract_main_tokens`

## 13.4 想改 WVE / masking

优先看：

- `baseline/my_datastes.py`
- `twostage/dataset.py`

具体：

- 改 embedding 维度：`pos_d`
- 改 `d_step`
- 改 mask 触发概率与通道策略
- 改 `fmask=r/m/c`

## 13.5 想改数据生成 / 窗口划分

优先看：

- `baseline/mix_data_pos_all.py`
- `twostage/build_priors.py`
- `twostage/config.py`

具体：

- 改 window size：先看 baseline 生成器里的 `WINDOW_SIZE`
- 改 split 数量：看 `config.py`
- 改 targetmini / testing_loader_mini 的构造方式：看 `_generate_windows`

## 13.6 想改评估与图表输出

优先看：

- `twostage/eval.py`
- `twostage/postrun_auto_analysis.py`
- `twostage/utils.py`

## 13.7 想改 checkpoint 选择与训练策略

优先看：

- `twostage/train.py`

具体：

- best checkpoint 规则
- joint / mini_loss
- targetmini soft guard
- fused_prefer
- early stop
- pair sampler
- scheduler

---

# 14. 风险点与易误读点

## 14.1 当前代码已不是历史 `0417_16-38` 的原始 backbone

这是当前项目里**最容易被误读**的点。

- 当前 `baseline/ModernTCN.py` 已启用 multiscale PoC
- 历史 `0417_16-38` 则来自单大核 backbone 快照

后续助手如果不先区分“当前代码”和“0417 历史 run”，很容易给出错误结论。

## 14.2 `run.sh` 默认值不等于 train.py 默认值

最典型的例子：

- `train.py` 默认 `enable_rcvg = 1`
- `run.sh` 默认 `ENABLE_RCVG = 0`
- `eval.py` 默认 `enable_rcvg = 0`

所以“默认 RCVG 是否开启”不能只看一个文件。

## 14.3 `CURRENT_BEST.md`、`MAINLINE_FREEZE.md`、`run_current_best_mainline.sh` 不是同一时期口径

- `CURRENT_BEST.md`：当前写的是 `0419_04-09`
- `MAINLINE_FREEZE.md`：明确标注 deprecated / archived，冻结在 `2026-04-11`
- `run_current_best_mainline.sh`：脚本注释仍写 current best mainline（2026-04-11 14:37）

它们不能被当作同一层事实源。

## 14.4 根目录 `README.md` 部分过期

它提到：

- `two_stage/`
- `orchestrator/`
- `outputs/`

但当前实际目录不是这样。  
所以根 README 只能作为历史工作区说明，不应当作当前执行索引。

## 14.5 `MAINLINE_FREEZE.md` 提到的 `PROJECT_CONTEXT.md / EXPERIMENT_HISTORY.md` 当前不存在

这是当前仓库内的一个文档层错配。  
任何后续助手如果试图按 `MAINLINE_FREEZE.md` 去找这两个文件，会直接失败。

## 14.6 `largest_cluster_ratio` 容易被误以为参与 Stage2 融合

真实情况是：

- 它被 Stage1 保存
- 被 `dataset.py` 塞进 `prior_meta` 第 6 列
- 但 `model.py` 当前 forward 只直接使用前 5 列中的 `margin`

所以 `largest_cluster_ratio` 当前主要用于：

- Stage1 quality audit / warning
- 供未来扩展保留

不是当前 Stage2 gate 的直接输入。

## 14.7 `TRAIN_CANDIDATE_FACTOR` 名字存在，但当前代码几乎不生效

它在 `config.py` 里有定义，也被写进 audit 元信息，但当前 `_build_train_sampling_tags()` 里并没有真正把 train 采样目标扩到 `candidate_factor * n`。

不要只看参数名就假设当前 Stage1 在做更复杂的 candidate 扩容。

## 14.8 `LayerNorm` 类存在但当前主线没用

而且里面看起来还有拼写问题。  
因此：

- 不能把它当成当前 backbone 的真实归一化层
- 当前 backbone 真正在用的是 `BatchNorm1d`

## 14.9 `vaild` 拼写错误是现存字段名

`train.py` 的 `loss_record` 使用的是：

- `vaild`

不是 `valid`。  
后续如果写解析脚本或读 checkpoint 中 `loss_record`，必须注意这个历史拼写。

## 14.10 `build_priors.py` 的 `--umap_seeded 0` 可能并不真的让 UMAP 非固定随机种子

因为代码里还有：

- `STAGE1_FORCE_UMAP_SEEDED` 环境变量
- 默认 `1`

所以 effective 行为是：

- `umap_seeded_effective = args.umap_seeded or force_env`

这意味着：

- 即便 CLI 传 `--umap_seeded 0`
- 如果环境变量不改，最终仍可能是 seeded 模式

这是非常容易漏掉的真实行为差异。

## 14.11 baseline/README 与文件名中的编码问题

当前 baseline README 中文存在较重 mojibake。  
同时 `my_datastes.py` 文件名本身也有拼写问题（`datastes` 而不是 `datasets`）。

这些不影响运行，但会影响后续助手的检索与理解。

---

# 15. 后续助手使用建议

1. 回答任何“当前主线是什么”之前，先区分：
   - 当前代码
   - 当前 docs current best
   - 历史 run snapshot
2. 只要问题涉及 run 结果，就优先查对应 `*_final_report.json`，不要只看脚本默认值。
3. 只要问题涉及 backbone，就优先看 `baseline/ModernTCN.py` 当前状态，不要默认它仍是原始 baseline。
4. 只要问题涉及 prior 或 Stage1，可先查：
   - `build_priors.py`
   - `config.py`
   - `logs/data_audit_latest.json`
5. 只要问题涉及“为什么这个参数没生效”，同时检查：
   - `train.py` argparse 默认
   - `run.sh` 环境默认
   - 具体 run 的 final_report
6. 写论文时，不要把“代码中存在某分支”直接写成“论文主线已使用该分支”。
7. 如果需要复现实验，优先记录：
   - Stage1 build 参数
   - Stage2 train 参数
   - 对应的 final_report / data_audit / train log
8. 如果需要定位问题，先判断它属于：
   - 数据生成层
   - prior 构建层
   - Stage2 融合层
   - backbone 层
   - 训练选择层
   - 后处理层

---

## 小结：最关键的技术事实（10 条内）

- 当前项目的真实身份是一个 **two-stage prior-assisted radar signal sorting framework**，不是纯 attention 或纯聚类系统。
- 当前 Stage2 主链仍是 **baseline-like ModernTCN**，但当前代码中的 `baseline/ModernTCN.py` 已经启用了 **MultiScale PoC**。
- 历史 `0417_16-38` 强快照与当前代码**并不再逐文件一致**；当前代码状态更接近 docs 里的 `0419_04-09`。
- Stage1 prior 不是简单聚类输出，而是包含 robust features、autotune、calibration、pri_bin1 specialization、weak-zone backfill、quality gate 的完整链路。
- `dataset.py` 会把 Stage1 产物整理为 `prior_vec + prior_meta`，其中 `prior_meta` 的列顺序固定，且 `largest_cluster_ratio` 当前不直接参与 Stage2 forward。
- Stage2 的核心不是“相信 prior”，而是 **sanitize + quality + hard_ok + prior_suppress + rejectable late fusion**。
- RCVG 位于 **prior sanitize 之后、主 token 提取之前**，作用在 WVE 输入高维 value 域，而不是直接改融合公式。
- `testing_loader_mini` 当前仍是 checkpoint 选择中的关键 split，`targetmini` 更多承担 soft guard 和目标域结果展示角色。
- `train.py`、`eval.py`、`run.sh` 的默认值并不完全一致，尤其是 RCVG 和一些训练口径；不能只看一个入口文件就下结论。
- 根 README、`MAINLINE_FREEZE.md`、`run_current_best_mainline.sh` 都带有历史冻结成分，后续助手必须以代码和对应 report 为准，而不是反过来让代码迁就旧文档。
