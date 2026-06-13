# 当前最优主线结果（CURRENT_BEST）

## 1. 当前主结果身份
- 当前 best run：`0419_04-09`
- 对应主文件：
  - `twostage/saved_models/TSF_51KS5_128D24L2R5dp_PosAll80Hr_0419_04-09_final_report.json`
  - `twostage/saved_models/TSF_51KS5_128D24L2R5dp_PosAll80Hr_0419_04-09_mloss_eval_report.json`
  - `twostage/logs/twostage_2026-04-19_04-09-51.log`
  - `twostage/logs/two_stage_train_20260419_040954.log`
- 当前身份：**论文主结果候选 / 当前主线快照**

该版本被认定为当前 best，不是因为“它只是最新”，而是因为它在当前方法身份下给出了最强的**整体平衡结果**：
- `valid` 和 `targetmini` 达到当前主线最高水平；
- `testing_loader` 保持高位，且显著高于 baseline；
- `best_infer_mode = fused`，三套评估的 active mode 都是 `fused`；
- 当前结果已经包含最新主线中真正生效的 Stage2 主干升级，即**固定 `{9,21,51}` 并行多尺度 depthwise 卷积 + 全局 softmax 融合 + structural reparameterization 保留**；
- 当前结果不是旧的“Stage1 + RCVG + fusion”版本，而是已经纳入 Stage2 主干级 PoC 创新的版本。

## 2. 当前主结果核心指标

| Split | Acc | F1 | Loss |
|---|---:|---:|---:|
| valid | 99.040234375 | 99.03976236529082 | 0.02477 |
| testing_loader | 84.47481015654967 | 84.56517842581891 | 1.09217 |
| targetmini | 92.17734375 | 92.17021383204377 | 0.22036 |

说明：
- 上表采用 `0419_04-09` 当前主结果快照口径。
- `testing_loader` 必须与 `valid / targetmini` 一起看，当前主线不再接受只优化单一 split 的结果定义。

## 3. 当前主线关键配置

### 3.1 训练与选模
- `protocol = baseline-source-aligned`
- `batch_size = 32`
- `learn_rate = 0.00256`
- `scheduler = MultiStepLR`
- `milestones = [45, 75]`
- `gamma = 0.5`
- `max_epoch = 100`
- `best_epoch_display = 99`
- `final_epoch_display = 100`
- `early_stop.triggered = false`
- `use_attention = false`
- `pair_sampler_enable = false`
- `best_infer_mode = fused`
- `selected_by = testing_loader_mini_loss(legacy)`
- `fused_prefer_enable = true`
- `fused_prefer_applied_on_best = false`
- `best_mode_policy = no_harm`

### 3.2 Stage1 主线状态
- 本轮 Stage1 使用已有 priors；以下为当前主线对应的 Stage1 运行口径。
- `TRAIN_POOL_COUNT = 8`
- `POOL_CYCLE_EPOCHS = 2`
- `POOL_WARMUP_EPOCHS = 0`
- `TRAIN_ROUNDS = 1`
- `VALID_ROUNDS = 1`
- `PRIOR_AUTOTUNE = 1`
- `PRIOR_CALIBRATE = 1`
- `PRIOR_TUNE_USE_TARGET = 1`
- `PRIOR_TUNE_USE_TESTING_LOADER = 0`
- `USE_VALID_FOR_PRIOR_FIT = 1`
- `USE_VALID_FOR_ROBUST_STATS = 1`
- `STRICT_STAGE1_GATE = 1`

### 3.3 RCVG 参数
- `enable_rcvg = true`
- `rcvg_cutoff = 0.70`
- `rcvg_temp = 0.12`
- `rcvg_max_suppress = 0.08`
- `rcvg_min_keep = 0.92`

### 3.4 当前方法身份
- Stage1：`UMAP + improved HDBSCAN` 输出 soft prior，并带有 robust feature building、prior autotune / calibration、quality gate、局部专项增强、weak-zone backfill。
- Stage2：anchor / no_harm / rejectable late fusion 保留，RCVG 保留在 prior sanitize 之后、主 token 提取之前。
- 当前 Stage2 主干已包含多尺度卷积增强：
  - 固定核集合 `{9, 21, 51}`
  - 并行 depthwise 卷积分支
  - 全局可学习 softmax 融合
  - structural reparameterization 路径保留

## 4. 当前主结果的意义
- 这是当前**整体最强版本**，不是单一 split 局部最强版本。
- `valid` 达到 99.04，说明当前主线在主域上已经进入非常稳定的高精度区间。
- `targetmini` 达到 92.18，说明当前主线不仅没有牺牲目标侧，反而把目标小集结果拉到了新的高位。
- `testing_loader` 达到 84.47，说明当前主线在保持整体平衡的同时，也把 full testing 结果推到了当前高位。
- 当前结果证明：项目主收益已经不能只归结为“Stage1 prior + 工程稳态训练”，Stage2 主干级结构升级已经实际进入主结果。
- `best_infer_mode = fused` 且三套评估 active mode 都是 `fused`，说明 rejectable fusion 在当前版本不是摆设，而是主结果的一部分。
- 当前结果适合作为论文主线，因为它同时满足“结果够强”和“方法身份够完整”两点。
- 当前短板仍然存在：
  - `testing_loader` 的 loss / calibration 解释仍然需要单独写清；
  - 当前 best 仍由 `testing_loader_mini_loss(legacy)` 选出，选模口径不够“论文化”；
  - 多尺度并行分支会带来更高的显存和训练开销；
  - 需要在论文里清楚区分“核心方法创新”和“训练协议 / 调度工程”。

## 5. 当前推荐对照版本

### 5.1 关键对照版
- 推荐对照 run：`0418_14-21`
- 当前身份：**上一代 strongest-control 对照版 / 更保守主干身份对照版**

### 5.2 与当前版的关系
- `0418_14-21` 的价值不在于它是最终整体最优，而在于它代表了“在更保守主干身份下，full testing_loader 能推到什么位置”。
- `0419_04-09` 的价值在于它把主线从“Stage1 + RCVG + fusion 的强控制版”推进到“Stage2 主干也有结构升级的整体最优版”。
- 因此，两者不能互相替代：
  - `0418_14-21` 更适合作为 strongest-control 对照；
  - `0419_04-09` 更适合作为论文主结果和当前主线冻结版本。

### 5.3 为什么保留 0418 作为对照
- 它是解释“多尺度主干升级到底带来了什么”的最合适参照。
- 它有助于把“主干创新收益”与“RCVG / prior quality / strongest-control 训练收益”分开。
- 它能帮助回答论文里的关键问题：当前整体最优是否来自更完整的方法身份，而不只是来自某个 split 的局部优化。

## 6. 当前使用规则
- 后续所有论文写作、方法总结、协作问答，默认以 `0419_04-09` 为当前主结果。
- 如果需要 strongest-control 对照，默认引用 `0418_14-21`。
- 未经明确确认，不要再把 `0411` 或更早版本写成 current best。
