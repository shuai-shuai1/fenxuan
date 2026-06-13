# PAPER_WRITING_MASTER_PLAN

> 用途：作为后续论文撰写的总控说明，统一主叙事、方法身份、证据链和禁区。  
> 使用原则：这份文件只管“怎么写论文”，不负责记录全部代码细节；技术事实与参数口径以 `PROJECT_TECHNICAL_AUDIT.md` 为准。

---

## 1. 论文目标

- 面向 **EI 风格中文小论文**。
- 采用 **五段式结构**，优先追求结构清晰、叙事稳定、证据链闭环。
- 本轮目标是 **从 0 开始搭建新稿**，不是修补旧稿、拼接旧版本演化史。
- 论文目标不是强调“不断调参得到更高分”，而是清楚说明：
  - 问题是什么；
  - 为什么单阶段方法在复杂电磁条件下不稳定；
  - two-stage + no-harm soft prior 机制为什么合理；
  - RCVG 与多尺度主干增强为什么能补足困难场景。

## 2. 固定主叙事

固定使用如下主叙事句，不轻易改动：

> 在复杂电磁条件下，单阶段模型难以稳定利用不可靠先验并保持跨域泛化；为此，本文提出一种以 soft prior 为中介、以 no-harm 为约束的 two-stage 雷达信号智能分选方法，并通过 RCVG 与多尺度主干增强进一步改善困难场景表现。

写作时所有方法节、实验节、摘要节都应围绕这句话展开，不要偏离到“attention 改进史”“训练技巧堆叠”或“版本演化史”。

## 3. 固定方法身份

后续写作时，方法身份固定为以下 4 点：

- **Stage1 = soft prior construction**
  - 它负责从 robust window-level statistics 中构建 soft prior。
  - 它不是最终分类器，也不能被写成“Stage1 完成分类、Stage2 仅微调”。
- **Stage2 = baseline-like ModernTCN + anchor path**
  - 主体仍是 baseline-like 时序卷积分类器。
  - anchor path 是安全主链，也是 no-harm 的语义锚点。
- **RCVG = lightweight input modulation**
  - 它作用在 WVE/value-domain 输入表示层。
  - 它不是新 backbone，也不是 late fusion 公式本身。
- **fusion = rejectable / reliability-aware / no-harm**
  - prior 只在可靠时发挥作用。
  - 当 prior 不可靠或与 anchor 冲突时，系统应退回主链主导。

## 4. 固定实验主证据链

实验主证据链固定为三层，不再随意扩展：

### 4.1 主结果对比

- Transformer
- ModernTCN
- Proposed

主表重点放：

- Acc
- F1
- 代表性 split 的结果对比

`loss` 不进主表，只在 hardest split 或误差分析部分辅助讨论。

### 4.2 第一组消融

- Base two-stage without RCVG
- Base two-stage + RCVG

这组消融回答的问题是：

> 在不改变 two-stage 主框架身份的前提下，RCVG 是否能提高困难场景下的稳健性。

### 4.3 第二组消融

- RCVG-enhanced two-stage
- Full method

这组消融回答的问题是：

> 在已有 no-harm two-stage + RCVG 的基础上，完整方法中的主干增强是否还能带来额外收益。

## 5. 固定五段式结构

全文结构固定为：

1. **引言**
2. **问题定义与任务描述**
3. **方法**
4. **实验与分析**
5. **结论**

各节的最小职责如下：

- 引言：提出问题、说明挑战、引出 two-stage + no-harm 思路。
- 问题定义与任务描述：给出数据形式、任务目标、复杂电磁条件下的困难点。
- 方法：按 Stage1、Stage2、RCVG、rejectable fusion、多尺度主干组织。
- 实验与分析：主结果、两组消融、困难场景讨论。
- 结论：总结方法价值，不展开版本史。

## 6. 禁止事项

以下内容禁止成为主文核心：

- 不写版本演化史做主文核心。
- 不把 attention 写成主创新。
- 不把项目写成纯聚类方法。
- 不把项目写成全新 backbone 架构。
- 不把 Stage1 写成最终分类器。
- 不编造结果、模块、参数作用或启用状态。
- 不把工程技巧包装成主要方法创新。

如果某项内容只在代码里“存在过”但不是当前论文主线，就降级为：

- 补充说明
- 消融备注
- 工程实现细节

## 7. 当前材料来源

当前写作时的材料来源优先级固定如下：

1. **旧稿**：只作为素材库，不作为事实源。
2. **技术事实**：以 `PROJECT_TECHNICAL_AUDIT.md` 为准。
3. **图表和结果**：以 `D:\\fenxuan\\output\\finial结果` 为准。
4. **若代码与旧稿冲突**：以代码和审查文档为准，不反向迁就旧稿。

写作时如果出现“旧稿说法”和“当前代码事实”不一致，默认按审查文档修正，不沿用旧叙事。

## 8. 实际写作执行规则

后续真正开始写论文时，统一按下面顺序推进：

1. 先确定摘要、引言、方法总图都围绕固定主叙事展开。
2. 先写“问题定义与任务描述”，把任务边界讲清，再写方法。
3. 方法节固定按：
   - Stage1 soft prior construction
   - Stage2 baseline-like classifier
   - RCVG
   - rejectable late fusion / no-harm
   - multiscale backbone enhancement
4. 实验节先搭主结果表，再补两组消融，再补 hardest split 分析。
5. 所有结果数字、配置名、模块状态都要回查：
   - `PROJECT_TECHNICAL_AUDIT.md`
   - 对应 `final_report.json`
   - `D:\\fenxuan\\output\\finial结果`

---

## 一句话工作准则

> 这篇论文不是在讲“版本如何一路演化”，而是在讲“一个以 soft prior 为中介、以 no-harm 为约束的 two-stage 雷达信号分选方法，为什么成立、如何实现、以及为什么有效”。
