# Shopping GRPO — 单卡 RTX 5090 上的小模型 Agentic RL

[English](README.en.md) | **中文**

![Windows](https://img.shields.io/badge/OS-Windows%2010%2F11-0078D4)
![GPU](https://img.shields.io/badge/GPU-RTX%205090%2032GB-76B900)
![Method](https://img.shields.io/badge/Method-LoRA%20SFT%20%E2%86%92%20GRPO-7B61FF)
![Benchmark](https://img.shields.io/badge/Benchmark-Final--200%20Clean-F59E0B)

> 基于 [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon) 的 Windows / 单卡衍生实现。
> 用 Qwen3-0.6B 与 Qwen3-1.7B 复现 **LoRA SFT → 在线 GRPO** 的购物 Agent 后训练，并在 Final-200 Clean 上做 2×2 配对评测。
> 不需要 WSL、vLLM、Ray、bitsandbytes，也不需要合并模型。

![Final-200 主结果](docs/images/final200-results.png)

## 结论先行

| 问题 | 数据给出的回答 |
|---|---|
| **RL 能在 SFT 之上继续提升小模型吗？** | **能，但收益依赖容量。** 1.7B 上 strict 80→97（+17，McNemar p=0.0033）；0.6B 上 68→78（+10，p=0.0755），方向一致但 200 题还不足以显著。 |
| **收益如何随模型尺寸变化？** | **点估计支持“越大越吃 RL”，但交互项在 n=200 下不显著。** mean reward 增益 0.6B +0.125 vs 1.7B +0.143；DiD +0.018 [−0.119, +0.155]。机制上，1.7B 把 near-miss 救回 gold 的比例是 0.6B 的约 2 倍（22.2% vs 10.9%）。 |
| **小模型加 RL，还是直接上更大模型？** | **在本任务/本预算下，0.6B+GRPO 已经追平 1.7B SFT。** 78 vs 80（p=0.883，统计上不可区分），mean reward 0.127 vs 0.104，而参数量约为 1/3。 |
| **0.6B 上“RL 不显著”等于“RL 没用”吗？** | **不等于。** 这是一个功效不足的检验：26 个不一致对，事后功效约 0.43；mean reward 的 95% CI 已经排除 0。按当前效应量，strict 显著性大约需要 500–700 题。 |
| **小模型不如直接堆 SFT 轨迹？** | **本实验没有验证这句话。** 我们比较的是“加 RL” vs “加参数”，不是“同算力下把 SFT 数据/步数扩 3 倍” vs “加 RL”。后者是下一步最该补的对照。 |

---

## 0. 项目初心：两个问题

这个项目不是为了再刷一个 benchmark，而是想回答算力有限时很实际的两个问题：

1. **RL 能不能在 SFT 之上继续给小模型带来收益？**
2. **收益如何随模型尺寸变化？** 0.6B 和 1.7B 是“同一条曲线”，还是“越大越吃 RL”？

选择购物 Agent 作为载体，是因为它同时具备三个特点：

- **长程**：一次任务通常 6–10 轮工具调用，要搜索、开商品页、选规格、核验、购买；
- **可验证**：ShopSimulator 的 Reward v3 给出确定性的终局奖励，不依赖 LLM judge；
- **可复现**：环境、商品语料、Reward 版本和 Final-200 全部冻结，数据与训练集不重叠。

因此它适合回答“SFT 之后 RL 还有没有用”，而不是只比较“会不会输出工具调用格式”。

---

## 1. 相对上游做了什么

上游 [`shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon) 用 Linux + veRL 0.8.0 + 大显存 GPU 做 Qwen3.5-2B 的 SFT 与 GRPO。本仓库保留它的**任务协议**，替换了**训练栈**，使整个流程能在一张 32GB 消费级显卡上跑完。

| 维度 | 上游 | 本仓库 |
|---|---|---|
| 操作系统 | Linux | **Windows 10/11** |
| 硬件 | 96GB 级 GPU | **单卡 RTX 5090 32GB** |
| RL 框架 | veRL 0.8.0 + Ray | **HF Transformers + TRL `GRPOTrainer`** |
| 推理 | vLLM | **`model.generate()`，串行 rollout** |
| 并行 | 多 worker | **单进程、单卡** |
| 精度 / 微调 | BF16 | **BF16 + LoRA (r=8, α=16) + SDPA + gradient checkpointing** |
| 环境 | 独立服务 | **进程内 Flask test client，不监听端口** |
| 模型 | Qwen3.5-2B | **Qwen3-0.6B / Qwen3-1.7B** |
| 额外依赖 | WSL / vLLM / Ray / bitsandbytes | **全部不需要；不需要合并模型** |
| 数据 / 环境 / Reward | ShopSimulator v2.1、Reward v3、Final-200 Clean | **完全复用，SHA-256 冻结** |

这不是把上游代码原样搬过来，而是把训练栈换成单卡 Windows 能跑的等价实现；环境、Reward、Observation、Tool schema 和数据协议保持一致。商品语料以 19MB 压缩包随仓库分发，`prepare-env` 会校验 SHA-256、解压并构建 SQLite 索引。

---

## 2. 实验设计

### 2.1 2×2 网格

| | SFT | SFT + GRPO |
|---|---|---|
| **Qwen3-0.6B** | 68/200 | 78/200 |
| **Qwen3-1.7B** | 80/200 | **97/200** |

四个配置使用同一份数据、同一套超参、同一个评测协议。唯一变化的因素是**模型尺寸**和**是否继续做 GRPO**。

### 2.2 协议

- 数据：SFT 800/200，GRPO 1000/50，Final-200 Clean 200 题；训练集与 Final-200 的 `task_id` 不重叠。
- 评测：**greedy**（`do_sample=false`）、seed 42、总上下文 8192、搜索观察 1024、单次工具调用 128 tokens、最多 36 轮。
- 严格成功（strict）：终局为 `gold_purchase` **且** `reward_valid=true`。部分正确（`partial_alternative_purchase`）不计入 strict，但会体现在 mean reward 里。
- 统计：逐题配对 McNemar 精确检验；mean reward 差用 200 题 bootstrap 20,000 次给 95% CI；单配置给 Wilson 95% CI。
- 200 题主表只有 SFT/GRPO 四个配置。**base 模型没有做 200 题全量评测**；图 2 的 base 列是同一道题的单条示例，用来说明“协议学习”，不是 200 题基线。

### 2.3 为什么先跑 50 题，再跑 200 题

50 题 pilot 曾给出 1.7B SFT 19/50、GRPO 18/50 的结果，看起来“GRPO 没用”。但 50 题只有 7 个不一致对，任何配对检验都没有功效。扩到 200 题后，1.7B 的结果翻成 97 vs 80（p=0.0033）。这是一次典型的**小样本假阴性**，也是本报告坚持给 CI 和配对检验、而不是只报一个百分比的原因。

---

## 3. 主结果

### 3.1 四个配置

| 配置 | strict | 95% Wilson CI | mean reward |
|---|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 = 34.0% | [27.8, 40.8] | +0.0021 |
| Qwen3-0.6B SFT + GRPO | 78/200 = 39.0% | [32.5, 45.9] | +0.1269 |
| Qwen3-1.7B SFT | 80/200 = 40.0% | [33.5, 46.9] | +0.1040 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 = 48.5%** | **[41.7, 55.4]** | **+0.2468** |

### 3.2 配对比较

“仅在后者成功 / 仅在前者成功”分别是不一致对的两个方向；McNemar 检验的就是这两个数是否对称。

| 对比（前 → 后） | 仅在后者成功 | 仅在前者成功 | McNemar p | mean reward 差 [95% CI] |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B SFT → 1.7B SFT | 31 | 19 | 0.1189 | +0.102 [−0.006, +0.213] |
| 0.6B GRPO → 1.7B GRPO | 34 | 15 | **0.0094** | +0.120 [+0.010, +0.231] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.132, +0.089] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

**怎么读这张表：**

- **1.7B 上的 RL 增益是稳的**：24 个“只有 GRPO 对”的题，对 7 个“只有 SFT 对”的题，p=0.0033；mean reward 也同向显著。
- **0.6B 上的 strict 增益方向一致，但没过线**：18 vs 8，p=0.0755；mean reward 的 CI 排除 0，说明策略确实在往正确方向走。
- **“模型变大”本身不显著**：1.7B SFT 对 0.6B SFT 是 31 vs 19，p=0.1189。**“变大 + RL”才显著**：1.7B GRPO 对 0.6B GRPO 是 34 vs 15，p=0.0094。
- **0.6B GRPO 与 1.7B SFT 统计上不可区分**：78 vs 80，24 vs 22，p=0.883。这是“RL 可以替代一部分参数规模”的直接证据。
- **最强与最弱的差距很大**：1.7B GRPO 对 0.6B SFT 是 40 vs 11，p=5.7e−5。

---

## 4. 分析一：0.6B 上 RL 到底有没有用？

**结论：有正向收益，但 strict 显著性被 200 题的功效卡住了；不能说“RL 对小模型无效”。**

三个层面要分开看：

1. **strict 计数**：68→78，+10 题（+5.0pt），18 个 GRPO 独赢对 8 个 SFT 独赢，p=0.0755。按 0.05 阈值不显著。
2. **mean reward**：+0.125，bootstrap 95% CI [+0.039, +0.213]，**排除 0**。奖励是连续信号，它比 strict 计数更早显示“策略变好了”。
3. **功效**：这个比较只有 26 个不一致对。按观察到的效应量做事后估算，检验功效约 **0.43**；也就是说，即使真实效应就是现在这样，这个设计也只有约 43% 的概率能测到显著。p=0.076 不是“没有效应”的证据，而是“样本不够”的证据。

50 题 pilot 是一个反面教材：1.7B SFT 19/50、GRPO 18/50，看起来完全没收益；扩到 200 题后是 80 vs 97。**在小样本上，不要用“不显著”下“无效”的结论。**

要把 0.6B 的 strict 结论钉死，最直接的做法是把评测从 200 扩到 **500–700 题**（按当前效应量），或者增加训练/评测 seed。以当前 16–17 秒/题的速度，600 题约 3 小时/配置，是可以接受的。

---

## 5. 分析二：收益如何随模型尺寸变化？

### 5.1 点估计：1.7B 的 strict 增益更大

| 指标 | 0.6B | 1.7B | 差值（1.7B − 0.6B） |
|---|---:|---:|---:|
| strict 增益 | +10（+5.0pt） | +17（+8.5pt） | +7pt，bootstrap 95% CI [0, +10] |
| mean reward 增益 | +0.125 | +0.143 | +0.018，95% CI [−0.119, +0.155] |
| near-miss 救回率 | 6/55 = 10.9% | 12/54 = 22.2% | 约 2.0× |
| wrong purchase 救回率 | 11/72 = 15.3% | 11/62 = 17.7% | 1.16× |

两个交互项都没有稳稳越过 0：mean reward 的 DiD CI 很宽，strict 的 DiD CI 刚好碰到 0。**所以“越大越吃 RL”目前只能算方向性证据，不能写成已证实的定律。**

### 5.2 机制：大模型更能把“差一点”推过线

把 SFT 的失败按原因拆开，看 GRPO 能救回多少：

| SFT 失败类型 | 0.6B 被 GRPO 救回 | 1.7B 被 GRPO 救回 |
|---|---:|---:|
| 错买（wrong purchase） | 11/72 = 15.3% | 11/62 = 17.7% |
| 买错变体（near-miss） | 6/55 = 10.9% | 12/54 = **22.2%** |
| reward 不可验证 | 1/4 | 1/3 |
| 重复循环 | 0/1 | 0/1 |

**大模型把 near-miss 翻成 gold 的能力约是小模型的两倍**；而“完全买错”的题两者都难救（15.3% vs 17.7%）。这说明 GRPO 的增益不是“教会模型做事”，而更像**把模型已经能走到的接近正确的轨迹推过线**。模型越强，可转化的 near-miss 越多，RL 的边际收益越容易体现为 strict 提升。

这也解释了为什么 1.7B 的 p 值更小：不只是效应量略大，还因为 24:7 的不对称更极端。**不要把 p 值大小直接当成效应量大小。**

### 5.3 “RL 替代参数规模”成立吗？

在这个任务/预算下，**成立**：

- 0.6B SFT + GRPO：78/200，mean +0.127；
- 1.7B SFT：80/200，mean +0.104；
- 两者 strict 差异 p=0.883，统计上不可区分；0.6B 的 mean 还略高 0.023。

也就是说，**与其把 0.6B 换成 1.7B 再做 SFT，不如给 0.6B 加一轮 GRPO**——至少在这个购物任务、这个数据量、这个训练预算下是这样。推理侧 0.6B 的参数规模约为 1.7B 的 1/3，工程性价比更高。

但要注意，这**不等于**“RL 比更多 SFT 数据更划算”。我们缺少一组关键对照：

> 把 0.6B 的 SFT 数据/步数扩到与 GRPO 同算力，再和 0.6B SFT+GRPO 比。

只有补上这组，才能回答“小模型该投数据还是投 RL”。目前能说的是：**在本实验的预算分配下，RL 是比“换更大模型”更便宜的那条路。**

---

## 6. 分析三：行为与错误结构

### 6.1 结果构成

| 指标 | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|
| gold | 68 | 78 | 80 | **97** |
| wrong purchase | 72 | 56 | 62 | **52** |
| wrong variant（partial） | 55 | 60 | 54 | **47** |
| other（不可验证/循环/超限等） | 5 | 6 | 4 | 4 |
| 成功轨迹平均轮数 | 7.96 | 7.12 | 7.71 | **7.04** |
| ≤6 轮结束的题 | 7 | 68 | 20 | **83** |
| 触达 max_turns=36 | 0 | 0 | 0 | 0 |

两个细节值得注意：

- **1.7B GRPO 同时压低了错买（62→52）和买错变体（54→47）**，没有引入新的协议类失败（无 repeat_loop、无 context limit、无 unterminated）。这是健康信号：不是拿“乱买”换成功率。
- **0.6B GRPO 的错买从 72 降到 56，但买错变体从 55 升到 60**。它把一部分“完全买错”推到了“接近正确”，但还没有能力把 near-miss 全部转成 gold。这和 5.2 的机制一致：小模型的 RL 收益更多停留在“部分正确”层，strict 转化率低。

### 6.2 行为变化：更果断，但不是无脑买

1.7B 的成功轨迹从平均 7.7 轮降到 7.0 轮，≤6 轮结束的题从 20 增加到 83。典型路径从

```text
search → 点商品 → 选规格 → Features → Prev → Description → Prev → Buy Now
```

缩短为

```text
search → 点商品 → 选规格 → Buy Now
```

这是不是“闭眼买”？看数据：

- 1.7B GRPO 的 ≤6 轮题：83 题，42 题 gold（50.6%），21 题错买，19 题 near-miss；
- 8 轮题：85 题，36 题 gold（42.4%），25 题错买，21 题 near-miss。

**快买组的成功率反而更高**（50.6% vs 42.4%），说明 GRPO 学到的是“该省的信息浏览步骤可以省”，而不是“看到商品就买”。但 21 次快买错买也提醒：速度提升不是没有代价的。

### 6.3 失败集合是不对称的

- 1.7B SFT 失败的 120 题里，GRPO 救回 24 题；其中错买 11/62，near-miss 12/54。
- 1.7B GRPO 失败的 103 题里，SFT 只能做对 7 题（错买 5/52，near-miss 2/47）。

**GRPO 丢掉的是“真难题”，SFT 丢掉的是更多“差一点”的题。** 这解释了为什么 net 是 +17，而不是“互有胜负、抵消”。

---

## 7. 分析四：为什么训练 reward 曲线是平的？

| 训练指标（250 步） | 数值 |
|---|---:|
| OLS 斜率 | +0.042 reward / 100 步，95% CI [−0.088, +0.084] |
| 前 50 步 vs 后 50 步 | −0.100 vs −0.043，Mann-Whitney p=0.620 |
| Spearman(step, reward) | +0.059，p=0.355 |
| 零方差组占比 | 8.8% |
| 单步 reward sd | 约 0.46 |
| 完成长度（前 20 步 → 后 20 步） | 177 → 169 tokens |
| entropy（前 20 步 → 后 20 步） | 0.082 → 0.099（未塌缩） |
| 单步耗时中位数 / 均值 | 148 s / 227 s |
| 累计 GPU 计算时间 | 15.76 h |
| 墙钟时间 | 约 21.6 h（含一次 5 h 卡死） |

训练 reward 统计上**全程是平的**，但评测 strict 从 80 涨到 97。两者不矛盾，原因有四条：

1. **训练 reward 的噪声远大于信号。** 每一步只抽 1 个任务 × 8 条 rollout，单步 sd 约 0.46；250 步总共约 2000 条轨迹，训练池 1000 题，约 2 epoch。10 步窗口均值上下浮动 ±0.2 是正常的。
2. **训练用温度 0.9 采样，评测是 greedy。** 采样均值包含大量探索噪声；greedy 只走一条最可能的路径。GRPO 真正改变的是“最高概率那条轨迹”的质量——比如把 Buy Now 的概率提前，采样均值看不出来，greedy 立刻受益。
3. **奖励是稀疏闸门。** gold=+1.0、错买=−0.85，一个错买抵消多个部分替代。训练均值被少量错买拖住，而 strict 只数 gold。
4. **8.8% 的组完全没有梯度**（组内 8 条 reward 相同）。这些步对策略没有贡献，只消耗算力。

**实践含义：不要用训练 reward 做 early stop 或 checkpoint 选择。** 应该用一份 held-out 的 greedy 评测；训练 reward 只能用来发现“是否塌缩/是否全零方差”，不能用来判断策略质量。

---

## 8. 分析五：117 题可解，83 题谁都不会

200 题里，**83 题（41.5%）四个配置全都没做对**；被至少一个配置解出的只有 **117 题**。以这 117 题为分母：

| 配置 | 解出 | 占可解集 | 独占解出（其它三个都失败） |
|---|---:|---:|---:|
| 0.6B SFT | 68 | 58.1% | 1 |
| 0.6B GRPO | 78 | 66.7% | 4 |
| 1.7B SFT | 80 | 68.4% | 4 |
| **1.7B GRPO** | **97** | **82.9%** | **9** |

这比“48.5% 成功率”更能说明问题：**在确实能做到的题里，1.7B GRPO 已经拿下 83%**。剩下的提升空间主要不在“同一批题做得更好”，而在那 83 道谁都不会的题。

### 8.1 难度不是显式约束的简单函数

| 分组 | n | 1.7B GRPO strict |
|---|---:|---:|
| 规格键 1 个 | 156 | 48.7% |
| 规格键 2 个 | 41 | 46.3% |
| 规格键 3+ 个 | 3 | 66.7% |
| 指令短（<45 字） | 19 | 52.6% |
| 指令中（45–75 字） | 107 | 56.1% |
| 指令长（≥75 字） | 74 | 36.5% |
| 有价格上限 | 187 | 47.6% |
| 无价格上限 | 13 | 61.5% |

- **规格键数量没有单调效应**：1 个和 2 个差不多，3+ 只有 3 题、不能下结论。
- **长指令明显更难**：36.5% vs 56.1%。信息更多不等于更容易，可能是长指令同时引入了更多约束/更长的搜索词。
- 价格上限和无上限的差异只有 13 题对 187 题，不能过度解读。

“83 题全灭”与“45 题四配置全对”的画像对比：

| | 全灭（n=83） | 全对（n=45） |
|---|---:|---:|
| 平均规格键数 | 1.22 | 1.20 |
| 有价格上限 | 95.2% | 86.7% |
| 有品牌要求 | 3.6% | 8.9% |
| 平均指令长度 | 73.3 字 | 61.0 字 |

全灭题的平均指令更长、几乎都带价格上限，但规格键数量和全对题几乎一样。**难度不是由这些显式字段线性决定的**；更可能来自搜索检索命中、商品页规格数据缺失/畸形、或 Reward 判定边界。

### 8.2 没有单一“坏类目”

n≥6 的一级类目：

| 类目 | n | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|---:|
| 彩妆/香水/美妆工具 | 9 | 44.4% | 33.3% | 33.3% | 33.3% |
| 咖啡/麦片/冲饮 | 8 | 50.0% | 50.0% | 37.5% | 62.5% |
| 乐器/吉他/钢琴/配件 | 6 | 16.7% | 16.7% | 33.3% | 33.3% |
| 住宅家具 | 6 | 16.7% | 33.3% | 50.0% | 50.0% |
| 女鞋 | 6 | 100% | 100% | 83.3% | 100% |
| 宠物/宠物食品及用品 | 6 | 33.3% | 50.0% | 50.0% | 50.0% |

- 彩妆类 9 题，GRPO 在 0.6B 上反而从 44.4% 掉到 33.3%，1.7B 持平；这是噪声还是真实退化，需要更多样本。
- 咖啡、乐器、住宅家具在 1.7B 上有正向变化；女鞋在四个配置里都接近满分。
- 每组只有 6–9 题，**只能当线索，不能当结论**。

全灭题的类目分布也很分散：彩妆 5 题，婴童 3，美容护肤 3，住宅家具 3，床上用品 3，饰品 3，生活电器 3，乐器 3，咖啡 3……**没有哪一个类目单独贡献了大部分失败**。这更像数据/检索/判定的长尾问题，而不是某一类商品整体不可做。

### 8.3 4 个 reward_unverifiable

1.7B GRPO 的 4 个 `reward_unverifiable` 是 task **13679、12128、10467、9819**，在所有配置里都拿 0。它们会永久压低上限约 2%，建议优先核对 gold 商品是否可达、规格是否在商品页里、Reward 是否能判 valid。

---

## 9. 一条完整轨迹：base → SFT → GRPO

![同一道购物题在三个 checkpoint 上的表现](docs/images/trajectory-2449.png)

这是 Final-200 的 task #2449（小份装炼乳），同一个环境、同一套 greedy 解码，只换 checkpoint：

- **Base Qwen3-1.7B**：模型其实“知道”要搜什么，输出了语义正确的 JSON，但没有 `<tool_call>` 包装，协议解析失败 → `invalid_tool_call`，1 轮结束。**它缺的是格式，不是知识。**
- **+ LoRA SFT**：格式学会了，能完整走 8 轮；但它打开了一个 350g 的炼乳，而用户要的是 10–15g × 15 包 → `wrong_purchase`。**它学会了“怎么调用”，还没学会“买哪个”。**
- **+ GRPO**：搜索词直接带上“小份装 10–15g 15包”，打开展艺 13g×15 条装（¥8），选中正确规格，查看描述确认，6 轮 `buy_now` → `gold_purchase`，reward +1.00。**它学会了“买哪个”。**

这张图是单题示例，不是 200 题的平均；它想说明的是机制：**SFT 主要教协议，GRPO 主要教决策。** 这也和 5.2 的 near-miss 分析对上：GRPO 把“接近正确”的轨迹推过线，而不是从零教会模型购物。

---

## 10. 训练配置与成本

### 10.1 超参

| 参数 | SFT | GRPO | 评测 |
|---|---:|---:|---:|
| 总上下文（含工具观察） | 8192 | 8192 | 8192 |
| 单次工具调用生成上限 | 128 | 128 | 128 |
| 工具轮数上限 | 教师完整轨迹，超长分窗 | 36 | 36 |
| 搜索观察压缩预算 | 1024 | 1024 | 1024 |
| 梯度微批 | 1 | 1 | 单条推理 |
| 梯度累积 | 8 | 8 | — |
| 每个优化步的任务数 | 8 个窗口 | 1 个任务 × 8 条 rollout | — |
| 学习率 | 1e-4 | 1e-5 | — |
| epoch / steps | 2 epoch，204 步 | 250 步 | — |
| LoRA rank / alpha | 8 / 16 | 继承 SFT adapter | 加载对应 adapter |
| 采样温度 | — | 0.9 | greedy |
| KL beta / clip epsilon | — | 0 / 0.2 | — |

### 10.2 成本

| 阶段 | 规模 | 记录 |
|---|---|---|
| SFT 1.7B | 204 次更新（2 epoch，814 个窗口/epoch） | loss 0.1543，token acc 0.9702 |
| GRPO 1.7B | 250 次更新，250 × 8 = 2000 条轨迹 | 15.76 h GPU 计算；21.6 h 墙钟（含 5 h 卡死） |
| 200 题评测 | 4 个配置 × 200 题 | 约 16–17 s/题，约 1 h/配置 |

单步 GRPO 的中位耗时 148 s，均值 227 s；有 34 步超过 400 s。长尾主要来自长轨迹和偶发的环境页面渲染。

### 10.3 软件栈

- **本次结果实测**：Windows 11、Python 3.13.5、torch 2.7.1+cu128、Transformers 4.57.3、TRL 1.14.1、PEFT 0.16.0、datasets 4.8.4。
- `requirements-training.txt` 给出的是接口验证过的版本（TRL 1.14.0、Transformers 5.17.0、PEFT 0.21.0、datasets 5.0.1）。装完后先跑 `check`，确认 `rollout_func`、`env_mask`、chunked SFT 接口都存在。
- 建议 Python **3.11**；3.13.5 在长评测中出现过一次解释器级崩溃（见 12.2）。
- RTX 5090 是 Blackwell，需要 CUDA 12.8+ 的 PyTorch 构建；仅 `torch.cuda.is_available()` 为真不足以确认兼容，`check --cuda-generate` 会做一次真实生成。

---

## 11. 快速开始

### 11.1 准备

```powershell
git clone https://github.com/kustcl/shopping-grpo-win5090.git
Set-Location .\shopping-grpo-win5090

# 建议在 Python 3.11 环境里
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 先装 CUDA 12.8 的 PyTorch（按你的驱动选择）
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt

# 模型不随仓库分发；下载 Qwen3-0.6B / 1.7B 到本地
$ModelPath06 = 'D:\models\Qwen3-0.6B'
$ModelPath17 = 'D:\models\Qwen3-1.7B'

# 校验商品语料 SHA-256、解压、构建 SQLite 索引
python -X utf8 run.py prepare-env

# 环境/接口/显存快速检查
python -X utf8 run.py --model "$ModelPath17" check --audit-sft --cuda-generate --simulator
```

模型下载：[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)；国内可用 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-0.6B) 镜像。仓库不包含权重或 tokenizer。

### 11.2 0.6B：SFT → GRPO → 评测

```powershell
python -X utf8 run.py --model "$ModelPath06" sft `
  --output outputs/sft `
  --epochs 2 --learning-rate 1e-4 `
  --batch-size 1 --gradient-accumulation-steps 8 `
  --context-tokens 8192 --max-new-tokens 128 --observation-tokens 1024 `
  --lora-rank 8 --lora-alpha 16 --save-steps 25 `
  --swanlab-project shopping-qwen3-06b-win5090 `
  --run-name sft-qwen3-06b-win5090

python -X utf8 run.py --model "$ModelPath06" grpo `
  --sft-adapter outputs/sft/final --output outputs/grpo `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-project shopping-qwen3-06b-win5090 `
  --run-name grpo-qwen3-06b-win5090

python -X utf8 run.py --model "$ModelPath06" evaluate `
  --split final --adapter outputs/grpo/final `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --output outputs/grpo-final200.json
```

### 11.3 1.7B：与 0.6B 完全相同的配置，只换模型和输出目录

```powershell
python -X utf8 run.py --model "$ModelPath17" sft `
  --output outputs/sft-17b `
  --epochs 2 --learning-rate 1e-4 `
  --batch-size 1 --gradient-accumulation-steps 8 `
  --context-tokens 8192 --max-new-tokens 128 --observation-tokens 1024 `
  --lora-rank 8 --lora-alpha 16 --save-steps 25 `
  --swanlab-project shopping-qwen3-17b-win5090 `
  --run-name sft-qwen3-17b-win5090

python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final --output outputs/grpo-17b `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --batch-size 1 --gradient-accumulation-steps 8 --num-generations 8 `
  --learning-rate 1e-5 --temperature 0.9 --epochs 1 --max-steps 250 --save-steps 10 `
  --swanlab-project shopping-qwen3-17b-win5090 `
  --run-name grpo-qwen3-17b-win5090

python -X utf8 run.py --model "$ModelPath17" evaluate `
  --split final --adapter outputs/grpo-17b/final `
  --context-tokens 8192 --max-new-tokens 128 --max-turns 36 --observation-tokens 1024 `
  --output outputs/grpo17b-final200.json
```

如果不想用 SwanLab 云端，把 `--swanlab-mode disabled` 加到 SFT/GRPO 命令里。默认每 50 步保存、只保留最近 2 个 checkpoint；正式跑建议改成 `--save-steps 10`，并把 `save_total_limit` 调到 6（见 12.3）。

### 11.4 小规模验收

```powershell
python -X utf8 run.py --model "$ModelPath17" sft `
  --max-steps 1 --output outputs/sft-smoke --run-name sft-win5090-smoke
python -X utf8 run.py --model "$ModelPath17" grpo `
  --max-steps 1 --sft-adapter outputs/sft-smoke/final `
  --output outputs/grpo-smoke --run-name grpo-win5090-smoke `
  --swanlab-mode disabled
```

小规模运行不能证明最长序列一定安全；正式训练时关注 GPU 峰值显存。显存接近上限时，优先把 SFT/GRPO/评测统一改成 `--context-tokens 6144`，微批保持 1。

### 11.5 续跑

```powershell
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final `
  --output outputs/grpo-17b `
  --resume-from-checkpoint outputs/grpo-17b/checkpoint-180 `
  --run-name grpo-qwen3-17b-win5090-resume
```

续跑保持原参数和输出目录；非空输出目录且未指定续跑会拒绝覆盖。断点续跑会新建一条 SwanLab 实验。

---

## 12. 可复现性与已知问题

### 12.1 已验证的复现路径

- 商品语料：`environments/.../data/fine_items_eval_train_all.json.gz`（19MB，解压后 134MB），`prepare-env` 校验 SHA-256 并构建索引。
- 环境：ShopSimulator v2.1，Reward v3，Observation v2，Tool schema v2；`embedded_factory()` 用 Flask test client 在训练进程内跑，不监听端口。
- 数据：`data/sft/{train,validation}.jsonl`、`data/grpo/{train,validation}.jsonl`、`data/evaluation/tasks.jsonl`；`audit_splits()` 检查 task_id 不重叠。
- 评测：`evaluate --split final` 对应 `evaluation/tasks`；strict 定义和结果字段见 `docs/results/final200-summary.json`。
- 图表：`python docs/make_figures.py` 可从 `docs/results/final200-summary.json` 和 `docs/trajectories/task-2449-*.json` 重新生成两张图（需要 matplotlib）。

### 12.2 两个环境级问题（不是模型问题）

1. **Jinja 模板卡死**：一次 5 小时无进度，py-spy 栈为 `Lexer.tokeniter (jinja2)` ← `render_template_string` ← `map_action_to_html (engine.py:91)`，由畸形商品页数据（ASIN `919989593603` 的 `options` 字段）偶发触发。定位后从 `checkpoint-180` 续跑，损失 7 步。**这不是训练逻辑死锁，重跑/换 checkpoint 可以恢复。**
2. **CPython 3.13.5 解释器级崩溃**：50 题 SFT 评测时出现一次 `Fatal Python error: _PyEval_EvalFrameDefault: Executing a cache.`，无法用 `try/except` 捕获；重跑一次通过。200 题评测未再发生。建议用 Python 3.11，或对长评测做逐题落盘 + 自动重启。

### 12.3 checkpoint 轮转

`save_total_limit=2` 导致 0.6B 和 1.7B 都只剩 `checkpoint-240`、`checkpoint-250` 和 `final`；171–180 的峰值区参数已不可回溯。要分析训练中段，必须把 `save_total_limit` 调到 6 左右（每步多存约 12–25MB，成本可忽略），或重新训练 180 步（约 10–12 h）。

### 12.4 评测显存

200 题连续评测中观察到显存随 KV cache 从约 12GB 爬到 31.6GB，但单题耗时稳定（约 16–17 s），不是泄漏。建议每 50 题重启一次评测进程，避免在 32GB 卡上贴边。

### 12.5 已知噪声

`swanlab ... Upload failed`、启动时的 `UnicodeDecodeError` 都不影响本地结果；前者是云端上传，后者是控制台编码。正式跑建议 `-X utf8`。

---

## 13. 局限与下一步

### 局限

- **单次 greedy 评测**：每题只有一条确定性轨迹，没有 seed 方差；绝对分数会随解码设置变化，配对结论通常更稳。
- **n=200 对交互效应不够**：0.6B 的 strict 显著性和“尺寸 × RL”交互都还在功效边缘；文中已给 CI，不要把“不显著”读成“无效应”。
- **base 没有 200 题全量基线**：base 模型不遵循工具协议，strict 近 0 是结构性结果；图 2 只做单题定性。
- **0.6B 基线是较早一次运行**：同任务、同代码、同协议，配对有效；若环境代码后续改动，需要复核。
- **中间 checkpoint 丢失**：见 12.3，无法分析 171–180 峰值区的参数。
- **没有同算力 SFT 数据扩展对照**：所以不能回答“小模型该投数据还是投 RL”。

### 下一步（按性价比排序）

1. **审计 83 道全灭题**：先查 gold 商品是否可达、规格是否在商品页、Reward 是否可判 valid；4 个 `reward_unverifiable` 优先。数据问题的上限收益比任何超参都大。
2. **把 0.6B 评测扩到 600 题**：约 3 h/配置，把 p=0.076 变成确定结论，同时估计尺寸交互的真实大小。
3. **补同算力对照**：0.6B SFT 用 3× 数据/步数 vs 0.6B SFT+GRPO。这是回答“投数据还是投 RL”的直接实验。
4. **降低 GRPO 方差**：保持总 rollout 数不变，把 `batch_size` 从 1 提到 4（每步 4 个任务 × 8 采样，grad accum 2），零方差优化步会明显减少。纯配置改动，不动 Reward/环境。
5. **给 checkpoint 留余地**：`save_total_limit` 调到 6，成本可忽略。
6. **再上一档模型（4B）**：117 题可解集里 1.7B 已拿下 83%，4B 若能到 90% 就是 +7 题左右；成本约 2–2.5×，建议在数据问题修完后再做。

---

## 14. 归因、许可与引用

### 14.1 归因

- 上游项目：[`YYHDBL/shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon)（任务定义、SFT/GRPO 数据、Final-200 协议）。
- 环境：[`ShopAgent-Team/ShopSimulator`](https://github.com/ShopAgent-Team/ShopSimulator)（ShopSimulator v2.1、Reward v3、Observation v2、Tool v2）。
- 模型：[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) / [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)。
- 本仓库的 Windows 单卡训练栈、TRL 适配、进程内模拟器、评测/分析脚本和图表为原创胶水代码。

### 14.2 许可

截至 2026-12，上游 `shopping-grpo-longhorizon` 与 `ShopSimulator` 仓库**均未声明许可证**。本仓库的原创胶水代码按 MIT 发布；上游代码、数据、环境与商品语料的权利归各自作者，转载/商用前请先联系上游。详见 [`NOTICE.md`](NOTICE.md)。

### 14.3 引用

如果这个项目对你有帮助，可以引用：

```bibtex
@misc{shopping-grpo-win5090,
  title  = {Shopping GRPO: Small-Model Agentic RL on a Single RTX 5090},
  author = {kustcl},
  year   = {2026},
  url    = {https://github.com/kustcl/shopping-grpo-win5090}
}
```

也请引用上游：

```bibtex
@misc{shopping-grpo-longhorizon,
  title  = {Shopping GRPO: Reproducible Long-Horizon Shopping Agent RL},
  author = {YYHDBL},
  year   = {2026},
  url    = {https://github.com/YYHDBL/shopping-grpo-longhorizon}
}
```

---

## 15. 一句话总结

**在这个购物任务上，GRPO 能带来真实但依赖容量的收益：1.7B 上显著（97 vs 80，p=0.0033），0.6B 上方向一致但受 200 题功效限制未达显著（78 vs 68，p=0.076，效应量并不更小）。从工程性价比看，0.6B SFT+GRPO 已经追平 1.7B SFT，是当前最划算的配置；1.7B SFT+GRPO 是最强配置（48.5%，可解集利用率 83%），其额外收益主要来自把 near-miss 轨迹转成正确购买——这部分能力确实需要模型先“够聪明”。下一步最该做的是排查那 83 道无人能解的题，而不是继续堆模型。**
