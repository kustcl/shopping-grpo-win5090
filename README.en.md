# Shopping GRPO — Small-Model Agentic RL on a Single RTX 5090

**English** | [中文](README.md)

![Windows](https://img.shields.io/badge/OS-Windows%2010%2F11-0078D4)
![GPU](https://img.shields.io/badge/GPU-RTX%205090%2032GB-76B900)
![Method](https://img.shields.io/badge/Method-LoRA%20SFT%20%E2%86%92%20GRPO-7B61FF)
![Benchmark](https://img.shields.io/badge/Benchmark-Final--200%20Clean-F59E0B)

> A Windows / single-GPU derivation of [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon).
> We reproduce **LoRA SFT → online GRPO** for a shopping agent with Qwen3-0.6B and Qwen3-1.7B, then run a paired 2×2 evaluation on Final-200 Clean.
> No WSL, vLLM, Ray, bitsandbytes, or model merging required.

![Final-200 main results](docs/images/final200-results.png)

## TL;DR

| Question | What the data says |
|---|---|
| **Can RL improve a small model on top of SFT?** | **Yes, but the gain depends on capacity.** On 1.7B, strict success goes 80 → 97 (+17, McNemar p = 0.0033); on 0.6B, 68 → 78 (+10, p = 0.0755) — same direction, not significant at n = 200. |
| **How does the gain scale with model size?** | **Point estimates favor "bigger models benefit more from RL", but the interaction is not significant at n = 200.** Mean-reward gain is +0.125 for 0.6B vs +0.143 for 1.7B; DiD = +0.018 [−0.119, +0.155]. Mechanistically, 1.7B converts near-misses into gold about twice as often as 0.6B (22.2% vs 10.9%). |
| **Small model + RL, or just a bigger model?** | **Under this task and budget, 0.6B + GRPO already matches 1.7B SFT.** 78 vs 80 (p = 0.883, statistically indistinguishable), mean reward 0.127 vs 0.104, at roughly 1/3 the parameters. |
| **Does "not significant on 0.6B" mean "RL does not work"?** | **No.** It is an underpowered test: 26 discordant pairs, post-hoc power ≈ 0.43; the 95% CI on mean reward already excludes 0. At the observed effect size, strict significance would need roughly 500–700 tasks. |
| **Is RL worse than simply adding more SFT data?** | **This experiment did not test that.** We compare "add RL" vs "add parameters", not "spend the same compute on 3× more SFT data/steps" vs "add RL". That is the most important missing control. |

---

## 0. Why this project exists: two questions

This is not another benchmark chase. It started from two practical questions under a tight compute budget:

1. **Can RL still improve a small model after SFT?**
2. **How does the benefit change with model size?** Are 0.6B and 1.7B on the same curve, or does a larger model benefit more from RL?

A shopping agent is a good carrier because it has three properties at once:

- **Long-horizon**: a task usually takes 6–10 tool calls — search, open a product, choose a variant, verify, purchase.
- **Verifiable**: ShopSimulator Reward v3 gives a deterministic terminal reward, with no LLM judge.
- **Reproducible**: environment, catalog, reward version and Final-200 are frozen; training and evaluation tasks do not overlap.

That makes it suitable for asking "does RL still help after SFT", rather than only measuring "can the model emit the tool-call format".

---

## 1. What is different from upstream

Upstream [`shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon) uses Linux + veRL 0.8.0 + a large-memory GPU for Qwen3.5-2B SFT and GRPO. This repository keeps the **task protocol** and replaces the **training stack**, so the whole pipeline fits on one 32 GB consumer GPU.

| Dimension | Upstream | This repository |
|---|---|---|
| OS | Linux | **Windows 10/11** |
| Hardware | 96 GB-class GPU | **Single RTX 5090 32 GB** |
| RL framework | veRL 0.8.0 + Ray | **HF Transformers + TRL `GRPOTrainer`** |
| Inference | vLLM | **`model.generate()`, serial rollout** |
| Parallelism | Multi-worker | **Single process, single GPU** |
| Precision / tuning | BF16 | **BF16 + LoRA (r=8, α=16) + SDPA + gradient checkpointing** |
| Environment | Standalone service | **In-process Flask test client, no listening port** |
| Models | Qwen3.5-2B | **Qwen3-0.6B / Qwen3-1.7B** |
| Extra deps | WSL / vLLM / Ray / bitsandbytes | **None; no model merge** |
| Data / env / reward | ShopSimulator v2.1, Reward v3, Final-200 Clean | **Reused verbatim, SHA-256 frozen** |

This is not a copy of upstream code. The training stack is an equivalent implementation that runs on single-GPU Windows; the environment, reward, observation, tool schema and data protocol stay identical. The 19 MB compressed product catalog ships with the repository; `prepare-env` verifies its SHA-256, unpacks it and builds the SQLite index.

---

## 2. Experimental design

### 2.1 The 2×2 grid

| | SFT | SFT + GRPO |
|---|---|---|
| **Qwen3-0.6B** | 68/200 | 78/200 |
| **Qwen3-1.7B** | 80/200 | **97/200** |

All four configurations use the same data, the same hyperparameters and the same evaluation protocol. The only factors that change are **model size** and **whether GRPO is applied**.

### 2.2 Protocol

- Data: SFT 800/200, GRPO 1000/50, Final-200 Clean 200 tasks. Training and Final-200 `task_id`s do not overlap.
- Evaluation: **greedy** (`do_sample=false`), seed 42, total context 8192, search observation 1024, 128 tokens per tool call, at most 36 turns.
- Strict success: terminal result is `gold_purchase` **and** `reward_valid=true`. `partial_alternative_purchase` does not count as strict but is reflected in mean reward.
- Statistics: per-task paired exact McNemar; mean-reward difference with a 20,000-sample bootstrap 95% CI; Wilson 95% CI per configuration.
- The Final-200 main table contains only the four SFT/GRPO configurations. **The base model was not evaluated on all 200 tasks**; the base column in Figure 2 is a single illustrative episode showing protocol learning, not a 200-task baseline.

### 2.3 Why run 50 tasks first, then 200

The 50-task pilot gave 1.7B SFT 19/50 and GRPO 18/50, which looked like "GRPO does nothing". But 50 tasks produced only 7 discordant pairs, so no paired test had power. After expanding to 200 tasks, 1.7B became 97 vs 80 (p = 0.0033). This is a textbook **small-sample false negative**, and the reason this report insists on CIs and paired tests rather than a single percentage.

---

## 3. Main results

### 3.1 Four configurations

| Configuration | Strict | 95% Wilson CI | Mean reward |
|---|---:|---:|---:|
| Qwen3-0.6B SFT | 68/200 = 34.0% | [27.8, 40.8] | +0.0021 |
| Qwen3-0.6B SFT + GRPO | 78/200 = 39.0% | [32.5, 45.9] | +0.1269 |
| Qwen3-1.7B SFT | 80/200 = 40.0% | [33.5, 46.9] | +0.1040 |
| **Qwen3-1.7B SFT + GRPO** | **97/200 = 48.5%** | **[41.7, 55.4]** | **+0.2468** |

### 3.2 Paired comparisons

"Later only" / "earlier only" are the two directions of discordant pairs; McNemar tests whether they are symmetric.

| Comparison (before → after) | Later only | Earlier only | McNemar p | Mean reward Δ [95% CI] |
|---|---:|---:|---:|---:|
| 0.6B SFT → 0.6B GRPO | 18 | 8 | 0.0755 | +0.125 [+0.039, +0.213] |
| 1.7B SFT → 1.7B GRPO | 24 | 7 | **0.0033** | +0.143 [+0.057, +0.229] |
| 0.6B SFT → 1.7B SFT | 31 | 19 | 0.1189 | +0.102 [−0.006, +0.213] |
| 0.6B GRPO → 1.7B GRPO | 34 | 15 | **0.0094** | +0.120 [+0.010, +0.231] |
| 0.6B GRPO → 1.7B SFT | 24 | 22 | 0.8830 | −0.023 [−0.132, +0.089] |
| 0.6B SFT → 1.7B GRPO | 40 | 11 | **5.7e−5** | +0.245 [+0.140, +0.352] |

**How to read this table:**

- **The RL gain on 1.7B is solid**: 24 tasks solved only by GRPO vs 7 solved only by SFT, p = 0.0033; mean reward agrees.
- **The strict gain on 0.6B points the same way but misses the line**: 18 vs 8, p = 0.0755; the mean-reward CI excludes 0, so the policy is moving in the right direction.
- **"Bigger model" alone is not significant**: 1.7B SFT vs 0.6B SFT is 31 vs 19, p = 0.1189. **"Bigger + RL" is**: 1.7B GRPO vs 0.6B GRPO is 34 vs 15, p = 0.0094.
- **0.6B GRPO and 1.7B SFT are statistically indistinguishable**: 78 vs 80, 24 vs 22, p = 0.883. This is direct evidence that RL can substitute for some parameter scale.
- **The gap between best and worst is large**: 1.7B GRPO vs 0.6B SFT is 40 vs 11, p = 5.7e−5.

---

## 4. Analysis 1: does RL help 0.6B at all?

**Answer: there is a positive gain, but strict significance is capped by the power of 200 tasks; one cannot conclude "RL does not work for small models".**

Three layers must be separated:

1. **Strict count**: 68 → 78, +10 tasks (+5.0 pt), 18 GRPO-only wins vs 8 SFT-only wins, p = 0.0755. Not significant at 0.05.
2. **Mean reward**: +0.125, bootstrap 95% CI [+0.039, +0.213], **excludes 0**. Reward is a continuous signal and detects "the policy got better" earlier than strict counts.
3. **Power**: this comparison has only 26 discordant pairs. A post-hoc estimate at the observed effect size gives power ≈ **0.43**; even if the true effect is exactly what we see, this design had only about a 43% chance of reaching significance. p = 0.076 is evidence of "not enough samples", not evidence of "no effect".

The 50-task pilot is the counter-example: 1.7B SFT 19/50 and GRPO 18/50 looked like zero gain; at 200 tasks it is 80 vs 97. **Do not turn "not significant" into "no effect" on a small sample.**

To nail the 0.6B strict conclusion, the direct path is to expand evaluation from 200 to **500–700 tasks** (at the current effect size), or add training/evaluation seeds. At the observed 16–17 s/task, 600 tasks is about 3 h per configuration — acceptable.

---

## 5. Analysis 2: how does the gain change with model size?

### 5.1 Point estimates: 1.7B has the larger strict gain

| Metric | 0.6B | 1.7B | Difference (1.7B − 0.6B) |
|---|---:|---:|---:|
| Strict gain | +10 (+5.0 pt) | +17 (+8.5 pt) | +7 pt, bootstrap 95% CI [0, +10] |
| Mean-reward gain | +0.125 | +0.143 | +0.018, 95% CI [−0.119, +0.155] |
| Near-miss rescue rate | 6/55 = 10.9% | 12/54 = 22.2% | ≈ 2.0× |
| Wrong-purchase rescue rate | 11/72 = 15.3% | 11/62 = 17.7% | 1.16× |

Neither interaction term cleanly crosses 0: the mean-reward DiD CI is wide, and the strict DiD CI just touches 0. **So "bigger models benefit more from RL" is currently directional evidence, not a proven law.**

### 5.2 Mechanism: bigger models push "almost right" over the line

Split SFT failures by cause and ask how many GRPO rescues:

| SFT failure type | Rescued by GRPO on 0.6B | Rescued by GRPO on 1.7B |
|---|---:|---:|
| Wrong purchase | 11/72 = 15.3% | 11/62 = 17.7% |
| Wrong variant (near-miss) | 6/55 = 10.9% | 12/54 = **22.2%** |
| Reward unverifiable | 1/4 | 1/3 |
| Repeat loop | 0/1 | 0/1 |

**A larger model is about twice as good at converting a near-miss into gold**, while "completely wrong" tasks are hard for both (15.3% vs 17.7%). This suggests GRPO is not "teaching the model to do the task"; it is more like **pushing trajectories the model can already almost complete across the line**. The stronger the model, the more convertible near-misses exist, and the more RL's marginal benefit shows up as strict success.

This also explains why 1.7B has the smaller p-value: not only a slightly larger effect, but a more extreme 24:7 asymmetry. **Do not read p-value magnitude as effect size.**

### 5.3 Does "RL substitutes for parameters" hold?

Under this task and budget, **yes**:

- 0.6B SFT + GRPO: 78/200, mean +0.127;
- 1.7B SFT: 80/200, mean +0.104;
- Strict difference p = 0.883, statistically indistinguishable; 0.6B even has a slightly higher mean (+0.023).

That is, **instead of swapping 0.6B for 1.7B and doing SFT, give 0.6B a round of GRPO** — at least for this shopping task, this data volume and this training budget. At inference time, 0.6B has roughly 1/3 the parameters, so the engineering trade-off is better.

But this is **not** the same as "RL is cheaper than more SFT data". We are missing one key control:

> Expand 0.6B SFT data/steps to the same compute as GRPO, then compare with 0.6B SFT + GRPO.

Only that control can answer "should a small model invest in data or in RL". What we can say now is: **under this experiment's budget allocation, RL is the cheaper path than switching to a larger model.**

---

## 6. Analysis 3: behaviour and error structure

### 6.1 Outcome composition

| Metric | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|
| gold | 68 | 78 | 80 | **97** |
| wrong purchase | 72 | 56 | 62 | **52** |
| wrong variant (partial) | 55 | 60 | 54 | **47** |
| other (unverifiable / loop / limit) | 5 | 6 | 4 | 4 |
| Mean turns on success | 7.96 | 7.12 | 7.71 | **7.04** |
| Tasks finished in ≤ 6 turns | 7 | 68 | 20 | **83** |
| Hit max_turns = 36 | 0 | 0 | 0 | 0 |

Two details stand out:

- **1.7B GRPO reduces both wrong purchases (62 → 52) and wrong variants (54 → 47)**, without introducing new protocol failures (no repeat loop, no context limit, no unterminated call). That is a healthy sign: it is not trading "random buying" for success rate.
- **0.6B GRPO cuts wrong purchases from 72 to 56, but wrong variants rise from 55 to 60.** It pushes some "completely wrong" cases to "close", but cannot convert all near-misses into gold. This matches the mechanism in 5.2: on a small model, RL gains stay more at the "partially correct" level, with a lower strict conversion rate.

### 6.2 Behaviour: more decisive, but not blind buying

Successful 1.7B trajectories shrink from 7.7 turns on average to 7.0, and tasks finishing in ≤ 6 turns grow from 20 to 83. The typical path changes from

```text
search → open product → select variant → Features → Prev → Description → Prev → Buy Now
```

to

```text
search → open product → select variant → Buy Now
```

Is this "buy with eyes closed"? Check the data:

- 1.7B GRPO, ≤ 6-turn tasks: 83 tasks, 42 gold (50.6%), 21 wrong purchases, 19 near-misses;
- 8-turn tasks: 85 tasks, 36 gold (42.4%), 25 wrong purchases, 21 near-misses.

**The fast group actually has a higher success rate** (50.6% vs 42.4%), so GRPO learned that "some information-browsing steps can be skipped", not "buy on sight". But 21 fast wrong purchases are a reminder that the speed-up is not free.

### 6.3 The failure sets are asymmetric

- Of the 120 tasks 1.7B SFT failed, GRPO rescues 24; among them wrong purchases 11/62, near-misses 12/54.
- Of the 103 tasks 1.7B GRPO failed, SFT solves only 7 (wrong purchases 5/52, near-misses 2/47).

**GRPO loses "genuinely hard" tasks; SFT loses more "almost right" tasks.** This is why the net is +17 rather than "wins and losses cancelling out".

---

## 7. Analysis 4: why is the training reward curve flat?

| Training metric (250 steps) | Value |
|---|---:|
| OLS slope | +0.042 reward / 100 steps, 95% CI [−0.088, +0.084] |
| First 50 vs last 50 steps | −0.100 vs −0.043, Mann-Whitney p = 0.620 |
| Spearman(step, reward) | +0.059, p = 0.355 |
| Fraction of zero-variance groups | 8.8% |
| Per-step reward sd | ≈ 0.46 |
| Completion length (first 20 → last 20) | 177 → 169 tokens |
| Entropy (first 20 → last 20) | 0.082 → 0.099 (no collapse) |
| Per-step time median / mean | 148 s / 227 s |
| Cumulative GPU compute | 15.76 h |
| Wall clock | ≈ 21.6 h (including one 5 h hang) |

Training reward is statistically **flat throughout**, yet evaluation strict success rises from 80 to 97. There is no contradiction; four reasons:

1. **Training reward noise dwarfs the signal.** Each step samples 1 task × 8 rollouts, with per-step sd ≈ 0.46; over 250 steps that is ≈ 2000 trajectories from a 1000-task pool, about 2 epochs. A ±0.2 swing in a 10-step moving average is normal.
2. **Training samples at temperature 0.9; evaluation is greedy.** Sample means include exploration noise; greedy follows one most-likely path. What GRPO really changes is the quality of the **highest-probability trajectory** — e.g. it moves Buy Now earlier — which is invisible in the sample mean but immediately helps greedy decoding.
3. **The reward is a sparse gate.** gold = +1.0, wrong purchase = −0.85; one wrong purchase offsets several partial alternatives. The training mean is dragged down by a few wrong purchases, while strict only counts gold.
4. **8.8% of groups have no gradient at all** (all 8 rewards identical within the group). Those steps contribute nothing to the policy and only consume compute.

**Practical implication: do not use training reward for early stopping or checkpoint selection.** Use a held-out greedy evaluation; training reward is only useful to detect collapse or all-zero-variance groups, not policy quality.

---

## 8. Analysis 5: 117 tasks are solvable, 83 are not solved by anyone

Of the 200 tasks, **83 (41.5%) are failed by all four configurations**; only **117** are solved by at least one. Using those 117 as the denominator:

| Configuration | Solved | Share of solvable set | Solved exclusively (other three fail) |
|---|---:|---:|---:|
| 0.6B SFT | 68 | 58.1% | 1 |
| 0.6B GRPO | 78 | 66.7% | 4 |
| 1.7B SFT | 80 | 68.4% | 4 |
| **1.7B GRPO** | **97** | **82.9%** | **9** |

This says more than "48.5% success": **among tasks that are actually doable, 1.7B GRPO already gets 83%**. The remaining headroom is mostly not "do the same tasks better", but those 83 tasks nobody can solve.

### 8.1 Difficulty is not a simple function of explicit constraints

| Group | n | 1.7B GRPO strict |
|---|---:|---:|
| 1 option key | 156 | 48.7% |
| 2 option keys | 41 | 46.3% |
| 3+ option keys | 3 | 66.7% |
| Short instruction (< 45 chars) | 19 | 52.6% |
| Medium instruction (45–75 chars) | 107 | 56.1% |
| Long instruction (≥ 75 chars) | 74 | 36.5% |
| Has price cap | 187 | 47.6% |
| No price cap | 13 | 61.5% |

- **The number of option keys has no monotonic effect**: 1 and 2 are similar; 3+ has only 3 tasks, so no conclusion.
- **Long instructions are clearly harder**: 36.5% vs 56.1%. More information does not mean easier; long instructions may introduce more constraints or longer search queries.
- The price-cap difference is 13 vs 187 tasks, so do not over-read it.

Profile of "all four fail" vs "all four succeed":

| | All fail (n=83) | All succeed (n=45) |
|---|---:|---:|
| Mean option keys | 1.22 | 1.20 |
| Has price cap | 95.2% | 86.7% |
| Has brand requirement | 3.6% | 8.9% |
| Mean instruction length | 73.3 chars | 61.0 chars |

All-fail tasks have longer instructions and almost always a price cap, but almost the same number of option keys as all-succeed tasks. **Difficulty is not linearly determined by these explicit fields**; it more likely comes from search retrieval hits, missing/malformed product-page options, or reward decision boundaries.

### 8.2 There is no single "bad category"

Top-level categories with n ≥ 6:

| Category | n | 0.6B SFT | 0.6B GRPO | 1.7B SFT | 1.7B GRPO |
|---|---:|---:|---:|---:|---:|
| Makeup / fragrance / beauty tools | 9 | 44.4% | 33.3% | 33.3% | 33.3% |
| Coffee / cereal / drinks | 8 | 50.0% | 50.0% | 37.5% | 62.5% |
| Instruments / guitar / piano | 6 | 16.7% | 16.7% | 33.3% | 33.3% |
| Home furniture | 6 | 16.7% | 33.3% | 50.0% | 50.0% |
| Women's shoes | 6 | 100% | 100% | 83.3% | 100% |
| Pet / pet food / supplies | 6 | 33.3% | 50.0% | 50.0% | 50.0% |

- Makeup has 9 tasks; on 0.6B, GRPO actually drops from 44.4% to 33.3%, while 1.7B is flat. Whether this is noise or real regression needs more samples.
- Coffee, instruments and home furniture improve on 1.7B; women's shoes is near-perfect across all four.
- Each group has only 6–9 tasks, **so these are clues, not conclusions.**

The category distribution of all-fail tasks is also spread out: makeup 5, baby 3, skincare 3, home furniture 3, bedding 3, accessories 3, home appliances 3, instruments 3, coffee 3... **no single category contributes most of the failures.** It looks more like a long tail of data/retrieval/reward issues than one impossible product category.

### 8.3 Four reward_unverifiable tasks

The four `reward_unverifiable` tasks under 1.7B GRPO are **13679, 12128, 10467, 9819**; they score 0 in every configuration. They permanently lower the ceiling by about 2%. Check first whether the gold product is reachable, whether the option exists on the product page, and whether the reward can be valid.

---

## 9. One full trajectory: base → SFT → GRPO

![The same shopping task at three checkpoints](docs/images/trajectory-2449.png)

This is task #2449 (small-pack condensed milk) from Final-200, same environment and greedy decoding, only the checkpoint changes:

- **Base Qwen3-1.7B**: the model already "knows" what to search for and emits semantically correct JSON, but without the `<tool_call>` wrapper the protocol parser fails → `invalid_tool_call`, episode ends in 1 turn. **It lacks format, not knowledge.**
- **+ LoRA SFT**: the format is learned and it runs a full 8 turns; but it opens a 350 g jar when the user asked for 10–15 g × 15 packs → `wrong_purchase`. **It learned how to call tools, not which product to buy.**
- **+ GRPO**: the search query includes "small pack 10–15 g, 15 packs", it opens a 13 g × 15 pack (¥8), selects the right variant, checks the description, and calls `buy_now` in 6 turns → `gold_purchase`, reward +1.00. **It learned which product to buy.**

This is a single illustrative episode, not a 200-task average; it illustrates the mechanism: **SFT mainly teaches protocol, GRPO mainly teaches decisions.** It also matches the near-miss analysis in 5.2: GRPO pushes "almost right" trajectories across the line rather than teaching shopping from scratch.

---

## 10. Training configuration and cost

### 10.1 Hyperparameters

| Parameter | SFT | GRPO | Evaluation |
|---|---:|---:|---:|
| Total context (incl. tool observations) | 8192 | 8192 | 8192 |
| Max tokens per tool call | 128 | 128 | 128 |
| Max tool turns | Teacher full trajectory, chunked | 36 | 36 |
| Search observation budget | 1024 | 1024 | 1024 |
| Gradient micro-batch | 1 | 1 | Single inference |
| Gradient accumulation | 8 | 8 | — |
| Tasks per optimizer step | 8 windows | 1 task × 8 rollouts | — |
| Learning rate | 1e-4 | 1e-5 | — |
| Epochs / steps | 2 epochs, 204 steps | 250 steps | — |
| LoRA rank / alpha | 8 / 16 | Inherits SFT adapter | Loads the adapter |
| Sampling temperature | — | 0.9 | greedy |
| KL beta / clip epsilon | — | 0 / 0.2 | — |

### 10.2 Cost

| Stage | Scale | Record |
|---|---|---|
| SFT 1.7B | 204 updates (2 epochs, 814 windows/epoch) | loss 0.1543, token acc 0.9702 |
| GRPO 1.7B | 250 updates, 250 × 8 = 2000 trajectories | 15.76 h GPU compute; 21.6 h wall clock (incl. one 5 h hang) |
| 200-task evaluation | 4 configs × 200 tasks | ≈ 16–17 s/task, ≈ 1 h per config |

Per-step GRPO time has a median of 148 s and a mean of 227 s; 34 steps exceed 400 s. The long tail is mainly long trajectories and occasional environment page rendering.

### 10.3 Software stack

- **Actually used for these results**: Windows 11, Python 3.13.5, torch 2.7.1+cu128, Transformers 4.57.3, TRL 1.14.1, PEFT 0.16.0, datasets 4.8.4.
- `requirements-training.txt` pins the interface-verified versions (TRL 1.14.0, Transformers 5.17.0, PEFT 0.21.0, datasets 5.0.1). After installing, run `check` and confirm `rollout_func`, `env_mask` and the chunked SFT interface exist.
- Python **3.11** is recommended; 3.13.5 produced one interpreter-level crash during long evaluation (see 12.2).
- RTX 5090 is Blackwell and needs a CUDA 12.8+ PyTorch build; `torch.cuda.is_available()` being true is not enough, `check --cuda-generate` performs a real generation.

---

## 11. Quick start

### 11.1 Setup

```powershell
git clone https://github.com/kustcl/shopping-grpo-win5090.git
Set-Location .\shopping-grpo-win5090

# Python 3.11 recommended
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install the CUDA 12.8 PyTorch build first (match your driver)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
python -m pip install -r requirements-simulator.txt

# Models are not shipped with the repository; download Qwen3-0.6B / 1.7B locally
$ModelPath06 = 'D:\models\Qwen3-0.6B'
$ModelPath17 = 'D:\models\Qwen3-1.7B'

# Verify the catalog SHA-256, unpack it and build the SQLite index
python -X utf8 run.py prepare-env

# Environment / interface / VRAM quick checks
python -X utf8 run.py --model "$ModelPath17" check --audit-sft --cuda-generate --simulator
```

Model downloads: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B); in mainland China, the [ModelScope](https://modelscope.cn/models/Qwen/Qwen3-0.6B) mirror works. The repository contains neither weights nor tokenizers.

### 11.2 0.6B: SFT → GRPO → evaluation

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

### 11.3 1.7B: exactly the same recipe, only the model and output directory change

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

To skip SwanLab cloud, add `--swanlab-mode disabled` to the SFT/GRPO commands. By default checkpoints are saved every 50 steps and only the last 2 are kept; for a real run use `--save-steps 10` and raise `save_total_limit` to 6 (see 12.3).

### 11.4 Smoke test

```powershell
python -X utf8 run.py --model "$ModelPath17" sft `
  --max-steps 1 --output outputs/sft-smoke --run-name sft-win5090-smoke
python -X utf8 run.py --model "$ModelPath17" grpo `
  --max-steps 1 --sft-adapter outputs/sft-smoke/final `
  --output outputs/grpo-smoke --run-name grpo-win5090-smoke `
  --swanlab-mode disabled
```

A smoke run does not prove the longest sequence is safe; watch peak VRAM during the real run. If VRAM is tight, set `--context-tokens 6144` consistently for SFT/GRPO/evaluation and keep the micro-batch at 1.

### 11.5 Resume

```powershell
python -X utf8 run.py --model "$ModelPath17" grpo `
  --sft-adapter outputs/sft-17b/final `
  --output outputs/grpo-17b `
  --resume-from-checkpoint outputs/grpo-17b/checkpoint-180 `
  --run-name grpo-qwen3-17b-win5090-resume
```

Resume keeps the original parameters and output directory; a non-empty output directory without resume is rejected. Resuming starts a new SwanLab experiment.

---

## 12. Reproducibility and known issues

### 12.1 Verified reproduction path

- Catalog: `environments/.../data/fine_items_eval_train_all.json.gz` (19 MB compressed, 134 MB unpacked); `prepare-env` verifies SHA-256 and builds the index.
- Environment: ShopSimulator v2.1, Reward v3, Observation v2, Tool schema v2; `embedded_factory()` runs a Flask test client inside the training process, with no listening port.
- Data: `data/sft/{train,validation}.jsonl`, `data/grpo/{train,validation}.jsonl`, `data/evaluation/tasks.jsonl`; `audit_splits()` checks that task IDs do not overlap.
- Evaluation: `evaluate --split final` maps to `evaluation/tasks`; the strict definition and result fields are in `docs/results/final200-summary.json`.
- Figures: `python docs/make_figures.py` regenerates both figures from `docs/results/final200-summary.json` and `docs/trajectories/task-2449-*.json` (requires matplotlib).

### 12.2 Two environment-level issues (not model issues)

1. **Jinja template hang**: one 5-hour no-progress stall; the py-spy stack was `Lexer.tokeniter (jinja2)` ← `render_template_string` ← `map_action_to_html (engine.py:91)`, occasionally triggered by malformed product-page data (the `options` field of ASIN `919989593603`). We resumed from `checkpoint-180` and lost 7 steps. **This is not a training-logic deadlock; a rerun/checkpoint resume recovers it.**
2. **CPython 3.13.5 interpreter crash**: during the 50-task SFT evaluation we saw `Fatal Python error: _PyEval_EvalFrameDefault: Executing a cache.`, which cannot be caught by `try/except`; a rerun passed. The 200-task evaluation did not hit it again. Use Python 3.11, or persist each task and auto-restart for long evaluations.

### 12.3 Checkpoint rotation

`save_total_limit=2` means both 0.6B and 1.7B kept only `checkpoint-240`, `checkpoint-250` and `final`; parameters from the 171–180 peak region are no longer recoverable. To analyse the middle of training, raise `save_total_limit` to about 6 (each extra checkpoint costs only ~12–25 MB), or retrain 180 steps (about 10–12 h).

### 12.4 Evaluation VRAM

During continuous 200-task evaluation, VRAM climbed from about 12 GB to 31.6 GB as the KV cache grew, while per-task time stayed stable (about 16–17 s); this is not a leak. Restart the evaluation process every 50 tasks to avoid running at the 32 GB edge.

### 12.5 Known noise

`swanlab ... Upload failed` and the startup `UnicodeDecodeError` do not affect local results; the former is cloud upload, the latter is console encoding. Use `-X utf8` for real runs.

---

## 13. Limitations and next steps

### Limitations

- **Single greedy evaluation**: one deterministic trajectory per task, no seed variance; absolute scores depend on decoding settings, while paired conclusions are usually more robust.
- **n = 200 is not enough for interaction effects**: the 0.6B strict result and the size × RL interaction are both at the power boundary; CIs are reported so "not significant" is not read as "no effect".
- **No full 200-task base baseline**: the base model does not follow the tool protocol, and near-zero strict is a structural result; Figure 2 is qualitative, single-task evidence only.
- **The 0.6B baseline is an earlier run**: same tasks, same code, same protocol, so pairing is valid; if environment code changes later, re-check it.
- **Intermediate checkpoints were lost**: see 12.3; the 171–180 peak cannot be analysed.
- **No same-compute SFT data-scaling control**: so we cannot answer "should a small model invest in data or in RL".

### Next steps (ordered by cost-effectiveness)

1. **Audit the 83 all-fail tasks**: check whether the gold product is reachable, whether the option exists on the product page, and whether the reward can be valid; start with the four `reward_unverifiable` tasks. Fixing data issues has a higher ceiling than any hyperparameter.
2. **Expand 0.6B evaluation to 600 tasks**: about 3 h per config; turn p = 0.076 into a definite conclusion and estimate the true size of the interaction.
3. **Add the same-compute control**: 0.6B SFT with 3× data/steps vs 0.6B SFT + GRPO. This directly answers "data or RL".
4. **Reduce GRPO variance**: keep the total rollout count, raise `batch_size` from 1 to 4 (4 tasks × 8 samples per step, grad accum 2) to cut zero-variance optimization steps. Pure configuration change, no reward/environment change.
5. **Leave checkpoint headroom**: raise `save_total_limit` to 6; the cost is negligible.
6. **Try one size up (4B)**: 1.7B already solves 83% of the 117 solvable tasks; if 4B reaches 90%, that is about +7 tasks, at roughly 2–2.5× cost. Do this after fixing the data issues.

---

## 14. Attribution, licence and citation

### 14.1 Attribution

- Upstream project: [`YYHDBL/shopping-grpo-longhorizon`](https://github.com/YYHDBL/shopping-grpo-longhorizon) (task definitions, SFT/GRPO data, Final-200 protocol).
- Environment: [`ShopAgent-Team/ShopSimulator`](https://github.com/ShopAgent-Team/ShopSimulator) (ShopSimulator v2.1, Reward v3, Observation v2, Tool v2).
- Models: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) / [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
- The Windows single-GPU training stack, TRL adaptation, in-process simulator, evaluation/analysis scripts and figures in this repository are original glue code.

### 14.2 Licence

As of 2026-12, neither upstream `shopping-grpo-longhorizon` nor `ShopSimulator` declares a licence. The original glue code in this repository is released under MIT; rights to upstream code, data, environment and catalog remain with their respective authors. Contact upstream before redistribution or commercial use. See [`NOTICE.md`](NOTICE.md).

### 14.3 Citation

If this project helps you, you can cite:

```bibtex
@misc{shopping-grpo-win5090,
  title  = {Shopping GRPO: Small-Model Agentic RL on a Single RTX 5090},
  author = {kustcl},
  year   = {2026},
  url    = {https://github.com/kustcl/shopping-grpo-win5090}
}
```

Please also cite upstream:

```bibtex
@misc{shopping-grpo-longhorizon,
  title  = {Shopping GRPO: Reproducible Long-Horizon Shopping Agent RL},
  author = {YYHDBL},
  year   = {2026},
  url    = {https://github.com/YYHDBL/shopping-grpo-longhorizon}
}
```

---

## 15. One-paragraph summary

**On this shopping task, GRPO delivers a real but capacity-dependent gain: significant on 1.7B (97 vs 80, p = 0.0033), same direction on 0.6B but limited by the power of 200 tasks (78 vs 68, p = 0.076, with a comparable effect size). From an engineering trade-off perspective, 0.6B SFT + GRPO already matches 1.7B SFT and is the most cost-effective configuration; 1.7B SFT + GRPO is the strongest (48.5%, 83% of the solvable set), and its extra gain comes mainly from turning near-miss trajectories into correct purchases — a capability that does require the model to be smart enough first. The most valuable next step is to investigate the 83 tasks nobody can solve, not to keep stacking model size.**
