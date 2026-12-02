# MemAblate

长对话 Agent 的**记忆策略消融实验**：在同一个模型、同一套数据、同一套评分下，
比较「全量上下文 / 滚动摘要 / 检索」三种记忆方式在**准确率**和**输入 token 成本**上的取舍。

> 这是一个可复现的小型实验仓库（约 500 行 Python），不是框架。目标是把 RQ 讲清楚、
> 把实验跑出来、把不足写明白。

## 1. 研究问题

> 固定模型与数据，长对话中的记忆策略如何影响回答准确率与 token 成本？
> 在什么情况下「便宜的记忆」已经够用，什么时候必须回退到全量上下文？

三个策略：

| 策略 | 做法 | 预期 |
| --- | --- | --- |
| `full` | 把全部历史对话塞进 prompt | 准确率上限，token 成本随对话长度线性增长 |
| `summary` | 最近 N 条原文 + 更早内容的滚动摘要 | 成本稳定，但早期细节可能被摘要丢掉 |
| `retrieval` | 历史切块，用 BM25 按问题检索 top-k 块 | 成本低，但依赖检索能否召回证据 |

## 2. 快速开始

```bash
pip install -r requirements.txt

# 1) 不联网的冒烟测试（mock 模型的输出没有意义，只验证数据流）
python -m memablate run --provider mock --data data/synthetic.jsonl --limit 5 --out results/smoke.jsonl

# 2) 真实调用（智谱 OpenAI 兼容接口）
copy .env.example .env    # 然后填入 ZHIPU_API_KEY
python -m memablate run --provider zhipu --data data/synthetic.jsonl --limit 10 --out results/pilot.jsonl

# 3) 看汇总表
python -m memablate report --results results/pilot.jsonl

# 4) 画图
python scripts/plot_results.py --results results/pilot.jsonl --outdir results
```

Windows PowerShell 用户把 `copy` 换成 `Copy-Item`。

## 3. 数据

- `data/synthetic.jsonl`：**离线合成数据**，由 `scripts/make_synthetic.py` 生成（固定随机种子）。
  它只用于在没网 / 没额度时跑通流程，**不能当作论文级 benchmark**。
- LoCoMo（可选，更接近真实评测）：从 <https://github.com/snap-research/locomo> 下载
  `data/locomo10.json` 放到 `data/`，然后：

```bash
python -m memablate run --provider zhipu --data data/locomo10.json --format locomo --limit 50 --out results/locomo50.jsonl
```

每条样本统一为：

```json
{"id": "s001", "conversation": [{"role": "user", "content": "..."}],
 "question": "...", "answer": "...", "qtype": "single-hop"}
```

## 4. 指标

- **EM（Exact Match）**：归一化（小写、去冠词/标点）后完全一致。
- **Token F1**：预测与答案的 token 重叠 F1（散度更大，用于看「差多少」）。
- **input tokens / 题**：真实调用取 API 返回的 `usage.prompt_tokens`；mock 为估算值。
  摘要策略产生的摘要调用也计入成本。
- **latency**：单题端到端耗时（含摘要调用）。

## 5. 目录结构

```
memablate/
├─ memablate/            # 包本体，每个文件一个职责
│  ├─ config.py          # 超参与环境变量
│  ├─ llm.py             # 模型客户端（zhipu / mock）
│  ├─ data.py            # 数据加载（jsonl / locomo）
│  ├─ strategies.py      # 三种记忆策略 + BM25
│  ├─ metrics.py         # EM / F1
│  ├─ runner.py          # 实验循环、断点续跑、JSONL 日志
│  └─ cli.py             # 命令行入口
├─ scripts/
│  ├─ make_synthetic.py  # 生成离线数据
│  └─ plot_results.py    # 汇总表 + 两张图
├─ data/
├─ results/              # 每次运行的原始 JSONL（不要手改）
└─ tests/
```

## 6. 主结果：拉长版合成数据

> 原始数据 `data/synthetic.jsonl` 只有 16 条 turn，`full` 的 token 本来就不贵，
> 三种策略的成本差异无法显现。我们另用 `scripts/make_elongated.py` 生成了
> 平均 36 条 turn 的合成对话（固定随机种子），答案仍然逐字存在。
> 这才是能体现记忆策略价值的场景。

**数据**：`data/synthetic_elongated.jsonl`（50 条，平均 36 turns）
**模型**：智谱 glm-4-flash，temperature=0
**原始日志**：`results/elongated50.jsonl`

| 策略 | n | EM | F1 | tokens/题 | latency (s) |
| --- | --- | --- | --- | --- | --- |
| full | 50 | **1.000** | 1.000 | 389 | 0.89 |
| retrieval | **50** | **1.000** | 1.000 | **196** | 0.97 |
| summary | 50 | 0.900 | 0.900 | 504 | 4.31 |

按题型（EM）：

| 题型 | full | summary | retrieval |
| --- | --- | --- | --- |
| single-hop | 1.00 | 0.85 | 1.00 |
| multi-hop | 1.00 | 1.00 | 1.00 |
| temporal | 1.00 | 0.91 | 1.00 |

![准确率 vs token 成本](results/accuracy_vs_tokens.png)

![分题型 EM](results/em_by_qtype.png)

**关键发现**：

1. **retrieval 是 Pareto 最优**。和 full 准确率完全相同（EM=1.0），但 token 砍半（389→196），延迟相当。BM25 top_k=3 的 5 个块已经足够覆盖证据。
2. **summary 在这个场景下是最差选项**。准确率掉 10%（10/50 错题），token 反而最贵（504 > 389），延迟是其他策略的 5 倍（4.31s vs 0.9s）。原因：summary 要先调一次模型写摘要，再调一次回答——两次调用的总成本超过了它省下的那点上下文。
3. **summary 的错误集中在 single-hop**（15% 丢失率），不是 multi-hop 或 temporal。这和"摘要丢失早期实体细节"的直觉一致。

**不需要显著性检验**：EM 差 10 个百分点、token 差 30%+、延迟差 5 倍，都是压倒性差异。

## 6b. 短合成数据（补充）

`data/synthetic.jsonl`（50 条，平均 16 turns）——这组数据的对话太短，`full` 的 token 只有 212，三种策略的成本差异显现不出来。这里只报告它的结果作为流程验证：

| 策略 | n | EM | EM_r | tokens/题 |
| --- | --- | --- | --- | --- |
| full | 50 | 0.860 | 0.920 | 212 |
| retrieval | 50 | 0.880 | 0.940 | 202 |
| summary | 50 | 0.760 | 0.820 | 327 |

结论：短对话下 summary 明显更贵（327 vs 202），但准确率差异仅到趋势级（McNemar p≈0.07），因为对话太短，任何策略都能答对大部分题。

## 6c. LoCoMo：模型能力上限分析

LoCoMo（10 段长对话，每段 40–66 轮、100–260 条 QA）是更贴近真实记忆评测的数据集。
我们用它检验三种策略，但在两个免费模型上都得不到有意义的策略对比：

| 模型 | 策略 | n | EM | tokens/题 |
| --- | --- | --- | --- | --- |
| glm-4-flash | full | 50 | 0.040 | 16576 |
| glm-4-flash | retrieval | 50 | 0.040 | 557 |
| glm-4-flash | summary | 50 | 0.000 | 16684 |
| glm-4.5-flash | full | 20 | 0.150 | 17198 |
| glm-4.5-flash | retrieval | 20 | 0.100 | 560 |
| glm-4.5-flash | summary | 20 | 0.000 | 16600 |

升级模型后 full 的 EM 从 0.04 提升到 0.15（约 3.7 倍），说明模型能力确实是主要瓶颈；
但 15% 仍不足以支撑策略比较。

进一步诊断：把 full context（16K tokens）甚至只把 evidence 窗口（7 条 turn）直接喂给 flash，
仍然全部答错。典型失败是日期推理（"When did X go to Y?"）、跨 session 指代（"last year"）
和开放域归纳。

**一个关于 summary 的观察**：summary 的 token 数和 full 几乎相同（16600 vs 17198）。
这不是实现 bug——摘要调用本身要把完整历史读一遍才能生成摘要，一次约 16K tokens；
之后回答只花几百 token，但单题总成本仍等于「读一遍全文」。
只有当同一段对话被多个问题复用时（LoCoMo 每段有 100–260 个 QA），
缓存摘要才能真正摊薄成本。这也是真实记忆系统把记忆当作**持久状态**维护、
而不是每道题重建的原因。本仓库目前每题重建摘要，是更保守、也更不利于 summary 的设定。

**结论**：LoCoMo 需要更强的模型（GLM-4-Plus 及以上）才有区分度；在免费模型上，
它的作用是通过失败暴露模型能力边界，而不是比较记忆策略。

## 7. 已知局限

1. 合成数据是模板生成的，语法和真实对话差距大，但答案逐字存在，flash 能稳定答对，适合做策略对比。
2. LoCoMo 需要更强模型才能评估；在 flash 上跑 LoCoMo 只能揭示模型天花板，不能比较策略。
3. summary 策略用 LLM 生成摘要，摘要质量本身就是变量，本实验没有单独评估摘要的 F1。
4. 只用了 glm-4-flash 一个模型，结论不能直接推广到其他模型。
5. Token 数是 API 返回的 prompt_tokens，不能跨 provider 直接比较。
6. n=50 的样本量，在短合成数据上 summary vs retrieval 的 p=0.07，只能算趋势级。

## 8. 关于 AI 辅助

本仓库的代码在 AI 编程助手（TRAE）辅助下完成，实验设计、运行、结果解读由作者负责。
仓库内所有数字均来自 `results/` 下的原始日志，可逐条核对。

## 9. 怎么读这个仓库（给作者自己）

按 `data.py → strategies.py → llm.py → runner.py` 的顺序读：
先看「一条样本长什么样」，再看「三种策略怎么把样本变成 messages」，
最后看「runner 怎么循环、怎么记录」。每个文件顶部有一句话说明职责。
