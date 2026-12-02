# Paper Presentation- You Don't Need Long Context

# You Don't Need Long Context: A Learning Guide

A paper-based introduction to efficient context management in large language model (LLM) agents. No API key, GPU, or prior reading of the paper is required. Basic familiarity with LLMs is helpful.

**Central takeaway:** A task may require access to a large amount of information without requiring all that information to remain in the model's active context simultaneously.

## 1. The problem: why long context matters

An LLM's context is the information available during an inference step, including instructions, task input, previous outputs and tool results. Its context window is the maximum token capacity of an invocation. A large window is a capacity, not necessarily a requirement for every task.

During autoregressive decoding, conventional full attention compares a new query with previously cached keys and values. For a fixed model, the attention work per generated token grows approximately linearly with context length. The key-value (KV) cache avoids recomputing earlier keys and values, but storing and accessing them still consumes memory and bandwidth. This is not a claim that every component of inference scales linearly.

The paper's H100 serving experiments report that generating output at a 256K rather than 16K configured window costs 3.6 times as much for GLM 5.2, 5.6 times for Kimi K2.6 and 7 times for Qwen 3 Coder Next. These are deployment-specific estimates derived from measured decode throughput, not universal API prices (Figures 1 and 4).

The authors distinguish two sources of long context:

- **Long-horizon tasks:** many dependent actions, such as debugging a repository, cause interaction history to accumulate.
- **Long-input tasks:** large source materials, such as collections of reports, could fill a context window if loaded in full.

The paper generally treats 16K–50K tokens as short relative to contemporary frontier windows of roughly 256K or more. Short does not mean a few sentences.

### Research questions

- RQ0: Are long contexts necessary?
- RQ1: Can long-horizon tasks be completed without long contexts?
- RQ2: Can long-input tasks be completed without long contexts?
- RQ3: Can long-horizon tasks be completed taking no more than a single action per context?

## 2. Approach: manage context rather than accumulate it

The authors use a minimal ReAct-style agent loop: the model selects an action, executes it through a Bash environment, observes the result and continues. They modify the harness (the software coordinating model calls and tools), rather than retraining the evaluated models.

| Regime | How it works | Main trade-off |
| --- | --- | --- |
| Full-History Accumulation (FHA) | Append every action and observation to one conversation. | Retains history but context grows. |
| End-of-Conversation Compaction (EoCC) | At a threshold, generate a task-relevant brief and restart with the original task and compacted state. | Smaller live context, but summaries can lose information. |
| Single-Action Compaction (SAC) | Execute one environment action, observe its result, update semantic state and restart. | Very short live context, but frequent state updates add overhead. |

Conceptual illustration of Figure 3:

```text
FHA:  Task -> Action 1 -> Result 1 -> Action 2 -> Result 2 -> ...
EoCC: Task -> Actions/results -> Compact -> Restart(task, state) -> ...
SAC:  Task + State -> One action -> Result -> Updated state -> Restart
```

### 2.1 EoCC and the token budget

A configuration of 16K/12K means a 16,000-token total context limit and a 12,000-token compaction threshold. The difference reserves space for compaction. After the threshold is crossed, the model produces a bounded brief and the harness starts a new conversation under the same system instructions. A run can use many such conversations.

Compaction is not ordinary summarization. Appendix A emphasizes preserving information useful for future execution: the original task, current work, intentions, next steps, decomposed plan, completion requirements, relevant evidence and pointers to artifacts. Repeated but irrelevant history can be discarded.

### 2.2 Selective input reading

Instead of placing an entire document into the initial prompt, the harness exposes files in an external environment. The model uses tools such as `grep`, `sed`, `head` and bounded `doc-read` to locate and inspect relevant passages. Only returned excerpts enter the active context. EoCC is available if the resulting interaction grows too long.

Example (illustrative, not a paper experiment): to compare two reports' revenue figures, search both files for revenue, inspect nearby passages for units and reporting periods, retain the verified figures and calculate the difference. The full reports remain available for further checks.

This converts a long-input task into a long-horizon task involving sequential reading actions. It differs from a fixed retrieval pipeline because the agent can decide what to search for next based on earlier observations.

### 2.3 Measuring efficiency correctly

- Peak context length: the largest conversation during a task.
- Total context length: the sum of final lengths of all conversations during a task.
- Token spend: aggregate uncached input, cached input and generated output tokens across model calls.

These are different measures. A low peak does not imply low total token spend. Restarting may increase uncached inputs and state-generation outputs while reducing cached history.

Appendix B estimates optimized retail cost by multiplying the standard output price by a context-dependent factor. For window W between 16K and the reference maximum Wmax, the factor is `0.20 + 0.80 * (W - 16K)/(Wmax - 16K)`; below 16K it is clamped to 0.20. The reference maximum is 200K for Opus and 272K for GPT. The factor is based on the rounded average of measured open-weight model cost ratios. Input and cached-input prices preserve the paper's assumed pricing ratios. Total estimated cost sums each token category times its adjusted price. This is a hypothetical pricing model, not a measured discount on closed-model API bills.

## 3. Experimental design

The principal accuracy experiments use Claude Opus 4.5 and GPT 5.6 Sol. Software engineering and terminal tasks use mini-swe-agent; other tasks use the generalized mini-agent. The cloud throughput experiments use three open-weight models on H100 GPUs with cached prefixes and 1,024 generated tokens per request. Local measurements use a DGX Spark, batch size one, and five quantized open-weight models.

| Workload | Benchmarks | What they test |
| --- | --- | --- |
| Long-horizon | SWE-bench Verified, SWE-bench Multilingual, Terminal-Bench 2.1 | Issue resolution and terminal workflows |
| Long-horizon | FRAMES, tau²-bench, BFCLv3 | Multi-hop evidence retrieval, dialogue and tool use |
| Long-input | LongBench v2, LOONG, AA-LCR | Realistic long-document understanding and reasoning |
| Long-input | NIAH, RULER, Counting-Stars, BABILong | Retrieval, tracking, aggregation and reasoning amid distractors |

RQ1 compares EoCC with FHA across six benchmarks; RQ2 compares selective reading plus EoCC with full-input baselines across seven benchmarks; RQ3 compares SAC with FHA and EoCC on SWE-bench Verified and Terminal-Bench. The study reports benchmark-specific scores, context lengths and cost measures; not all scores are ordinary accuracy (e.g., RULER uses recall).

## 4. Results: what the evidence shows

### RQ1 — Long-horizon tasks (Section 3, Figure 5)

Across tested configurations, accuracy changes relative to FHA range from −3.7 to +5.6 percentage points for Opus and −3.3 to +4.4 for GPT. Estimated optimized cost savings range from 2.2–8.8× and 2.4–5.0× respectively.

Selected SWE-bench Verified results (Appendix C, Table 3):

| Configuration | Opus accuracy | GPT accuracy | Opus estimated cost | GPT estimated cost |
| --- | ---: | ---: | ---: | ---: |
| FHA | 70.0% | 84.4% | $420.00 | $167.68 |
| 48K/36K | 73.6% | 88.8% | $130.20 | $55.82 |
| 24K/18K | 74.8% | 85.0% | $69.71 | $42.52 |
| 16K/12K | 68.8% | 84.6% | $62.53 | $40.62 |

Costs are aggregate estimates for the benchmark, not per task. FRAMES is a counterexample to uniformly improved accuracy: both models lose accuracy at every tested compaction setting.

### RQ2 — Long-input tasks (Section 4, Figure 6)

Selected changes relative to full-input baselines, in percentage points:

| Benchmark | Context limit | Opus | GPT |
| --- | ---: | ---: | ---: |
| LongBench v2 | 16K | −0.4 | +1.8 |
| AA-LCR | 16K | +19.0 | +1.0 |
| NIAH | 48K | +40.0 | +20.0 |
| RULER (recall) | 16K | +33.2 | +30.9 |
| BABILong | 16K | +24.9 | +23.3 |

Estimated savings range from 6.5–54.6× for Opus and 4.4–233.3× for GPT. Figures 7–8 show that conversation length generally does not increase proportionally with document length, though outliers exist. The authors report near-zero median compactions, suggesting selective reading itself often keeps context small.

### RQ3 — Single-action compaction (Section 5, Table 2)

| Model / benchmark | FHA accuracy | SAC accuracy | FHA median peak | SAC median peak |
| --- | ---: | ---: | ---: | ---: |
| Opus / SWE-bench Verified | 70.0% | 70.2% | 32K | 8K |
| Opus / Terminal-Bench | 47.2% | 51.8% | 27K | 9K |
| GPT / SWE-bench Verified | 84.4% | 82.4% | 18K | 7K |
| GPT / Terminal-Bench | 87.6% | 84.3% | 17K | 8K |

SAC substantially reduces median peak context without catastrophic accuracy loss in these four comparisons. This does not establish that SAC minimizes total latency or cost.

### 4.4 An important exception: open-weight models

Appendix D reports that Qwen 3 Coder Next drops from 53.0% to 3.6% on SWE-bench Verified at 16K/12K. The authors attribute this largely to verbose trajectories leaving insufficient room for useful progress. All five local models lose SWE-bench accuracy at this tightest setting. Thus robustness depends on the model and task.

## 5. Semantic State Space Models (SSSMs)

The authors propose post-training models to read a natural-language semantic state, reason about the next action, act, register the outcome and update the state so a separate inference instance can continue.

A conceptual abstraction (not an equation reported by the authors):

```text
Action_t = policy(Task, State_t)
Observation_t = environment(Action_t)
State_(t+1) = update(Task, State_t, Action_t, Observation_t)
```

Unlike conventional neural state-space models, which carry a latent neural state across token generations, the proposed SSSM carries a human-readable language state across conversational turns. The SAC experiment motivates this proposal but does not evaluate a newly post-trained SSSM. Claims about training-data efficiency remain hypotheses.

## 6. Critical analysis

The following is an independent critique, rather than a report of additional experiments.

**Strengths.** The study separates task length from active context length, tests two independently developed frontier model families, uses diverse benchmarks, and distinguishes systems measurements from task accuracy. The SAC intervention is particularly informative because it tests whether a compact state can replace almost all conversational history without changing the underlying model.

**Limitations and implications:**

1. **Generalization:** The title is stronger than the evidence. The open-weight collapse and FRAMES losses demonstrate that short-context performance is not universal. The conclusion itself acknowledges that some tasks may benefit from long context.
2. **Lossy memory:** Repeated compaction can omit exact facts, constraints or user preferences. The authors' coin-toss example illustrates why a fixed-size summary cannot preserve arbitrary histories. An external transcript can help, but retrieval must be reliable and available.
3. **Confounded long-input comparison:** RQ2 changes both input access and context management. A selective-reading FHA condition and a full-input compression condition would help isolate the effects of retrieval and compaction.
4. **Cost assumptions:** Optimized retail savings extrapolate open-weight throughput measurements to closed-weight model pricing. In Table 3, GPT's nominal cost rises from $167.68 to $203.12 at 16K/12K even though optimized cost falls to $40.62. Actual savings depend on serving and pricing policies, cache reuse, tool overhead and additional model calls.
5. **Evaluation uncertainty:** Small percentage-point differences should not automatically be treated as reliable improvements or statistical equivalence. Paired task-level comparisons, repeated runs and uncertainty intervals would strengthen the interpretation.
6. **Interactive use:** Autonomous benchmark completion is not the same as maintaining continuity with a human over an evolving task. A summary optimized for the current goal may omit details relevant to future user requests.

**Overall assessment:** The evidence supports short active contexts as a promising design choice for many tool-enabled tasks, not the elimination of long-context capacity in every setting. An adaptive strategy that combines compaction, external memory and occasional longer contexts is a plausible extension worth testing.

## 7. Check your understanding

1. Why can a long-input task be treated as a long-horizon task? Because selective reading turns document access into sequential environment actions.
2. What distinguishes EoCC from SAC? EoCC compacts at a token threshold; SAC updates state after each environment action.
3. Does a 7× decode throughput improvement imply a 7× cheaper end-to-end workflow? No; prefill, retrieval, state updates, caching and pricing also matter.
4. What would you preserve when compacting a debugging session? The original issue, completion criteria, relevant files, confirmed findings, attempted fixes, test results and next steps.
5. How would you test the critique? Compare full history, selective reading alone, compaction alone where feasible, and both combined, controlling model, tasks and action budgets. Measure accuracy, peak context, token spend, actual cost and wall-clock latency; repeat runs and report uncertainty.

## 8. References and further reading

### Primary paper

Belcak, P., Muralidharan, S., Jiang, J., Fu, Y., Byeon, W., Ye, H., Angilly, R., Taghibakhshi, A., Liu, S.-Y., Ouyang, S., Heinrich, G., & Molchanov, P. (2026). *You don't need long context*. arXiv preprint arXiv:2611.05306v1. https://arxiv.org/abs/2611.05306 — Primary source for the research questions, methods, reported results and SSSM proposal.

### Additional resources (recommended reading order)

1. Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics, 12*, 157–173. https://doi.org/10.1162/tacl_a_00638 — Explains why having a large context window does not guarantee effective use of information throughout it.
2. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. *ICLR*. https://openreview.net/forum?id=WE_vluYUL-X — Provides the conceptual foundation for the reasoning/action/observation loop used by the paper's harnesses.
3. SWE-agent Team. (2025). *mini-swe-agent: The minimal AI software engineering agent* [Software]. https://github.com/swe-agent/mini-swe-agent — Provides an implementation-oriented resource for understanding how a minimal agent harness coordinates model calls and environment actions.
4. Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). *RULER: What's the real context size of your long-context language models?* arXiv:2404.06654. https://arxiv.org/abs/2404.06654 — Helps readers distinguish advertised context capacity from effective retrieval and reasoning ability.
5. Gu, A., & Dao, T. (2024). *Mamba: Linear-time sequence modeling with selective state spaces*. https://arxiv.org/abs/2312.00752 — Provides background on neural state-space models and helps clarify how they differ from the paper's proposed natural-language semantic state.

---
Source note: All reported experimental numbers are transcribed from the supplied paper, with section, figure or table locators above. Additional references are selected from its bibliography; external links were not independently checked. Examples and critique are educational interpretations. This repository is a reading guide, not a reproduction of the experiments or an official author repository.
