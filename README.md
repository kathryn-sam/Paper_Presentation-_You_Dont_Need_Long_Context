# Paper Presentation- You Don't Need Long Context

This repository contains information related to Belcak et al.'s (2026) preprint "You Don't Need Long Context." 

This paper was presented by Siqi Shen and Kathryn Sam for the course course DS 5690-01 Gen AI Models in Theory Practice (2026F). 

In this repository, you will find:

**1.** A summary of the paper and some of its limitations (below). 

**2.** A pdf copy of the pre-print.

**3.** A Google colab notebook illustrating the core concepts of the paper, including an interactive class activity.

**4.** The webpage associated with the class activity that visualizes results.

**5.** Class presentation slides

# Paper summary

**Central takeaway:** A task may require access to a large amount of information without requiring all that information to remain in the model's active context simultaneously.

## 1. The problem: why long context matters

Large language models (LLMs) process tokens, or units of text, such as a word, part of a word, or punctuation. Any time a model is called, or invoked, to produce output, this is called an inference step. An LLM's **context** is the information available during an inference step, including instructions, task input, previous outputs and tool results. Its context window is the maximum token capacity of an invocation. A large window is a capacity, not necessarily a requirement for every task, and acts like the model's working memory.

Even though LLM providers advertise large context windows, this does not guarantee that every piece of information in context is used effectively. Many models lose accuracy well before reaching their maximum window size (Hsieh et al., 2024). For example, long-context models might struggle to use information that is in the middle of long contexts, compared to the beginning and end (Liu et al., 2024). Processing long contexts is also more costly, slower, and more memory-hungry. It is therefore important to ask whether maintaining long context windows are necessary. 

Belcak et al. (2026) distinguish two sources of long context:

- **Long-horizon tasks:** involve many dependent actions, such as debugging a repository, causing interaction history to accumulate.
- **Long-input tasks:** involve large source materials, such as collections of reports, which could fill a context window if loaded in full.

The paper generally treats 16K–50K tokens as short relative to contemporary frontier windows of roughly 256K or more. 

### Research questions

- RQ0: Are long contexts necessary?
- RQ1: Can long-horizon tasks be completed without long contexts?
- RQ2: Can long-input tasks be completed without long contexts?
- RQ3: Can long-horizon tasks be completed taking no more than a single action per context?

## 2. Approach: manage context rather than accumulate it

The authors use several techniques to manage context rather than accumulate it, and compare them across models. They use a minimal ReAct-style agent loop (Yao et al., 2023): the model selects an action, executes it through a Bash environment, observes the result and continues. They modify the harness (the software coordinating model calls and tools), rather than retraining the evaluated models.

| Regime | How it works | Main trade-off |
| --- | --- | --- |
| Full-History Accumulation (FHA) | Append every action and observation to one conversation. This is the default, or baseline behavior of a model without a context management technique. | Retains history but context grows. |
| End-of-Conversation Compaction (EoCC) | At a threshold, generate a task-relevant brief and start a new conversation with the original task and compacted state. | Smaller live context, but summaries can lose information. |
| Single-Action Compaction (SAC) | Maintain a semantic state with no conversational history. Execute one environment action, observe its result, update the semantic state and restart. | Very short live context, but frequent state updates add overhead. |

Conceptual illustration of Figure 3:

```text
FHA:  Task -> Action 1 -> Result 1 -> Action 2 -> Result 2 -> ...
EoCC: Task -> Actions/results -> Compact -> Restart(task, state) -> ...
SAC:  Task + State -> One action -> Result -> Updated state -> Restart
```

### 2.1 EoCC and the token budget

A configuration of 16K/12K means a 16,000-token total context limit and a 12,000-token compaction threshold. The difference reserves space for compaction. After the threshold is crossed, the model produces a bounded brief and the harness starts a new conversation under the same system instructions. A run can use many such conversations.

Compaction is not ordinary summarization. The authors emphasize preserving information useful for future execution: the original task, current work, intentions, next steps, decomposed plan, completion requirements, relevant evidence and pointers to artifacts. Repeated but irrelevant history can be discarded.

### 2.2 Selective input reading

In addition to compaction, the authors also test the use of selective input reading in long-input tasks. Instead of placing an entire document into the initial prompt, the harness exposes files in an external environment. The model uses tools such as `grep`, `sed`, `head` and bounded `doc-read` to locate and inspect relevant passages. Only returned excerpts enter the active context. EoCC is available if the resulting interaction grows too long.

Example (illustrative, not from the paper): to compare two reports' revenue figures, search both files for revenue, inspect nearby passages for units and reporting periods, retain the verified figures and calculate the difference. The full reports remain available for further checks.

## 3. Experimental design

Context management strategies are tested on several benchmark tasks (see table below). The principal accuracy experiments use Claude Opus 4.5 and GPT 5.6 Sol. Software engineering and terminal tasks use a released harness called mini-swe-agent (SWE-agent Team, 2025); other tasks use mini-agent, a generalization of mini-swe-agent away from software engineering. Cloud throughput experiments that calculate token generation costs use three open-weight models on H100 GPUs with cached prefixes and 1,024 generated tokens per request. Local measurements use a DGX Spark, batch size one, and five quantized open-weight models.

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

Costs are aggregate estimates for the benchmark. The FRAMES benchmark is a counterexample to uniformly improved accuracy: both models lose accuracy at every tested compaction setting.

### RQ2 — Long-input tasks (Section 4, Figure 6)

Selected changes relative to full-input baselines, in percentage points:

| Benchmark | Context limit | Opus | GPT |
| --- | ---: | ---: | ---: |
| LongBench v2 | 16K | −0.4 | +1.8 |
| AA-LCR | 16K | +19.0 | +1.0 |
| NIAH | 48K | +40.0 | +20.0 |
| RULER (recall) | 16K | +33.2 | +30.9 |
| BABILong | 16K | +24.9 | +23.3 |

Estimated savings range from 6.5–54.6× for Opus and 4.4–233.3× for GPT. The authors report near-zero median compactions, suggesting selective reading itself often keeps context small. When using selective reading and EoCC, while document length increases, the length of the conversation is largely bounded. 

### RQ3 — Single-action compaction (Section 5, Table 2)

| Model / benchmark | FHA accuracy | SAC accuracy | FHA median peak | SAC median peak |
| --- | ---: | ---: | ---: | ---: |
| Opus / SWE-bench Verified | 70.0% | 70.2% | 32K | 8K |
| Opus / Terminal-Bench | 47.2% | 51.8% | 27K | 9K |
| GPT / SWE-bench Verified | 84.4% | 82.4% | 18K | 7K |
| GPT / Terminal-Bench | 87.6% | 84.3% | 17K | 8K |

SAC substantially reduces median peak context without catastrophic accuracy loss in these four comparisons. 

### 4.4 An important exception: open-weight models

Appendix D reports that Qwen 3 Coder Next drops from 53.0% to 3.6% on SWE-bench Verified at 16K/12K. The authors attribute this largely to verbose trajectories leaving insufficient room for useful progress. All five local models lose SWE-bench accuracy at this tightest setting. Thus robustness depends on the model and task.

## 5. Semantic State Space Models (SSSMs)

Because SAC can yield comparable performance to full history accumulation at a fraction of the cost, the authors propose that models should be post-trained to perform SAC by default. In other words, LLMs should be post-trained to read a natural-language semantic state, reason about the next action, act, register the outcome and update the state so a separate inference instance can continue. The authors call a model that works in this way a semantic space state model. Semantic space state models draw on an existing model architecture, the space state model. This type of model is good at maintaining long contexts, but, compared to transformers, lacks the ability to perform intensive tasks (Wang et al., 2026).

A conceptual abstraction (not an equation reported by the authors):

```text
Action_t = policy(Task, State_t)
Observation_t = environment(Action_t)
State_(t+1) = update(Task, State_t, Action_t, Observation_t)
```

Unlike conventional neural state-space models, which carry a latent neural state across token generations, the proposed SSSM carries a human-readable language state across conversational turns. The paper merely proposes the idea of a SSSM, but does not evaluate it. 

## 6. Critical analysis

**Strengths.** The study separates task length from active context length, tests two independently developed frontier model families, uses diverse benchmarks, and distinguishes systems measurements from task accuracy. The SAC intervention is particularly informative because it tests whether a compact state can replace almost all conversational history without changing the underlying model.

**Limitations and implications:**

1. **Generalization:** The title is stronger than the evidence. The collapse in performance of open-weight models when using compaction demonstrates that short-context performance is not universal. The conclusion itself acknowledges that some tasks may benefit from long context.
2. **Confounded long-input comparison:** RQ2 changes both input access and context management. A selective-reading FHA condition and a full-input compression condition would help isolate the effects of retrieval and compaction.
3. **Cost assumptions:** Optimized retail savings extrapolate open-weight throughput measurements to closed-weight model pricing. In Table 3, GPT's nominal cost rises from $167.68 to $203.12 at 16K/12K even though optimized cost falls to $40.62. Actual savings depend on serving and pricing policies, cache reuse, tool overhead and additional model calls.
4. **Evaluation uncertainty:** Small percentage-point differences should not automatically be treated as reliable improvements or statistical equivalence. Paired task-level comparisons, repeated runs and uncertainty intervals would strengthen the interpretation.
5. **Interactive use:** Autonomous benchmark completion is not the same as maintaining continuity with a human over an evolving task. A summary optimized for the current goal may omit details relevant to future user requests.

**Overall assessment:** The evidence supports short active contexts as a promising design choice for many tool-enabled tasks, not the elimination of long-context capacity in every setting. An adaptive strategy that combines compaction, external memory and occasional longer contexts is a plausible extension worth testing.

## 7. Conclusion

The paper demonstrates that frequent compaction and selective input reading can often preserve task performance while reducing the amount of information held in active context. Single-action compaction further suggests that a compact semantic state can support sequential agent workflows. These findings motivate research into context management and model post-training rather than simply expanding context windows. However, the results do not establish that long contexts are unnecessary for every task or model, and the projected cost savings depend on serving and pricing assumptions.

## 8. References

### Primary paper

Belcak, P., Muralidharan, S., Jiang, J., Fu, Y., Byeon, W., Ye, H., Angilly, R., Taghibakhshi, A., Liu, S.-Y., Ouyang, S., Heinrich, G., & Molchanov, P. (2026). *You don't need long context*. arXiv preprint arXiv:2611.05306v1. https://arxiv.org/abs/2611.05306 — Primary source for the research questions, methods, reported results and SSSM proposal.

### Additional resources (recommended reading order)

1. Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics, 12*, 157–173. https://doi.org/10.1162/tacl_a_00638 — Explains why having a large context window does not guarantee effective use of information throughout it.
2. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. *ICLR*. https://openreview.net/forum?id=WE_vluYUL-X — Provides the conceptual foundation for the reasoning/action/observation loop used by the paper's harnesses.
3. SWE-agent Team. (2025). *mini-swe-agent: The minimal AI software engineering agent* [Software]. https://github.com/swe-agent/mini-swe-agent — Provides an implementation-oriented resource for understanding how a minimal agent harness coordinates model calls and environment actions.
4. Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). *RULER: What's the real context size of your long-context language models?* arXiv:2404.06654. https://arxiv.org/abs/2404.06654 — Helps distinguish advertised context capacity from effective retrieval and reasoning ability.
5. Wang, X., Wang, S., Ding, Y., Li, Y., Wu, W., Rong, Y., ... & Tang, J. (2026). State space model for new generation network alternative to transformers: a survey. *Visual Intelligence, 4*(1), 29. https://doi.org/10.1007/s44267-026-00133-1 — Provides a review of neural state-space models and compares them with transformers. 
