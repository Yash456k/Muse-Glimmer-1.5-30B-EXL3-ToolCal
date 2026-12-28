# Server comparison under a weights-only budget

Weight payload excludes input embeddings, vision, metadata and padding. Serving used four 98,304-token slots on an RTX PRO 6000 Blackwell 96 GB. All rival timing and scores come from this server experiment. No rival was timed on the laptop. This does not certify 8 GiB runtime fit.

| Model | Disk bytes | CPU embedding bytes | GPU weight bytes | GPU GiB |
|---|---:|---:|---:|---:|
| teacher | 59553432752 | 2689662976 | 53019898880 | 49.37863 |
| exl3 | 10409746041 | 2689662976 | 6748551556 | 6.28508 |
| atomic7460 | 7459970848 | 346714368 | 7100118272 | 6.61250 |
| atomic7950 | 7949829152 | 441272832 | 7495418112 | 6.98065 |
| oliver | 8048719488 | 577857280 | 7457738496 | 6.94556 |
| qwen | 5680522464 | 572129280 | 5097424896 | 4.74735 |

## WikiText-2 raw test

10 independent 2,048-token prefills. No added BOS. 20,470 next-token predictions. FP32 softmax over 202,048 entries. Teacher used BF16 PyTorch. GGUF used F16 KV. EXL3 used full prefill without a persistent cache.

Token SHA-256 98359d65fca78cd8c9726763296ca7c3fe85dd92dddaf03e6ad00d535460183f

| Model | KL nats | PPL | Top-1 agreement | Next-token accuracy |
|---|---:|---:|---:|---:|
| teacher | 0.0000000 | 6.04155 | 100.000% | 59.707% |
| exl3 | 0.3604554 | 8.15151 | 77.587% | 55.203% |
| atomic7460 | 0.5795834 | 9.53922 | 71.295% | 52.643% |
| atomic7950 | 0.4003230 | 8.42192 | 75.877% | 54.485% |
| oliver | 0.3785229 | 7.87881 | 77.264% | 54.934% |

## HumanEvalPlus dataset v0.1.10

Grader commit `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e` of EvalPlus.

Greedy, low effort, 4,096 tokens. Strict passes require both suites. GGUF used q4_0 K and V. All requests set a 1,024-token reasoning budget. Qwen uses thinking and lacks effort levels.

| Profile | Base /164 | Strict /164 | Base pass@1 | Strict pass@1 | Truncated | Mean tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| exl3-q4 | 162 | 152 | 98.78% | 92.68% | 0 | 346.5 | 300.6 |
| exl3-fp16 | 159 | 149 | 96.95% | 90.85% | 0 | 351.7 | 244.6 |
| atomic7460 | 149 | 138 | 90.85% | 84.15% | 1 | 502.9 | 372.1 |
| atomic7950 | 154 | 145 | 93.90% | 88.41% | 3 | 470.4 | 354.2 |
| oliver | 155 | 146 | 94.51% | 89.02% | 3 | 482.8 | 351.6 |
| qwen | 152 | 144 | 92.68% | 87.80% | 1 | 1045.1 | 337.5 |

EXL3 Q4 minus FP16 in percentage points, base +1.83, strict +1.83. Strict gained 76, 95, 116 and 118 and lost 97. One greedy pass cannot establish equivalence.

## Q4 retrieval and Agent-24

One multi-needle prompt per model, four depths by line. Agent-24 uses the repository's 12 terminal and 12 DeepSWE-style tasks, low effort, up to 16 turns and 8,192 output tokens per turn.

| Profile | Prompt tokens | Strict keyed fields | Values after prefix check | Terminal /12 | SWE /12 | Total /24 | Seconds (agent) |
|---|---:|---:|---:|---:|---:|---:|---:|
| exl3-q4 | 90185 | 8/8 | 8/8 | 12 | 5 | 17 | 153.2 |
| atomic7460 | 90185 | 8/8 | 8/8 | 9 | 5 | 14 | 970.6 |
| oliver | 90185 | 8/8 | 8/8 | 9 | 7 | 16 | 938.2 |
| Qwen3.5-9B | 89824 | 0/8 | 8/8 | 3 | 0 | 3 | 364.2 |

**Qwen3.5-9B retrieved 8/8 values but scored 0/8 under literal JSON keys.** Expected → returned keys were `25` → `S25`, `50` → `S50`, `75` → `S75`, `90` → `S90`. The scorer checks two fields per key. A post hoc diagnostic removed only a leading S. Every receipt and Python return statement matched at the right depth. Each needle JSON retains the original strict fields and includes the expected object and parsed response.

Each profile had separate prompt calibration. The needle timer includes calibration, tokenization and generation. Qwen used its own tokenizer, template and thinking mode. Only Muse variants share the ten Wiki reference hashes. TabbyAPI and llama.cpp have different Q4 formats. The pinned [Muse template](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw/blob/0bc142747684febb100fe0488ad5bbdb05c5d866/chat_template.jinja) matches `template.sha256`. The inference freeze records local build inputs and differs from the separate server recipe.

| Runtime | Startup MiB, whole device | Mean generated IDs per agent task | Tasks at 16 turns |
|---|---:|---:|---:|
| EXL3 Q4 | 9,115 | 1,769 | 0 |
| Atomic7460 | 9,477 | 7,572 | 6 |
| Oliver | 9,807 | 6,772 | 4 |
| Atomic7950 | 9,851 | — | — |
| Qwen | 10,845 | 6,148 | 22 |
| EXL3 FP16 | 12,713 | — | — |

These four-slot snapshots cannot establish one-slot memory requirements. Agent time includes different output lengths and numbers of turns. Oliver had lower Wiki perplexity and passed 7/12 SWE tasks versus 5/12 for EXL3. These summaries omit full agent traces, grading programs and the server launch harness.
