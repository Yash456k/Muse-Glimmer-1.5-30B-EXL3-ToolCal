# 8 GiB model comparison

Weight payload excludes input embeddings, vision, metadata and padding. Serving used four 98,304-token slots on a 96 GB GPU. This does not certify 8 GiB runtime fit.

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

## EvalPlus HumanEval+ v0.1.10

Greedy, low effort, 4,096 tokens. Strict passes require both suites. GGUF used q4_0 K and V. All requests set a 1,024-token reasoning budget. Qwen uses thinking and lacks effort levels.

| Profile | Base /164 | Strict /164 | Base pass@1 | Strict pass@1 | Truncated | Mean tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| exl3-q4 | 162 | 152 | 98.78% | 92.68% | 0 | 346.5 | 300.6 |
| exl3-fp16 | 159 | 149 | 96.95% | 90.85% | 0 | 351.7 | 244.6 |
| atomic7460 | 149 | 138 | 90.85% | 84.15% | 1 | 502.9 | 372.1 |
| atomic7950 | 154 | 145 | 93.90% | 88.41% | 3 | 470.4 | 354.2 |
| oliver | 155 | 146 | 94.51% | 89.02% | 3 | 482.8 | 351.6 |
| qwen | 152 | 144 | 92.68% | 87.80% | 1 | 1045.1 | 337.5 |

EXL3 Q4 minus FP16 in percentage points, base +1.83, strict +1.83.

## Q4 retrieval and Agent-24

One multi-needle prompt per model, four depths by line. Agent-24 uses the repository's 12 terminal and 12 DeepSWE-style tasks, low effort, up to 16 turns and 8,192 output tokens per turn.

| Profile | Prompt tokens | Receipts /4 | Code /4 | Terminal /12 | SWE /12 | Total /24 | Seconds (agent) |
|---|---:|---:|---:|---:|---:|---:|---:|
| exl3-q4 | 90185 | 4 | 4 | 12 | 5 | 17 | 153.2 |
| atomic7460 | 90185 | 4 | 4 | 9 | 5 | 14 | 970.6 |
| oliver | 90185 | 4 | 4 | 9 | 7 | 16 | 938.2 |
| qwen | 89824 | 0 | 0 | 3 | 0 | 3 | 364.2 |
