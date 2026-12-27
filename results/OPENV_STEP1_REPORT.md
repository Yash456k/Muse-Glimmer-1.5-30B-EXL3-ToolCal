# Step 1 TabbyAPI validation

Status **passed**
Live server check.
Independent Pi-style Agent-24 subset. No official benchmark scores.

Model `Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw`

Four slots × 262,144 tokens, FP16 KV, no draft, native Muse Glimmer.
xhigh reasoning, 32,768 output limit. Temperature 1.0, top-p 0.95.

- text_layers — 6,075,505,280 bytes
- lm_head — 673,046,276 bytes
- embed_tokens — 2,689,662,976 bytes
- vision — 971,097,276 bytes
- GPU weights — 6,748,551,556 bytes
- Estimated single-context minimum — 6.748551556 + 3.6 + 1.5 = 11.848551556 GB

NVIDIA RTX PRO 6000 Blackwell Server Edition device-wide use at startup 21033 MiB of 97887 MiB.
Sampled peak with four active requests 21553 MiB.

- Native tool round trip passed at top-k 20 (206 output, 101 reasoning tokens).
- Native tool round trip passed at top-k 64 (192 output, 95 reasoning tokens).
- Slot 0 retrieved both times at [65745, 65922] prompt tokens.
- Slot 1 retrieved both times at [82127, 82511] prompt tokens.
- Slot 2 retrieved both times at [98506, 98906] prompt tokens.
- Slot 3 retrieved both times at [131275, 131596] prompt tokens.

## Agent subset — 23/24 solved (unprivileged user)

Terminal: 12/12 | DeepSWE: 11/12 | bad_tool_args: 1 | unknown_tool_calls: 0 | reasoning_leaks: 1

Reasoning leak samples:
- `tb_log_forensics` matched `<atem`: `ing? Hmm tool invocation format: I used <atem:parameter name="path">... and <atem:parameter name="content`

Reasoning tokens are re-encoded without BOS. Time includes tool execution and verification.

| Task | Solved | Output | Reasoning | Minutes |
| --- | --- | ---: | ---: | ---: |
| tb_jsonl_rollup | True | 4960 | 2669 | 1.275 |
| tb_bash_spaces | True | 10712 | 6480 | 2.532 |
| tb_git_bisect_fix | True | 3301 | 1430 | 0.901 |
| tb_sqlite_etl | True | 6028 | 3409 | 1.536 |
| tb_log_forensics | True | 3379 | 1060 | 0.841 |
| tb_ini_json_merge | True | 5473 | 3468 | 1.194 |
| tb_tar_manifest | True | 4716 | 2849 | 1.017 |
| tb_csv_diff | True | 2985 | 2067 | 0.592 |
| tb_cron_window | True | 4196 | 2544 | 0.842 |
| tb_symlink_audit | True | 8120 | 5920 | 1.561 |
| tb_makefile_repair | True | 4656 | 3116 | 0.999 |
| tb_binary_tlv_decode | True | 3280 | 1700 | 0.634 |
| swe_lru_ttl_cache | True | 11710 | 8461 | 2.220 |
| swe_dag_scheduler | True | 10783 | 6534 | 2.047 |
| swe_mini_sql | True | 20541 | 14264 | 3.912 |
| swe_http_router | False | 17475 | 13804 | 3.283 |
| swe_expr_eval | True | 15877 | 11630 | 3.097 |
| swe_diff_apply | True | 25670 | 19547 | 4.896 |
| swe_rate_limiter | True | 16409 | 11585 | 3.190 |
| swe_kv_wal | True | 12915 | 8855 | 2.472 |
| swe_semver_resolver | True | 18549 | 13152 | 3.493 |
| swe_markdown_table | True | 37382 | 29699 | 6.829 |
| swe_cron_matcher | True | 19828 | 12841 | 3.735 |
| swe_event_bus | True | 24550 | 19670 | 4.566 |
| Mean | | 12229.0 | 8614.8 | 2.403 |

