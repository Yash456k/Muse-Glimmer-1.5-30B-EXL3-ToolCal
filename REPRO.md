# Reproducing the SC-QAD 1.93 bpw measurements

Run these blocks in order in one Bash session from this repository's top directory.
Use Linux x86-64, Python 3.12, Git, curl, uv and a CUDA 12.8 compatible NVIDIA
driver. The reference GPU was an RTX PRO 6000 Blackwell Server Edition.
Allow space for the BF16 teacher, both EXL3 downloads and the package cache.
Access to the teacher may require accepting its terms and running `hf auth login`.
The commands create a separate working directory and leave the receipts intact.

## Environment and inputs

```bash
set -euo pipefail
probe="$PWD/exl3_filled_vram_probe.py"
work=$(mktemp -d "$HOME/glimmer-repro.XXXXXXXX")
cd "$work"
echo "$work"
git clone --depth 1 --branch v1.7.6 https://github.com/turboderp-org/exllamav3.git engine
git clone https://github.com/theroyallab/tabbyAPI.git tabbyAPI
git -C tabbyAPI checkout --detach 6c24cb59ba73c320fb149da2a1a6dc9fd8556da4
uv venv -p 3.12 .venv
source .venv/bin/activate
wheel=exllamav3-1.7.6+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl
curl -fL --retry 3 "https://github.com/turboderp-org/exllamav3/releases/download/v1.7.6/$wheel" -o "$wheel"
echo "ddccda6142698bc1fe1e21c6aa512e92bdb75cb0b1fc6dbe26fbbcb6570a3e04  $wheel" | sha256sum -c -
python - <<'PY' > requirements.txt
import tomllib
with open("tabbyAPI/pyproject.toml", "rb") as f:
    print(*tomllib.load(f)["project"]["dependencies"], sep="\n")
PY
torch_url=https://download-r2.pytorch.org/whl/cu128/torch-2.9.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl
uv pip install "torch @ $torch_url" "./$wheel" triton 'flash-linear-attention>=0.5.0' -r requirements.txt \
  datasets==4.1.1 pyarrow==21.0.0 tabulate nvidia-ml-py huggingface-hub==2.8.0 transformers==5.24.0
python -c 'import torch; from exllamav3.ext import exllamav3_ext; print(torch.cuda.get_device_name(0))'
name=Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw
target="models/$name"
teacher=models/teacher
draft=models/assistant
mkdir -p outputs
hf download "yash456k/$name" --revision 16aa6bd9b1eee317dfaa1f1024c7e1288238f7c6 --local-dir "$target"
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir "$teacher"
hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw --revision 0bf84e090e902fe40e99c3c269f50bad18e38456 --local-dir "$draft"
echo "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3  $target/chat_template.jinja" | sha256sum -c -
```

## WikiText-2 and DFlash-2

Keep the quantized model in position A and BF16 in position B. The script uses
the WikiText-2 raw test split, ten rows of 2,048 tokens. The second command
runs the bundled greedy speculative decoding prompts at 65,536 tokens.

```bash
python engine/eval/model_diff.py -ma "$target" -mb "$teacher" -r 10 -l 2048 2>&1 | tee outputs/model_diff_qad_675gb.txt
python engine/eval/spec_decode.py -m "$target" -dm "$draft" -cs 65536 -tokens 512 2>&1 | tee outputs/spec_decode_qad_675gb.txt
```

The [category table](results/spec_decode_qad_675gb.txt) includes slowdowns.
The [separate 16K run](results/dflash2_bench_qad_675gb.json) used 1,536
speed-test tokens and recorded 6/8 greedy matches. It failed the parity check.

## Filled cache and needle

Use a single visible GPU at device index 0. The [included probe](exl3_filled_vram_probe.py)
prefills 130,560 tokens in 1,024-token chunks with a passcode halfway through
the filler, then generates 256 tokens with no draft and no early stop.
Retrieval checks the entire generated sequence, including reasoning.
The probe samples NVML after loading, prefill and generation. Its process
measurement can exceed PyTorch reserved memory. The [original run](results/filled_vram_qad_675gb.json)
found the passcode and failed the 8 GiB gate at 8.0547 GiB. This run does
not establish a 96K fit on a laptop. Throughput and memory depend on hardware.

```bash
python "$probe" -m "$target" --contexts 131072 --cache-quant 4 \
  --chat-template "$target/chat_template.jinja" --out-json outputs/filled_vram_qad_675gb.json
cat outputs/filled_vram_qad_675gb.json
```

## TabbyAPI 6c24cb59

This reproduces the four-slot FP16 server profile. It needs substantially more
than 8 GiB. The [validation report](results/OPENV_STEP1_REPORT.md) recorded
21,553 MiB device-wide at peak. Keep this unauthenticated service on loopback.

```bash
test ! -e "$target/tabby_config.yml"
cat > tabbyAPI/config.yml <<YAML
network:
  host: 127.0.0.1
  port: 8080
  disable_auth: true
  enable_metrics: true
  web_ui: false
logging:
  log_prompt: false
  log_requests: false
  log_live_status: false
model:
  model_dir: "$work/models"
  model_name: "$name"
  backend: exllamav3
  max_seq_len: 262144
  cache_size: 1048576
  cache_mode: FP16
  max_batch_size: 4
  ngram_ram: true
  reasoning: true
  tool_format: muse_glimmer
draft_model:
  draft_mode: disabled
sampling:
  override_preset:
  temperature: {override: 1.0, force: false}
  top_p: {override: 0.95, force: false}
  top_k: {override: 20, force: false}
  min_p: {override: 0.0, force: false}
  repetition_penalty: {override: 1.0, force: false}
YAML
(cd tabbyAPI && python -u main.py)
```

After startup, send a request from a second shell.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw",
  "messages":[{"role":"user","content":"What is 17 times 19?"}],
  "reasoning_effort":"xhigh","max_tokens":32768,"temperature":1.0,
  "top_p":0.95,"top_k":20,"min_p":0.0,"repetition_penalty":1.0
}'
```

## Receipt scope

The four `agent_*.json` files retain per-task metrics for the internal
Agent-24 tests at both output caps. The TabbyAPI validation includes a fifth
set of 24 results. These are independent tests with no official leaderboard
score. The Stage A PTQ checkpoint and internal agent harness are not distributed
here. The commands above target the published SC-QAD model.

Exports omit machine paths, local endpoints, diagnostic tracebacks, download
progress, terminal colors and speculative sample completions. Task failures
retain their status and first diagnostic line. Model names replace local
directories. All measured numbers, including failed checks, are retained.
