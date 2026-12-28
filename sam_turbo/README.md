# SAM Turbo

SAM Turbo proposes tokens from a live suffix automaton and a frozen CPU corpus. The target checks the proposals on the GPU. The proposer needs **zero GPU weight or KV bytes**. Target verification still needs GPU memory. The reference tier uses 154,377,768 bytes of host data for the automaton and 25,567,204 bytes for ranking.

This directory contains the corpus builder, indexer and standalone benchmark. It ships no generated corpus, prompts from evaluation runs, model weights or executables. The [96K session](../results/rtx4060_8gb_turbo/96k_sam_turbo_laptop.json) used this CPU proposer with a separate tuned Head Swap wrapper. The standalone benchmark compares proposers with the ordinary head at 16K or 32K.

## Rebuild on Linux

Use a little-endian Linux host with Python development headers, Clang, a C++17 compiler available as `c++`, and Debian's `node-lodash` package. Use a fresh Python environment. For byte-identical data, the reference build used CPython 3.13.18, CPU PyTorch 2.16.0, Debian Lodash 4.17.21+dfsg+~cs8.31.198.20210220-9+deb13u1 and the following Python packages.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.5 tokenizers==0.23.3 zstandard==0.26.0 ninja==1.13.2 setuptools==78.1.0 \
    networkx==3.7 mpmath==1.3.0 jinja2==3.1.6 click==8.5.1 packaging==26.4 sympy==1.14.0
```

From this directory, set `LOOKUP_EX` to the **package directory** in an ExLlamaV3 1.7.6 source checkout containing `exllamav3_ext/sam.cpp` and `generator/ngram.py`. Set `LOOKUP_MODEL` to the local [SC-QAD target](https://huggingface.co/yash456k/Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw) directory. Only its original `tokenizer.json` and `tokenizer_config.json` are needed to build. The commands below assume both downloads are alongside the Git repository.

```bash
export LOOKUP_EX="$(realpath ../../exllamav3/exllamav3)"
export LOOKUP_MODEL="$(realpath ../../Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw)"
export CXX=clang++ MAX_JOBS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python build.py 150
python make_index.py 150
python sam_turbo_bench.py --check --model "$LOOKUP_MODEL" --size 150
```

The builder generates short syntax examples, reads Lodash and selected installed library sources in a fixed order, collects license notices, and validates the compressed automaton with the engine's CPU loader. The indexer reads the verified token section and builds a frequency table. A different Python distribution or library revision can change the input bytes. The reference build has 8,522 documents, 3,558,014 IDs including boundaries and 635,597 indexed contexts.

| Generated file | SHA-256 for the measured 150 tier |
|---|---|
| `turbo150.sam` | `61036ef5b00edb407e48362e0a027d4c4b02d1fae1b0be31575c1d4f0b715721` |
| `turbo150.idx` | `558300361278a7ca8df82e778b400769872919318be87d63828a6657c9647875` |

For a different corpus budget, use 50 or 300 consistently for all three commands. The numbers are tier names. The manifest records actual sizes and hashes. The loose runner reads the matching `.sam`, `.idx` and `.manifest.json` beside it. Keep the generated notices with the data.

## Run on a GPU

For the reference 150 tier, run `python bundle.py 150` on the build host. This verifies the two reference digests and creates `sam_turbo_bench.pyz` with the runner, payload, index and notices. Copy that file to the inference machine. Its integrity check uses only the Python standard library. For generation, activate a CUDA environment with ExLlamaV3 1.7.6, matching PyTorch and the local target weights.

```powershell
$model = ".\models\Muse-Glimmer-1.5-30B-exl3-SC-QAD-1.93bpw"
python .\sam_turbo_bench.pyz --check --model $model
python -u .\sam_turbo_bench.pyz --run --model $model --ctx 16384 --tokens 128
```

On Linux the loose runner also needs `zstandard`. Use a CUDA environment for this step.

```bash
python -u sam_turbo_bench.py --run --size 150 --model "$LOOKUP_MODEL" --ctx 16384 --tokens 128
```

Each prompt runs native greedy twice, live lookup once and ranked adaptive lookup once. A custom `--prompts` file must be a JSON array of nonempty user messages. The runner reports timing and token agreement without printing completions. Exit code 2 means at least one output diverged. Check `equal_to_first_native` before comparing rates on matching outputs.

The project source uses the [Apache 2.0 license](../LICENSE). Corpus inputs retain their respective licenses.

## Windows loose data and 96K mode

The Linux build reads the installed sources, `/usr/share/nodejs/lodash/lodash.js`, `/usr/share/doc/node-lodash/copyright` and `LICENSE.txt` in the CPython standard library. Check these files before building. The manifest includes the Python version. A locally valid build can have different hashes. `bundle.py` intentionally accepts only the reference pair. Keep a different build loose with its own matching manifest and license notices.

Copy `turbo150.sam`, `turbo150.idx`, `turbo150.manifest.json` and `notices/` into this directory on Windows. From the repository root in the [runner environment](../exl3_8gb_turbo/README.md) use the following commands.

```powershell
python -m pip install zstandard
python sam_turbo/sam_turbo_bench.py --check --size 150 --model models/target
python -m exl3_8gb_turbo.cli --mode long96k --bank-dir sam_turbo --output long-frozen.json
```

The check validates data only. GPU generation separately checks exact engine sources for `generator/ngram.py`, `generator/job.py`, `generator/generator.py` and `model_init.py`. Local modifications can fail this check even with version 1.7.6. For the self-contained live-only run, omit `--bank-dir sam_turbo`. That mode uses the package's live ranker without the frozen frequency index.
