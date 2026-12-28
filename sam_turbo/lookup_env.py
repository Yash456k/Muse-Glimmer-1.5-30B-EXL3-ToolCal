"""CPU-only build against a local ExLlamaV3 checkout and Muse tokenizer."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

S = Path(__file__).resolve().parent
OUT = S / ".cpu"
EX = Path(os.environ.get("LOOKUP_EX", "exllamav3")).resolve()
MODEL = Path(os.environ.get("LOOKUP_MODEL", "model")).resolve()
TOKEN_FILES = {"tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
               "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
               "added_tokens.json": None}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def tokenizer():
    from tokenizers import Tokenizer
    for name, value in TOKEN_FILES.items():
        path = MODEL / name
        if (sha(path.read_bytes()) if path.exists() else None) != value:
            raise ValueError(f"Unrecognized Muse tokenizer file: {name}")
    return Tokenizer.from_file(str(MODEL / "tokenizer.json"))

def cpu_ext():
    from torch.utils.cpp_extension import load
    d = OUT / "build"
    d.mkdir(parents=True, exist_ok=True)
    return load(name="lookup_sam", sources=[str(S / "lookup_sam.cpp")],
                build_directory=str(d), extra_include_paths=[str(EX / "exllamav3_ext")],
                extra_cflags=["-O2", "-g0"], with_cuda=False, verbose=False)

def load_bank(ext, tokenizer, path):
    # Load the original NgramCorpus class with only its ext module redirected.
    name = "_cpu_exl.generator.ngram"
    sys.modules["_cpu_exl.ext"] = ModuleType("_cpu_exl.ext")
    sys.modules["_cpu_exl.ext"].exllamav3_ext = ext
    spec = importlib.util.spec_from_file_location(name, EX / "generator/ngram.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.NgramCorpus(path, SimpleNamespace(config=SimpleNamespace(directory=MODEL),
                                                actual_vocab_size=tokenizer.get_vocab_size()))

if __name__ == "__main__":
    print(tokenizer().get_vocab_size(), cpu_ext().BC_SAM().length())
