"""Public-only. Build a sparse sidecar from the exact SAM token section."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import zstandard
from lookup_env import sha

BASE = Path(__file__).resolve().parent


def read_public(size):
    sam = BASE / f"turbo{size}.sam"
    m = json.loads(sam.with_suffix(".manifest.json").read_text())
    if sha(sam.read_bytes()) != m["sha256"]:
        raise ValueError("SAM fingerprint mismatch")
    with sam.open("rb") as f:
        magic, version, n, length = struct.unpack("<8sIIQ", f.read(24))
        if (
            magic != b"EXL3SAM\0"
            or version != 1
            or length != m["metadata"]["payload_bytes"]
            or json.loads(f.read(n)) != m["metadata"]
        ):
            raise ValueError("SAM header mismatch")
        section = m["metadata"]["sections"][7]
        with zstandard.ZstdDecompressor().stream_reader(f) as stream:
            stream.seek(section["offset"])
            data = stream.read(section["count"] * 4)
    import numpy as np

    raw = np.frombuffer(data, dtype="u1").reshape(4, -1).T.tobytes()
    if sha(raw) != m["metadata"]["corpus_sha256"]:
        raise ValueError("corpus fingerprint mismatch")
    return raw, m


def main():
    if sys.byteorder != "little":
        raise RuntimeError("little-endian build required")
    exe = BASE / ".cpu/rank_index"
    exe.parent.mkdir(exist_ok=True)
    subprocess.run(["c++", "-std=c++17", "-O3", BASE / "index.cpp", "-o", exe], check=True)
    for size in map(int, sys.argv[1:]) if sys.argv[1:] else (50, 150, 300):
        raw, m = read_public(size)
        file = BASE / f"turbo{size}.idx"
        tmp = file.with_suffix(".idx.tmp")
        with tmp.open("wb") as out:
            subprocess.run([exe], input=raw, stdout=out, check=True)
        data = tmp.read_bytes()
        magic, slots, count, words = struct.unpack_from("<4I", data)
        if magic != 0x314D4153 or len(data) != 4 * (4 + slots + words):
            raise ValueError("index shape")
        tmp.replace(file)
        m["index"] = {"sha256": sha(data), "bytes": len(data), "contexts": count}
        file.with_suffix(".manifest.json").write_text(json.dumps(m, indent=1))
        print(size, m["index"], flush=True)


if __name__ == "__main__":
    main()
