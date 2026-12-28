"""Pack one audited bank with the runner. No private inputs are opened."""

import argparse
import hashlib
import json
import struct
import zipfile

import zstandard

from sam_turbo_bench import HERE, bundled, fingerprint, load_files


def package(size):
    sam, index, m = load_files(size)
    # The portable archive is restricted to the reference corpus and ranking index.
    expected_sam = "61036ef5b00edb407e48362e0a027d4c4b02d1fae1b0be31575c1d4f0b715721"
    expected_index = "558300361278a7ca8df82e778b400769872919318be87d63828a6657c9647875"
    if m["sha256"] != expected_sam or m["index"]["sha256"] != expected_index:
        raise ValueError("Only the reference 150 tier can be bundled. Use the loose runner for other builds.")
    path = HERE / "sam_turbo_bench.pyz"
    tmp = path.with_suffix(".pyz.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as arch:

        def add(name, data):
            info = zipfile.ZipInfo(name)
            arch.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=5)

        add("__main__.py", (HERE / "sam_turbo_bench.py").read_bytes())
        add("ranking.idx", index.words.cast("B").tobytes())
        with sam.open("rb") as source:
            _, _, length, n = struct.unpack("<8sIIQ", source.read(24))
            source.seek(length, 1)
            digest = hashlib.sha256()
            info = zipfile.ZipInfo("bank.csr")
            info.compress_type = zipfile.ZIP_DEFLATED
            with zstandard.ZstdDecompressor().stream_reader(source) as decoder, arch.open(info, "w") as out:
                while data := decoder.read(1024 * 1024):
                    digest.update(data)
                    out.write(data)
                    n -= len(data)
            if n:
                raise ValueError("Wrong SAM payload size")
        m["payload_sha256"] = digest.hexdigest()
        add("bank.json", json.dumps(m, separators=(",", ":")).encode())
        for notice in sorted((HERE / "notices").glob("*.txt")):
            add("notices/" + notice.name, notice.read_bytes())
    bundled(tmp)
    tmp.replace(path)
    print(path.name, path.stat().st_size, fingerprint(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", nargs="?", type=int, choices=[150], default=150)
    package(p.parse_args().size)
