#!/usr/bin/env python3
"""Compare two HuggingFace safetensors repos WITHOUT downloading the weights.

A safetensors file starts with a little-endian u64 header length followed by that many
bytes of JSON describing every tensor (dtype, shape, data offsets). Two HTTP range
requests therefore fetch the entire tensor table for a multi-gigabyte shard.

Use it to answer "is pack B a drop-in for the loader that serves pack A?" in seconds
instead of downloading hundreds of GB and discovering the answer at load time.

    ./scripts/pack-header-check.py \\
        micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw \\
        jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw

Exit code 0 = identical name set and identical dtypes/shapes on every sampled file.
"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys

# Files whose headers carry the interesting geometry: one early layer, a late layer,
# and the head/MTP shard (where drafter and markov heads live).
SAMPLE = ["layer-00.safetensors", "layer-23.safetensors", "head-mtp.safetensors"]


def fetch(url: str, byte_range: str | None = None) -> bytes:
    cmd = ["curl", "-sSL", "--max-time", "120"]
    if byte_range:
        cmd += ["-r", byte_range]
    cmd.append(url)
    r = subprocess.run(cmd, capture_output=True, check=True)
    return r.stdout


def resolve(repo: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def index(repo: str) -> dict:
    # /raw/ returns the Git LFS *pointer* for LFS-stored files (index.json usually is),
    # which is not JSON. /resolve/ follows LFS and returns the real content.
    raw = fetch(resolve(repo, "model.safetensors.index.json"))
    if raw.startswith(b"version https://git-lfs"):
        raise SystemExit(
            "index.json came back as an LFS pointer — this build of curl/networking "
            "did not follow the LFS redirect; retry or use `hf download` for the index")
    return json.loads(raw)


def header(repo: str, fname: str) -> dict[str, tuple[str, tuple]]:
    """Return {tensor_name: (dtype, shape)} for one shard, via two range requests."""
    url = resolve(repo, fname)
    n = struct.unpack("<Q", fetch(url, "0-7"))[0]
    blob = fetch(url, f"8-{8 + n - 1}")
    table = json.loads(blob)
    table.pop("__metadata__", None)
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in table.items()}


def main(a: str, b: str) -> int:
    print(f"A = {a}\nB = {b}\n")
    ia, ib = index(a), index(b)
    wa, wb = ia["weight_map"], ib["weight_map"]

    print(f"index: A={len(wa):,} tensors / {len(set(wa.values()))} files   "
          f"B={len(wb):,} tensors / {len(set(wb.values()))} files")
    if set(wa) != set(wb):
        only_a, only_b = sorted(set(wa) - set(wb))[:5], sorted(set(wb) - set(wa))[:5]
        print(f"  NAME SETS DIFFER — only in A: {only_a}\n                              only in B: {only_b}")
        print("  -> not a drop-in; the loader will reject one of these.")
        return 1
    print("  name sets identical")

    files_a = sorted(set(wa.values()))
    sample = [f for f in SAMPLE if f in files_a] or files_a[:3]
    bad = 0
    for f in sample:
        if f not in set(wb.values()):
            print(f"  {f:26s} present in A only")
            bad += 1
            continue
        ha, hb = header(a, f), header(b, f)
        if set(ha) != set(hb):
            print(f"  {f:26s} header name sets differ")
            bad += 1
            continue
        mism = {k for k in ha if ha[k] != hb[k]}
        dtypes = sorted({v[0] for v in ha.values()})
        print(f"  {f:26s} {len(ha):5,} tensors  dtypes={dtypes}  "
              f"{'dtype/shape identical' if not mism else f'{len(mism)} MISMATCHES'}")
        for k in sorted(mism)[:4]:
            print(f"      {k}: A={ha[k]} B={hb[k]}")
        bad += len(mism)

    print("\nVERDICT:", "identical geometry — safe to treat as a drop-in for the same loader"
          if bad == 0 else f"{bad} differences — NOT a drop-in")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or not all(re.search(r"/", a) for a in sys.argv[1:3]):
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
