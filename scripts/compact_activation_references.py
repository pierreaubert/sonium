#!/usr/bin/env python3
"""Compact the resolved precise ACTIV references for the QA gate.

Keeps every sample inside the two activation event windows and a
1-in-10 decimation elsewhere. Validates that the decimation error
against the full reference stays below 5% of the 1% history budget
on every physical channel, and records SHA-256 provenance.
"""
import bisect
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5"
WINDOWS = [(0.498, 0.503), (0.998, 1.017001)]
STRIDE = 4


def interp(t, v, x):
    i = bisect.bisect_left(t, x)
    if i == 0:
        return v[0]
    if i >= len(t):
        return v[-1]
    w = (x - t[i - 1]) / (t[i] - t[i - 1])
    return v[i - 1] + w * (v[i] - v[i - 1])


def budget(ta, a, tb, b, rel=0.01):
    end = min(ta[-1], tb[-1])
    grid = ta
    e = n = 0.0
    prev_a = a[0]
    prev_b = interp(tb, b, grid[0])
    for i in range(1, len(grid)):
        av = a[i]
        bv = interp(tb, b, grid[i])
        w = 0.5 * (grid[i] - grid[i - 1])
        e += w * ((av - bv) ** 2 + (prev_a - prev_b) ** 2)
        n += w * (av * av + prev_a * prev_a)
        prev_a, prev_b = av, bv
    return math.sqrt(e) / (rel * math.sqrt(n) + 1e-8 * math.sqrt(end))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compact(level):
    src = ROOT / f"resolved_precise_ultrafine_{level}_reference.json.gz"
    with gzip.open(src, "rt") as fh:
        doc = json.load(fh)
    time = doc["time"]
    keep = [i for i, t in enumerate(time)
            if i % STRIDE == 0 or any(a <= t <= b for a, b in WINDOWS)]
    if keep[-1] != len(time) - 1:
        keep.append(len(time) - 1)
    tt = [time[i] for i in keep]
    channels = {}
    worst = ("", 0.0)
    for name, ch in sorted(doc["channels"].items()):
        if name == "TIME STEP":
            continue
        vals = ch["values"] if isinstance(ch, dict) else ch
        kept = [vals[i] for i in keep]
        b = budget(time, vals, tt, kept)
        if b > worst[1]:
            worst = (name, b)
        assert b <= 0.05, f"{level} {name}: decimation budget {b}"
        channels[name] = kept
    out = {"time": tt, "channels": channels}
    dst = ROOT / f"gate_precise_{level}_reference.json.gz"
    with gzip.open(dst, "wt") as fh:
        json.dump(out, fh, separators=(",", ":"))
    return {
        "level": level,
        "source": src.name,
        "source_sha256": sha256(src),
        "compacted": dst.name,
        "compacted_sha256": sha256(dst),
        "source_samples": len(time),
        "kept_samples": len(tt),
        "channels": len(channels),
        "worst_decimation_budget": {"channel": worst[0], "budget": worst[1]},
        "event_windows": WINDOWS,
        "stride_outside_windows": STRIDE,
        "source_meta": doc.get("meta"),
    }


if __name__ == "__main__":
    records = [compact(level) for level in ["coarse", "fine"]]
    prov = ROOT / "gate_precise_provenance.json"
    prov.write_text(json.dumps(records, indent=2) + "\n")
    for r in records:
        print(r["level"], r["source_samples"], "->", r["kept_samples"],
              "worst", r["worst_decimation_budget"])
    print("provenance:", prov)
