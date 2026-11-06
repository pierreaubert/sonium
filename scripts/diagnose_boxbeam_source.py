"""Check all original BOXBEAM physical histories under AMS target refinement."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from audit_ams_runtime import PIN, STARTER, legacy_name
from diagnose_leak_source import ENGINE
from diagnose_qbat_transient import budget, series

TARGETS = {
    .00009375: "95468472e06c3278f8d95532149d7567a106cb651e22d204d8a34022834a0e08",
    .000046875: "0d15205e382cb92429dfe42950587fcf4ff3e066c54c9f4b2e9695ef3454f0d7",
    .0000234375: "3dfa293006b6864073c0fdbb35ab00122f702d347d779a25854b15c1b6054f36",
    .00001171875: "c5914bb3aceaeae884bfc42089a855432a855382f9eb57cfdfec9209d8938e13",
    .000005859375: "04da721bbef46db0eed2095a3afc34e046ae7421a3f9c174e8a85d58cc88e801",
    .0000029296875: "0ba70b7f947c5647a36eba7b22c437de36e2ffd01b06ae52e7931d324f41e775",
    .00000146484375: "a982d7eab30bfcc0a07649eadf09e714695e603bab49a21f3ba72a1a83fca1cd",
    .000000732421875: "cb3a5ca1ac2f6199d63b12814e562e502e182808f7ee986fea6f5fb55ba4957b",
}
PAIRS = list(zip(list(TARGETS)[:-1], list(TARGETS)[1:]))
INCLUDE = "130b846f8a588888aa1839d18a7a147c1f8f9d5c2fcf93f92ff85dac96609a26"
GOLD = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


def load(path, job):
    raw = path.read_bytes();doc = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    expected = TARGETS.get(job.get("target_timestep"));meta = doc.get("meta", {})
    if job.get("case") != "AMS/boxbeam" or expected is None or job.get("ams_scale") != .67 or job.get("end") != 8.01 or job.get("output_interval") != .01:
        raise ValueError("Unsupported original AMS refinement controls")
    physical = {"BOXBEAM_0000.rad": STARTER, "BOXBEAM_0001.rad": expected, "qadiags.inc": INCLUDE}
    executed = job.get("executed_input_sha256", {})
    if any(executed.get(k) != v for k, v in physical.items()):
        raise ValueError("Executed original BOXBEAM inputs changed")
    if doc.get("case") != "AMS/boxbeam" or not meta.get("normal_termination") or meta.get("engine_commit") != PIN \
            or meta.get("exe_sha256", {}).get("engine") != ENGINE \
            or meta.get("deck_sha256") != dict(starter=STARTER, engine=expected) or meta.get("decimation") is not None:
        raise ValueError("Original source executable, decks or termination changed")
    baseline = json.load(gzip.open(GOLD / "original_reference.json.gz"))
    names = {legacy_name(k) for k in baseline["channels"] if legacy_name(k) != "TIME STEP"}
    channels = {legacy_name(k): (doc["time"], v["values"]) for k, v in doc["channels"].items() if legacy_name(k) != "TIME STEP"}
    if len(names) != 37 or len(doc["channels"]) != 38 or channels.keys() != names \
            or len(doc["time"]) != 801 or not 8. <= doc["time"][-1] <= 8.01:
        raise ValueError("Original full-duration physical history coverage changed")
    for history in channels.values(): series(*history)
    return channels


def audit(paths, jobs):
    if len(paths) != 2 or len(jobs) != 2 or [j.get("level") for j in jobs] != ["coarse", "fine"] \
            or tuple(j.get("target_timestep") for j in jobs) not in PAIRS:
        raise ValueError("Original pinned adjacent AMS target pair required")
    a, b = [load(p, j) for p, j in zip(paths, jobs, strict=True)]
    values = {k: budget(a[k], b[k], .01) for k in sorted(a)}
    return dict(case="AMS/boxbeam", verified=False, full_case_qualified=False, physical_work_certified=False,
        target_timesteps=[j["target_timestep"] for j in jobs], ams_scale=.67, passed_histories=sum(v <= 1. for v in values.values()),
        physical_histories=37, budgets=values, source_jobs=jobs,
        artifact_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope="All37 original physical histories,exact union-knot piecewise-linear RMS,1% relative and1e-8 absolute. AMS enabled with original selection/factor;target timestep refinement only. Source convergence does not qualify the native case.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["jobs", "coarse", "fine", "output"]: p.add_argument(n, type=Path)
    a = p.parse_args();result = audit([a.coarse, a.fine], json.loads(a.jobs.read_text())["runs"])
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['passed_histories']}/37 original BOXBEAM source histories converge;no native qualification")
