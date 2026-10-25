#!/usr/bin/env python3
"""Run explicit B3 native cases; timings refuse unrelated compute processes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--binary", type=Path, required=True)
parser.add_argument("--timing", action="store_true")
parser.add_argument("--case", action="append", default=[])
args = parser.parse_args()
binary = args.binary.resolve()
if not binary.is_file():
    parser.error("build cuda2_b3_mlfmm with cuda first")
SOURCES = [ROOT / path for path in [
    "crates/sonium-bem/examples/cuda2_b3_mlfmm.rs",
    "crates/sonium-bem/src/core/assembly/mlfmm.rs",
    "crates/sonium-bem/src/core/assembly/mlfmm_cuda.rs",
    "crates/sonium-bem/src/core/integration/singular.rs",
    "crates/sonium-compute/src/cuda/mlfmm.rs",
    "crates/sonium-compute/src/cuda/mlfmm_batched.rs",
    "crates/sonium-compute/src/cuda/kernels/mlfmm_batched.cu",
    "Cargo.lock",
]]
if binary.stat().st_mtime_ns < max(p.stat().st_mtime_ns for p in SOURCES):
    parser.error("binary is older than B3 sources; rebuild before collecting evidence")
CASES = {
    "sphere320-scalar": ["2", "10", "sphere", "8", "cuda", "1"],
    "sphere1280-scalar": ["3", "10", "sphere", "16", "cuda", "1"],
    "sphere1280-block4": ["3", "10", "sphere", "16", "block", "4"],
    "sphere1280-block16": ["3", "10", "sphere", "16", "block", "16"],
    "sphere1280-block64": ["3", "10", "sphere", "16", "block", "64"],
    "ellipsoid320-scalar": ["2", "10", "ellipsoid", "8", "cuda", "1"],
    "separated640-scalar": ["2", "10", "separated", "16", "cuda", "1"],
    "lowk1280-scalar": ["3", "1", "sphere", "4", "cuda", "1"],
}
selected = args.case or list(CASES)
unknown = set(selected) - CASES.keys()
if unknown:
    parser.error(f"unknown cases: {sorted(unknown)}")
env = dict(os.environ, TMPDIR=str(Path.home() / "tmp/cuda2-bem"),
           TMP=str(Path.home() / "tmp/cuda2-bem"), TEMP=str(Path.home() / "tmp/cuda2-bem"),
           SONIUM_REQUIRE_CUDA="1", RAYON_NUM_THREADS="4",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
lock = Path.home() / "tmp/sonium-cuda2-gpu.lock"
manifest = {
    "binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
    "worktree_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--", *[str(p.relative_to(ROOT)) for p in SOURCES]], cwd=ROOT)).hexdigest(),
    "timing_requested": args.timing, "gpu_lock": str(lock), "rows": [],
}
manifest_path = HERE / ("b3-timing-runs.json" if args.timing else "b3-probe-runs.json")


def compute_processes():
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return [line.strip() for line in p.stdout.splitlines() if line.strip()]


for name in selected:
    case = CASES[name].copy()
    if not args.timing:
        case[4] = "probe"
    prefix = "b3-timing-" if args.timing else "b3-probe-"
    artifact = HERE / f"{prefix}{name}.json"
    log = HERE / "logs" / f"{prefix}{name}.log"
    row = {"case": name, "command": [str(binary), *case], "artifact": artifact.name,
           "native_required": True, "timing_scope": "three interleaved rounds x10 pairs and stage diagnostics"}
    with lock.open("a+") as shared:
        fcntl.flock(shared, fcntl.LOCK_EX)
        before = compute_processes()
        utilization = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
        row["gpu_utilization_before"] = utilization
        row["external_processes_before"] = before
        if args.timing and (before or any(float(x.strip()) > 5 for x in utilization.splitlines())):
            row.update(state="deferred", reason="unrelated GPU compute process; no timing performed")
        else:
            start = time.monotonic()
            with artifact.open("w") as output, log.open("w") as stderr:
                p = subprocess.Popen(["taskset", "-c", "16-19", str(binary), *case],
                                     env=env, cwd=ROOT, stdout=output, stderr=stderr)
                contamination = set()
                while p.poll() is None:
                    # Ignore the known harness process. Other compute contexts are
                    # evidence of contamination even if they ignore our lock.
                    for process in compute_processes():
                        pid = process.split(",", 1)[0].strip()
                        if pid != str(p.pid):
                            contamination.add(process)
                    time.sleep(1)
                rc = p.returncode
            row.update(exit_code=rc, elapsed_seconds=time.monotonic() - start,
                       external_processes_during=sorted(contamination),
                       state="complete" if rc == 0 else "failed")
            row["controlled"] = bool(args.timing and not contamination and not before)
            if artifact.is_file():
                row["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest["rows"].append(row)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(name, row["state"], flush=True)
    if row["state"] == "failed":
        raise SystemExit(row["exit_code"])
