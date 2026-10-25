#!/usr/bin/env python3
"""Capture reproducibility metadata without collecting credentials."""
import hashlib
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]

def command(args):
    try:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
        return {"command": args, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": args, "returncode": None, "error": str(error)}

commands = [
    ["git", "rev-parse", "HEAD"], ["git", "status", "--short"],
    ["rustc", "-Vv"], ["cargo", "-V"], ["lscpu"], ["numactl", "--show"],
    ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total", "--format=csv"],
    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"],
    ["nvcc", "--version"], ["nsys", "--version"], ["ncu", "--version"],
    ["compute-sanitizer", "--version"],
]
output = {"commands": [command(args) for args in commands]}
diff = subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=ROOT, capture_output=True, check=True)
output["dirty_diff_sha256"] = hashlib.sha256(diff.stdout).hexdigest()
output["environment"] = {key: os.environ.get(key) for key in [
    "RUSTFLAGS", "CARGO_PROFILE_RELEASE_LTO", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS",
    "RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES", "SONIUM_L2_BUDGET_BYTES",
]}
output["source_sha256"] = {
    str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [ROOT / "Cargo.lock", ROOT / "perf/cuda2/p0-harness/src/main.rs",
                 ROOT / "crates/sonium-compute/src/pcg.rs", ROOT / "crates/sonium-compute/src/gmres.rs"]
}
print(json.dumps(output, indent=2))
