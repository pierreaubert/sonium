#!/usr/bin/env python3
"""Run B6 native artifacts under shared locks and an unrelated-GPU guard."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def gpu_processes():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        values = [value.strip() for value in line.split(",")]
        if values:
            rows.append({"pid": int(values[0]), "process": values[1], "memory_mib": values[2]})
    return rows


def run_guarded(command, output, env, allow_occupied=False):
    occupied = gpu_processes()
    if occupied and not allow_occupied:
        raise RuntimeError(f"unrelated GPU workload before run: {occupied}")
    started = time.monotonic()
    contamination = list(occupied)
    with output.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, env=env)
        try:
            while process.poll() is None:
                foreign = [row for row in gpu_processes() if row["pid"] != process.pid]
                contamination.extend(foreign)
                time.sleep(0.5)
            status = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
    metadata = {"command": command, "output": str(output), "seconds": time.monotonic()-started,
                "source_commit": subprocess.run(["git","rev-parse","HEAD"],check=True,capture_output=True,text=True).stdout.strip(),
                "tracked_source_changes": subprocess.run(["git","status","--porcelain","--untracked-files=no"],check=True,capture_output=True,text=True).stdout.strip(),
                "executable_sha256": hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),
                "threads": {key:env.get(key) for key in ["RAYON_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"]},
                "exit": status, "unrelated_gpu_processes": contamination,
                "timing_admissible": status == 0 and not contamination and not allow_occupied}
    output.with_suffix(output.suffix+".guard.json").write_text(json.dumps(metadata, indent=2)+"\n")
    if status or (contamination and not allow_occupied):
        raise RuntimeError(metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, default=Path.home()/"tmp/cuda2-bem/b6-target/debug/examples")
    parser.add_argument("--output", type=Path, default=Path("perf/cuda2-bem"))
    parser.add_argument("--receivers", type=int, default=4096)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--spheres", action="store_true")
    parser.add_argument("--correctness-under-load", action="store_true")
    args = parser.parse_args()
    diagnostic = "-diagnostic" if args.correctness_under_load else ""
    if args.correctness_under_load:
        args.smoke = True
    temporary = Path.home()/"tmp/cuda2-bem"
    temporary.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(temporary), TMP=str(temporary), TEMP=str(temporary), SONIUM_REQUIRE_CUDA="1")
    for variable in ["RAYON_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"]:
        env.setdefault(variable,"1")
    def locked(command, output):
        # A full 3x10 interleaved case is indivisible, but release both locks
        # between independent cases so other agents can advance.
        with (Path.home()/"tmp/sonium-cuda2-cpu.lock").open("a") as cpu, (Path.home()/"tmp/sonium-cuda2-gpu.lock").open("a") as gpu:
            fcntl.flock(cpu, fcntl.LOCK_EX)
            fcntl.flock(gpu, fcntl.LOCK_EX)
            run_guarded(command, output, env, args.correctness_under_load)
    if args.spheres:
        for boundary in ["rigid", "soft", "impedance"]:
            locked([str(args.target/"cuda2_b6_sphere_fields"), boundary, "3"],
                   args.output/f"b6-sphere-{boundary}{diagnostic}.json")
    else:
        for geometry in ["sphere", "enclosure"]:
            for mode in ["far", "mixed"]:
                command = [str(args.target/"cuda2_b6_receiver_workflow"), geometry, str(args.receivers), mode]
                if args.smoke:
                    command.append("smoke")
                locked(command, args.output/f"b6-workflow-{geometry}-{mode}-{args.receivers}{diagnostic}.json")


if __name__ == "__main__":
    main()
