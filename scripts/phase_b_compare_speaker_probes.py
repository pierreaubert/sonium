#!/usr/bin/env python3
"""Validate matched CPU/CUDA product-speaker operator probe artifacts."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    return data, hashlib.sha256(raw).hexdigest()


def pressure_values(data: dict) -> list[complex]:
    expected = data["frequency_count"] * data["receivers"]
    values = data["receiver_pressure"]
    if len(values) != expected:
        raise ValueError(f"receiver pressure length {len(values)} differs from {expected}")
    if any(len(value) != 2 for value in values):
        raise ValueError("receiver pressures must be [real, imaginary] pairs")
    result = [complex(real, imaginary) for real, imaginary in values]
    if not all(math.isfinite(value.real) and math.isfinite(value.imag) for value in result):
        raise ValueError("receiver pressures contain non-finite values")
    return result


def compare(cpu: dict, cuda: dict) -> dict:
    for label, data, backend in (("CPU", cpu, "cpu"), ("CUDA", cuda, "cuda")):
        if data.get("kind") != "phase_b_speaker_operator_probe":
            raise ValueError(f"{label} artifact is not a product speaker operator probe")
        if data.get("diagnostic_only") is not True or data.get("worktree_clean") is not True:
            raise ValueError(f"{label} artifact must be a clean diagnostic probe")
        provenance = data.get("provenance", {})
        if provenance.get("backend") != backend:
            raise ValueError(f"{label} artifact has unexpected backend")
        if provenance.get("residual_gate", {}).get("status") != "passed":
            raise ValueError(f"{label} residual gate did not pass")
    for field in (
        "worktree_revision",
        "mesh_panels",
        "frequency_count",
        "frequencies_hz",
        "receivers",
        "hmatrix_aca_tolerance",
    ):
        if cpu.get(field) != cuda.get(field):
            raise ValueError(f"CPU/CUDA {field} differs")
    if cpu.get("speaker_cuda_hmatrix") is not False or cuda.get("speaker_cuda_hmatrix") is not True:
        raise ValueError("speaker CUDA selection differs from expected arms")
    cpu_pressure = pressure_values(cpu)
    cuda_pressure = pressure_values(cuda)
    scale = max(map(abs, cpu_pressure))
    errors = [
        abs(actual - reference) / max(abs(reference), scale * 1e-6, 1e-30)
        for reference, actual in zip(cpu_pressure, cuda_pressure)
    ]
    per_frequency = [
        max(errors[index : index + cpu["receivers"]])
        for index in range(0, len(errors), cpu["receivers"])
    ]
    return {
        "schema_version": 1,
        "kind": "phase_b_product_speaker_cuda_parity",
        "worktree_revision": cpu["worktree_revision"],
        "mesh_panels": cpu["mesh_panels"],
        "frequencies_hz": cpu["frequencies_hz"],
        "receivers": cpu["receivers"],
        "hmatrix_aca_tolerance": cpu["hmatrix_aca_tolerance"],
        "max_relative_receiver_error": max(errors),
        "max_relative_receiver_error_by_frequency": per_frequency,
        "receiver_error_limit": 1e-6,
        "matched_product_probe_passed": max(errors) <= 1e-6,
        "cpu_sweep_seconds": cpu["sweep_seconds"],
        "cuda_sweep_seconds": cuda["sweep_seconds"],
        "cuda_cpu_wall_ratio": cuda["sweep_seconds"] / cpu["sweep_seconds"],
        "cpu_setup_share": cpu["setup_build_share_lower_bound"],
        "cuda_setup_share": cuda["setup_build_share_lower_bound"],
        "cpu_peak_rss_kib": cpu["process_peak_rss_kib"],
        "cuda_peak_rss_kib": cuda["process_peak_rss_kib"],
        "cuda_transfers": cuda["cuda_transfers"],
        "cuda_memory": cuda["cuda_memory"],
        "single_pair_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("cuda", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cpu, cpu_hash = load(args.cpu)
    cuda, cuda_hash = load(args.cuda)
    report = compare(cpu, cuda)
    report["cpu_artifact_sha256"] = cpu_hash
    report["cuda_artifact_sha256"] = cuda_hash
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"receiver error {report['max_relative_receiver_error']:.3e}; matched probe passed={report['matched_product_probe_passed']}")
    return 0 if report["matched_product_probe_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
