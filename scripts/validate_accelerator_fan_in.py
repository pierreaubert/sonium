"""Validate the immutable CUDA/native-x86 QA shard fan-in."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tomllib

from qa_result_policy import validate_result


EXPECTED_LANES = {
    "nvidia-cuda": "cuda",
    "native-x86_64": "cpu-native-x86_64",
}
PLATFORM_EVIDENCE = {
    "avx512": ("target/sonium-avx512-evidence/provenance.json", "native-x86_64-avx512", "x86_64"),
    "windows": ("target/sonium-windows-x86-evidence/provenance.json", "portable-x86_64-windows", "x86_64"),
}
PLACEHOLDER_VALUES = {"", "unknown", "unavailable", "unspecified", "n/a"}


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: pathlib.Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def validate_checksum_inventory(manifest_path: pathlib.Path, lane: pathlib.Path) -> list[str]:
    """Verify every immutable shard file against its published checksum list."""
    checksum_path = lane / "checksums.sha256"
    errors: list[str] = []
    try:
        if checksum_path.is_symlink():
            return [f"{lane.name}: checksum inventory is a symbolic link"]
        lines = checksum_path.read_text().splitlines()
    except (OSError, ValueError) as error:
        return [f"{lane.name}: cannot read checksum inventory: {error}"]
    declared: dict[str, str] = {}
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"{lane.name}: malformed checksum line {line_number}")
            continue
        digest, name = parts[0], parts[1]
        path = pathlib.PurePosixPath(name)
        if (
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or not name
            or "\\" in name
            or ":" in name
            or path.is_absolute()
            or any(part in {".", ".."} for part in path.parts)
        ):
            errors.append(f"{lane.name}: unsafe or invalid checksum entry {name!r}")
            continue
        if name in declared:
            errors.append(f"{lane.name}: duplicate checksum entry {name!r}")
        declared[name] = digest

    expected: dict[str, pathlib.Path] = {
        "validation-manifest.toml": manifest_path
    }
    for path in lane.rglob("*"):
        if path.is_symlink():
            errors.append(f"{lane.name}: symbolic link in shard: {path.relative_to(lane)}")
            continue
        if path.is_file() and path.name != "checksums.sha256":
            expected[str(path.relative_to(lane).as_posix())] = path
    if set(declared) != set(expected):
        missing = sorted(set(expected) - set(declared))
        extra = sorted(set(declared) - set(expected))
        if missing:
            errors.append(f"{lane.name}: checksum inventory is missing {missing}")
        if extra:
            errors.append(f"{lane.name}: checksum inventory has undeclared files {extra}")
    for name, path in expected.items():
        digest = declared.get(name)
        if digest is None:
            continue
        if not path.is_file():
            errors.append(f"{lane.name}: checksum target is missing {name!r}")
            continue
        if sha256(path) != digest:
            errors.append(f"{lane.name}: stale checksum for {name!r}")
    return errors


def validate_shard_environment(shard: dict, hardware: str) -> list[str]:
    environment = shard.get("environment")
    if not isinstance(environment, dict):
        return [f"{hardware}: shard environment is missing"]
    if hardware == "nvidia-cuda":
        required = (
            "device",
            "driver",
            "toolkit",
            "peak_flops",
            "memory_bandwidth",
            "os",
            "compiler",
        )
    else:
        required = (
            "cpu_model",
            "microcode",
            "os",
            "compiler",
            "target_features",
            "runtime_dispatch",
            "thread_policy",
            "affinity_policy",
            "numa_policy",
            "deterministic_mode",
        )
    return [
        f"{hardware}: shard environment {name!r} is missing"
        for name in required
        if not isinstance(environment.get(name), str)
        or environment[name].strip().lower() in PLACEHOLDER_VALUES
    ]


def validate_platform_evidence(
    root: pathlib.Path, label: str, path: str, hardware: str, target_arch: str,
    *, expected_revision: str | None = None,
) -> list[str]:
    try:
        source = root / path
        if source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
            return [f"{label}: platform provenance escapes its evidence directory"]
        evidence = load_json(source)
    except (OSError, RuntimeError, ValueError) as error:
        return [f"{label}: {error}"]
    errors = []
    if evidence.get("schema") != "sonium-qa-platform-evidence/v1":
        errors.append(f"{label}: unsupported platform evidence schema")
    if evidence.get("hardware") != hardware:
        errors.append(f"{label}: platform hardware identity mismatch")
    if evidence.get("target_arch") != target_arch:
        errors.append(f"{label}: platform target architecture mismatch")
    if expected_revision is not None and evidence.get("git_sha") != expected_revision:
        errors.append(f"{label}: platform revision mismatch")
    required = (
        "cpu_model",
        "microcode",
        "os",
        "compiler",
        "target_features",
        "runtime_dispatch",
        "thread_policy",
        "affinity_policy",
        "numa_policy",
        "deterministic_mode",
    )
    for name in required:
        value = evidence.get(name)
        if not isinstance(value, str) or value.strip().lower() in PLACEHOLDER_VALUES:
            errors.append(f"{label}: platform evidence {name!r} is missing")
    return errors


def validate_lane(
    root: pathlib.Path,
    manifest: dict,
    hardware: str,
    expected_backend: str,
    *,
    lane: pathlib.Path | None = None,
    manifest_path: pathlib.Path | None = None,
    expected_revision: str | None = None,
) -> list[str]:
    if lane is None:
        lane = root / "target" / "sonium-qa-accelerators" / hardware
        if not lane.resolve().is_relative_to(root.resolve()):
            return [f"{hardware}: shard directory escapes checkout"]
    manifest_path = manifest_path or root / "crates" / "sonium-qa" / "validation-manifest.toml"
    errors: list[str] = []
    try:
        source = lane / "accelerator-evidence.json"
        if lane.is_symlink() or source.is_symlink():
            return [f"{hardware}: shard evidence is a symbolic link"]
        shard = load_json(source)
    except ValueError as error:
        return [str(error)]
    cases = [
        case
        for case in manifest.get("case", [])
        if case.get("tier") == "accelerator-gate"
        and case.get("required_hardware") == hardware
    ]
    expected_ids = [case["id"] for case in cases]
    if not expected_ids:
        errors.append(f"{hardware}: no required cases declared")
    if shard.get("schema") != "sonium-qa-accelerator-evidence/v1":
        errors.append(f"{hardware}: unsupported shard schema")
    if shard.get("hardware") != hardware:
        errors.append(f"{hardware}: shard hardware identity mismatch")
    if shard.get("required_backend") != expected_backend:
        errors.append(f"{hardware}: shard backend identity mismatch")
    if shard.get("required_case_ids") != expected_ids:
        errors.append(f"{hardware}: shard case coverage does not match manifest")
    if shard.get("manifest_sha256") != sha256(manifest_path):
        errors.append(f"{hardware}: shard manifest checksum is stale")
    errors.extend(validate_shard_environment(shard, hardware))
    if not isinstance(shard.get("failures"), list):
        errors.append(f"{hardware}: shard failure list is missing")
    elif shard["failures"]:
        errors.append(f"{hardware}: shard reports failures")
    errors.extend(validate_checksum_inventory(manifest_path, lane))

    results = shard.get("cases")
    if not isinstance(results, list) or any(not isinstance(item, dict) for item in results) or [item.get("case_id") for item in results] != expected_ids:
        errors.append(f"{hardware}: shard result rows do not cover cases exactly once")
        results = []
    counts = shard.get("coverage")
    if not isinstance(counts, dict):
        errors.append(f"{hardware}: shard coverage is missing")
    else:
        valid_counts = not any(
            not isinstance(counts.get(name), int) or counts.get(name, -1) < 0
            for name in ("executed", "passed", "failed", "unsupported")
        )
        if not valid_counts:
            errors.append(f"{hardware}: shard coverage contains invalid counts")
        elif counts["executed"] < len(cases) or counts["passed"] < len(cases):
            errors.append(f"{hardware}: shard did not execute and pass every case")
        if counts.get("failed") != 0 or counts.get("unsupported") != 0:
            errors.append(f"{hardware}: shard has failed or unsupported coverage")

    observed_counts = {name: 0 for name in ("executed", "passed", "failed", "unsupported")}
    for result in results:
        runtime = result.get("runtime")
        runtime_counts = runtime.get("counts") if isinstance(runtime, dict) else None
        if isinstance(runtime_counts, dict):
            for name in observed_counts:
                if isinstance(runtime_counts.get(name), int):
                    observed_counts[name] += runtime_counts[name]
    if isinstance(counts, dict) and any(counts.get(name) != observed_counts[name] for name in observed_counts):
        errors.append(f"{hardware}: shard coverage does not match result runtime counts")

    for case, result in zip(cases, results):
        if expected_revision is not None and result.get("git_sha") != expected_revision:
            errors.append(f"{hardware}/{case['id']}: shard result revision mismatch")
        if hardware == "native-x86_64":
            environment = result.get("environment")
            machine = environment.get("runner_machine") if isinstance(environment, dict) else None
            if not isinstance(machine, str) or machine.casefold() not in {"x86_64", "amd64"}:
                errors.append(f"{hardware}/{case['id']}: shard result runner architecture mismatch")
        case_file = lane / "cases" / f"{case['id']}.json"
        try:
            if case_file.is_symlink() or load_json(case_file) != result:
                errors.append(f"{hardware}/{case['id']}: archived case differs from shard result")
        except ValueError as error:
            errors.append(str(error))
        errors.extend(
            f"{hardware}/{case['id']}: {message}"
            for message in validate_result(
                case,
                result,
                artifact_root=lane / "artifacts",
            )
        )
    return errors


def main(root: pathlib.Path) -> int:
    manifest_path = root / "crates" / "sonium-qa" / "validation-manifest.toml"
    try:
        manifest = tomllib.loads(manifest_path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        print(f"cannot read validation manifest: {error}", file=sys.stderr)
        return 1
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True,
    )
    if revision.returncode:
        print("cannot resolve the release checkout revision", file=sys.stderr)
        return 1
    expected_revision = revision.stdout.strip()
    errors = []
    for hardware, backend in EXPECTED_LANES.items():
        errors.extend(validate_lane(root, manifest, hardware, backend, expected_revision=expected_revision))
    for label, (path, hardware, target_arch) in PLATFORM_EVIDENCE.items():
        errors.extend(validate_platform_evidence(
            root, label, path, hardware, target_arch, expected_revision=expected_revision,
        ))
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("SUCCESS: accelerator shard fan-in covers CUDA and native-x86 evidence")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    raise SystemExit(main(pathlib.Path.cwd()))
