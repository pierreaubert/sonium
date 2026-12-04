"""Resolve workspace validation commands from their owning Cargo manifests."""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]
QA = "sonium-qa"


def targets() -> dict[str, dict]:
    registry = {}
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]
    for member in workspace["members"]:
        directory = ROOT / member
        manifest = tomllib.loads((directory / "Cargo.toml").read_text())
        package = manifest["package"]["name"]
        unit_groups = manifest["package"].get("metadata", {}).get("qa-unit-tests", {})
        for kind in ("bin", "example"):
            for target in manifest.get(kind, []):
                if kind == "bin" and package != QA:
                    continue
                if kind == "example" and not target.get("path", "").startswith("tests/qa/"):
                    continue
                name = target["name"]
                if name in registry:
                    raise ValueError(f"duplicate QA target {name}")
                unit = next((key for key, names in unit_groups.items() if name in names), None)
                if kind == "bin" and target.get("test", True):
                    unit = "core"
                registry[name] = dict(target, package=package, kind=kind, directory=directory, unit=unit)
    return registry


def cargo_args(target: dict, features=()) -> list[str]:
    selected = set(target.get("required-features", ())) | set(features)
    if target["kind"] == "example":
        selected -= {"legacy-sims", "sim-propellers", "meshlang-wasm"}
        if "qa-binaries" not in target.get("required-features", ()):
            selected.discard("qa-binaries")
    args = ["-p", target["package"], "--" + target["kind"], target["name"]]
    if selected:
        args += ["--features", ",".join(sorted(selected))]
    return args


def executable(target: dict, directory: Path) -> Path:
    if target["kind"] == "example":
        directory /= "examples"
    return directory / (target["name"] + (".exe" if os.name == "nt" else ""))


def binary_unit_tests(registry, cargo, legacy):
    groups = defaultdict(list)
    for target in registry.values():
        if target["unit"] == "core" or (legacy and target["unit"] == "legacy"):
            features = tuple(target.get("required-features", ()))
            groups[target["package"], features].append(target)
    for (package, features), batch in sorted(groups.items()):
        cmd = [cargo, "test", "-p", package]
        if features:
            cmd += ["--features", ",".join(features)]
        for target in batch:
            cmd += ["--" + target["kind"], target["name"]]
        subprocess.run(cmd + ["--", "--skip", "validation_gate"], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "build", "check", "test", "path", "list", "unit-tests"])
    parser.add_argument("target", nargs="?")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--features", default="")
    parser.add_argument("--release", action="store_true")
    args, tail = parser.parse_known_args()
    registry = targets()
    if args.action == "unit-tests":
        binary_unit_tests(registry, args.cargo, args.legacy)
        return
    if args.action == "list":
        for name, target in sorted(registry.items()):
            if not args.target or target["package"] == "sonium-" + args.target or name.startswith("qa-" + args.target + "-"):
                print(name)
        return
    if args.target not in registry:
        parser.error(f"unknown QA target {args.target!r}")
    target = registry[args.target]
    if args.action == "path":
        directory = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
        print(executable(target, directory / ("release" if args.release else "debug")))
        return
    command = [args.cargo, args.action, *cargo_args(target, args.features.replace(",", " ").split())]
    if args.release:
        command.append("--release")
    os.chdir(ROOT)
    os.execvp(command[0], command + tail)


if __name__ == "__main__":
    main()
