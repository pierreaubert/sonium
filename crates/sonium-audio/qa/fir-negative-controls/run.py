#!/usr/bin/env python3
"""Prove the prepared FIR contract catches two historical AVX2 defects."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[4]
REGISTRY = Path(__file__).with_name("registry.json")
FIR = Path("crates/sonium-audio/src/fir.rs")
TEST = "prepared_fir_and_filtfilt_contracts"
BEHAVIOR_ASSERTION = "assertion failed: (actual.to_f64().unwrap() - expected).abs() < tolerance"


def run(command, **kwargs):
    return subprocess.run(command, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="x86_64 Rust target (e.g. for macOS Rosetta)")
    parser.add_argument("--target-dir", help="optional isolated Cargo build cache")
    args = parser.parse_args()
    if not ((args.target and args.target.startswith("x86_64-")) or
            (not args.target and platform.machine() in ("x86_64", "AMD64"))):
        parser.error("requires an x86_64 execution target with AVX2 and FMA")
    env = os.environ.copy()
    command = ["cargo", "test", "-p", "sonium-audio", "--test", "iir_fir_prepared_processing"]
    if args.target:
        command.extend(["--target", args.target])
    command.extend(["--", "--exact", TEST])
    scratch = ROOT / "target"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fir-negative-", dir=scratch) as directory:
        temp = Path(directory)
        for name in ("Cargo.toml", "Cargo.lock"):
            shutil.copy2(ROOT / name, temp / name)
        for name in (".cargo", "rust-toolchain.toml"):
            if (ROOT / name).exists():
                (temp / name).symlink_to(ROOT / name)
        crates = temp / "crates"
        crates.mkdir()
        for crate in (ROOT / "crates").iterdir():
            if crate.name == "sonium-audio":
                shutil.copytree(crate, crates / crate.name, ignore=shutil.ignore_patterns("target"))
            else:
                (crates / crate.name).symlink_to(crate)
        source = temp / FIR
        original = source.read_bytes()
        env["CARGO_TARGET_DIR"] = str(Path(args.target_dir).resolve() if args.target_dir else temp / "target")

        def test():
            return subprocess.run(command, cwd=temp, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)

        print("running baseline in isolated checkout", flush=True)
        baseline = test()
        if baseline.returncode != 0 or f"test {TEST} ... ok" not in baseline.stdout:
            raise RuntimeError(f"baseline failed or did not execute:\n{baseline.stdout}")
        print("baseline: passed", flush=True)
        signature = b"unsafe fn process_block_symmetric_f64_avx2(&mut self, samples: &mut [T]) {"
        if original.count(signature) != 1:
            raise RuntimeError("cannot locate AVX2 kernel for execution probe")
        source.write_bytes(original.replace(signature, signature + b'\n        panic!("AVX2_KERNEL_REACHED");'))
        probe = test()
        if (probe.returncode == 0 or f"test {TEST} ... FAILED" not in probe.stdout
                or "AVX2_KERNEL_REACHED" not in probe.stdout):
            raise RuntimeError(f"owning test did not execute AVX2 kernel:\n{probe.stdout}")
        print("AVX2 kernel execution: confirmed", flush=True)
        for mutant in json.loads(REGISTRY.read_text()):
            source.write_bytes(original)
            run(["patch", "-R", "-p1", "-i", str(REGISTRY.parent / mutant["patch"])], cwd=temp)
            result = test()
            if (result.returncode == 0 or f"test {TEST} ... FAILED" not in result.stdout
                    or BEHAVIOR_ASSERTION not in result.stdout):
                raise RuntimeError(f"{mutant['fix']}: expected behavior failure, got:\n{result.stdout}")
            print(f"{mutant['fix']}: detected by {TEST}", flush=True)
        source.write_bytes(original)


if __name__ == "__main__":
    main()
