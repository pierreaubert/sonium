#!/usr/bin/env python3
"""Verify or restore the external Sonium QA corpus described by qa-data.sha256."""

import argparse
import hashlib
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "crates/sonium-qa/qa-data.sha256"
QA = ROOT / "crates/sonium-qa"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def entries():
    for line in MANIFEST.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        expected, relative = line.split("  ", 1)
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe manifest path: {relative}")
        yield expected, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "hydrate"))
    parser.add_argument("--source", type=Path, help="external corpus root for hydrate")
    args = parser.parse_args()
    if args.command == "hydrate" and not args.source:
        parser.error("hydrate requires --source")
    source = args.source
    failures = []
    checked = 0
    for expected, relative in entries():
        target = QA / relative
        if args.command == "hydrate" and not target.exists():
            candidate = source / relative
            if not candidate.is_file() or digest(candidate) != expected:
                failures.append(str(relative))
                continue
            # The corpus directory link may point into a fresh sibling checkout.
            target.parent.resolve().mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, target)
        if not target.is_file() or digest(target) != expected:
            failures.append(str(relative))
        checked += 1
    if failures:
        print(f"{len(failures)} missing or corrupt QA files (first 10):", file=sys.stderr)
        print("\n".join(failures[:10]), file=sys.stderr)
        return 1
    print(f"Verified {checked} QA corpus files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
