#!/usr/bin/env python3
"""Parallel OpenCourant & miniqa QA runner with combined accuracy + performance reporting.

Builds all selected release targets once (avoiding Cargo lock contention and
separating compile time from runtime), executes them in parallel, parses
QA_RESULT accuracy metrics alongside wall-clock / ns-per-dof-cycle timing,
and writes per-leg logs plus summary.md and summary.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qa_targets  # noqa: E402

C3_LIVE_BINS: tuple[str, ...] = tuple(
    f"qa-fem-opencourant-{suffix}"
    for suffix in (
        "plasticity-thick-cylinder",
        "cantilever",
        "hertz-sphere",
        "beam-3d-cantilever",
        "beam-torsion",
        "shell-scordelis-lo",
        "shell-clamped-plate",
        "taylor-bar",
        "rail-crush",
        "bending-3pt",
        "necking-bar",
        "beam-curved-arch",
        "beam-warping",
        "shell-twisted-beam",
        "shell-oht-elastic",
    )
)

C3_ENGINE_FREE_BINS: tuple[str, ...] = (
    "qa-fem-explicit-taylor-plastic",
    "qa-fem-shell-explicit",
    "qa-fem-foam-native",
    "qa-fem-rupture-native",
    "qa-fem-sph",
    "qa-fem-ale",
)

MINIQA_REPLAY_BINS: tuple[str, ...] = (
    "qa-fem-crash-laws",
    "qa-fem-crash-shells",
    "qa-fem-axisym",
    "qa-rad-submodel",
    "qa-fem-caa",
    "qa-fem-airbag",
)

SONIUM_WALL_RE = re.compile(
    r"sonium:\s+wall\s+([0-9.eE+-]+)s,\s+cycles\s+(\d+),\s+dof\s+(\d+)"
)


def load_manifest() -> dict[str, dict[str, Any]]:
    manifest = tomllib.loads(
        (ROOT / "crates/sonium-qa/validation-manifest.toml").read_text()
    )
    by_bin: dict[str, dict[str, Any]] = {}
    for case in manifest.get("case", []):
        bin_name = case["bin"]
        # Prefer the first/primary entry if a binary has multiple manifest rows
        by_bin.setdefault(bin_name, case)
    return by_bin


def load_miniqa_case_map(registry: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Map target binary name -> list of {case, coverage} from miniqa-coverage.json."""
    cov_path = ROOT / "crates/sonium-qa/miniqa-coverage.json"
    if not cov_path.exists():
        return {}
    cov = json.loads(cov_path.read_text())
    qa_dir = ROOT / "crates/sonium-qa"

    # Build resolved-path -> target_name index
    path_to_bin: dict[Path, str] = {}
    for name, target in registry.items():
        rel_path = target.get("path")
        if rel_path:
            resolved = (target["directory"] / rel_path).resolve()
            path_to_bin[resolved] = name

    bin_to_cases: dict[str, list[dict[str, str]]] = defaultdict(list)
    for entry in cov.get("cases", []):
        rev = entry.get("reviewed_entry") or ""
        if not rev:
            continue
        resolved = (qa_dir / rev).resolve()
        bin_name = path_to_bin.get(resolved)
        if bin_name:
            bin_to_cases[bin_name].append(
                {
                    "case": entry["case"],
                    "coverage": entry.get("native_coverage", ""),
                }
            )
    return dict(bin_to_cases)


def select_targets(
    suite: str,
    include_expensive: bool,
    include_replay: bool,
    filter_substr: str | None,
    max_timeout: int | None,
    manifest_by_bin: dict[str, dict[str, Any]],
    registry: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    c3_set = set(C3_LIVE_BINS)
    miniqa_fast: list[str] = []
    miniqa_expensive: list[str] = []
    for bin_name, case in sorted(manifest_by_bin.items()):
        if not bin_name.startswith("qa-fem-opencourant-") or bin_name in c3_set:
            continue
        timeout_s = int(case.get("timeout_seconds", 600))
        if case.get("tier") == "expensive" or timeout_s > 120:
            miniqa_expensive.append(bin_name)
        else:
            miniqa_fast.append(bin_name)

    selected_specs: list[tuple[str, str, tuple[str, ...]]] = []

    def add_group(bins: list[str] | tuple[str, ...], group: str, extra_features: tuple[str, ...] = ()) -> None:
        for b in bins:
            if b in registry:
                selected_specs.append((b, group, extra_features))

    if suite in ("c3", "standard", "all"):
        add_group(C3_ENGINE_FREE_BINS, "c3-native")
        add_group(["qa-funct-python"], "funct-python", ("qa-binaries", "funct-python"))
        add_group(C3_LIVE_BINS, "c3-live")

    if suite in ("miniqa", "standard", "all"):
        add_group(miniqa_fast, "miniqa-parity")
        if include_expensive or suite == "all":
            add_group(miniqa_expensive, "miniqa-expensive")
        if include_replay:
            add_group(MINIQA_REPLAY_BINS, "miniqa-replay")

    if suite == "expensive":
        add_group(miniqa_expensive, "miniqa-expensive")

    # Deduplicate preserving order
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for bin_name, group, extra_features in selected_specs:
        if bin_name in seen:
            continue
        seen.add(bin_name)
        case = manifest_by_bin.get(bin_name, {})
        timeout = int(case.get("timeout_seconds", 600))
        if filter_substr and filter_substr.lower() not in bin_name.lower():
            continue
        if max_timeout is not None and timeout > max_timeout:
            continue
        items.append(
            {
                "bin": bin_name,
                "group": group,
                "extra_features": extra_features,
                "timeout_seconds": timeout,
                "tier": case.get("tier", group),
                "case_id": case.get("id", ""),
            }
        )
    return items


def configure_opencourant_env(base_env: dict[str, str], inner_threads: int) -> dict[str, str]:
    env = dict(base_env)
    env.setdefault("TMPDIR", str(ROOT.parent / "tmp"))
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env.setdefault("OMP_NUM_THREADS", str(inner_threads))
    env.setdefault("RAYON_NUM_THREADS", str(inner_threads))

    oc_exec = env.get("OPENCOURANT_EXE") or env.get("RADISS_EXE") or ""
    if oc_exec:
        oc_path = Path(os.path.expanduser(oc_exec))
        exec_dir = oc_path if oc_path.is_dir() else oc_path.parent
        oc_root = exec_dir.parent
        cfg = oc_root / "hm_cfg_files"
        if cfg.is_dir():
            env.setdefault("RAD_CFG_PATH", str(cfg))
        h3d = oc_root / "extlib/h3d/lib/linux64"
        if h3d.is_dir():
            env.setdefault("RAD_H3D_PATH", str(h3d))
        extra_libs = [
            str(p)
            for p in (oc_root / "extlib/hm_reader/linux64", h3d)
            if p.is_dir()
        ]
        if extra_libs:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([existing] if existing else []))
    return env


def build_all(
    items: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    cargo: str,
    env: dict[str, str],
) -> float:
    """Batch-build all selected targets in release mode once; return compile wall_s."""
    groups: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        target = registry[item["bin"]]
        features = set(target.get("required-features", ())) | set(item["extra_features"])
        if target["kind"] == "example":
            features -= {"legacy-sims", "sim-propellers", "meshlang-wasm"}
            if "qa-binaries" not in target.get("required-features", ()):
                features.discard("qa-binaries")
        groups[(target["package"], tuple(sorted(features)))].append(target)

    t0 = time.monotonic()
    for (package, features), batch in sorted(groups.items()):
        cmd = [cargo, "build", "--release", "-p", package]
        if features:
            cmd += ["--features", ",".join(features)]
        for target in batch:
            cmd += ["--" + target["kind"], target["name"]]
        print(
            f"BUILD {package} ({len(batch)} targets"
            + (f", features={','.join(features)}" if features else "")
            + ")...",
            flush=True,
        )
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return time.monotonic() - t0


def parse_qa_result(output: str) -> dict[str, Any] | None:
    last_obj: dict[str, Any] | None = None
    for line in output.splitlines():
        if line.startswith("QA_RESULT:"):
            payload = line[len("QA_RESULT:") :].strip()
            try:
                last_obj = json.loads(payload)
            except json.JSONDecodeError:
                pass
    return last_obj


def summarize_accuracy(qa_result: dict[str, Any] | None) -> dict[str, Any]:
    if not qa_result:
        return {
            "checks_passed": None,
            "checks_total": None,
            "worst_metric_name": None,
            "worst_metric_value": None,
            "worst_metric_kind": None,
        }
    metrics = qa_result.get("metrics") or {}
    thresholds = qa_result.get("thresholds") or {}
    directions = qa_result.get("threshold_directions") or {}

    passed = 0
    total = 0
    for key, limit in thresholds.items():
        if key not in metrics:
            continue
        val = metrics[key]
        if not isinstance(val, (int, float)) or not isinstance(limit, (int, float)):
            continue
        total += 1
        direction = directions.get(key, "maximum")
        if direction == "minimum":
            ok = val >= limit
        else:
            ok = val <= limit
        if ok:
            passed += 1

    # Find worst normalized budget (history_budget* or *_budget*) first
    worst_budget: tuple[float, str] | None = None
    worst_rel_err: tuple[float, str] | None = None
    for key, val in metrics.items():
        if not isinstance(val, (int, float)):
            continue
        kl = key.lower()
        if "budget" in kl:
            if worst_budget is None or val > worst_budget[0]:
                worst_budget = (float(val), key)
        elif "relative_error" in kl or "rel_error" in kl or "rel_rms" in kl:
            if worst_rel_err is None or val > worst_rel_err[0]:
                worst_rel_err = (float(val), key)

    if worst_budget is not None:
        return {
            "checks_passed": passed,
            "checks_total": total,
            "worst_metric_name": worst_budget[1],
            "worst_metric_value": worst_budget[0],
            "worst_metric_kind": "budget",
        }
    if worst_rel_err is not None:
        return {
            "checks_passed": passed,
            "checks_total": total,
            "worst_metric_name": worst_rel_err[1],
            "worst_metric_value": worst_rel_err[0],
            "worst_metric_kind": "rel_err",
        }
    return {
        "checks_passed": passed,
        "checks_total": total,
        "worst_metric_name": None,
        "worst_metric_value": None,
        "worst_metric_kind": None,
    }


def parse_sonium_perf(output: str) -> dict[str, Any]:
    matches = list(SONIUM_WALL_RE.finditer(output))
    if not matches:
        return {}
    # Take the first (primary/full-CFL) native solve line
    wall_s = float(matches[0].group(1))
    cycles = int(matches[0].group(2))
    dof = int(matches[0].group(3))
    ns_per_dof_cycle = (wall_s * 1e9) / (cycles * dof) if cycles > 0 and dof > 0 else None
    return {
        "sonium_wall_s": wall_s,
        "cycles": cycles,
        "dof": dof,
        "ns_per_dof_cycle": ns_per_dof_cycle,
    }


def resolve_opencourant_pair(env: dict[str, str]) -> tuple[Path, Path] | None:
    oc_exec = env.get("OPENCOURANT_EXE") or env.get("RADISS_EXE") or ""
    if not oc_exec:
        default_engine = Path.home() / "src_3rdparties/OpenCourant/exec/engine_linux64_gf"
        if default_engine.is_file():
            oc_exec = str(default_engine)
        else:
            return None
    oc_path = Path(os.path.expanduser(oc_exec))
    exec_dir = oc_path if oc_path.is_dir() else oc_path.parent
    starter = exec_dir / "starter_linux64_gf"
    engine = exec_dir / "engine_linux64_gf"
    if starter.is_file() and engine.is_file():
        return (starter, engine)
    return None


def resolve_miniqa_root(env: dict[str, str]) -> Path | None:
    val = env.get("OPENCOURANT_MINIQA")
    if val:
        p = Path(os.path.expanduser(val))
        return p if p.is_dir() else None
    default = Path.home() / "src_3rdparties/OpenCourant/OpenCourant/qa-tests/miniqa"
    return default if default.is_dir() else None


def time_opencourant_miniqa_case(
    case: str,
    miniqa_root: Path,
    starter: Path,
    engine: Path,
    env: dict[str, str],
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run OpenCourant starter+engine on a single original miniqa deck and return engine wall_s."""
    import shutil
    import tempfile

    data_dir = miniqa_root / case / "data"
    if not data_dir.is_dir():
        return {}
    oc_env = dict(env)
    oc_env["OMP_NUM_THREADS"] = "1"
    try:
        with tempfile.TemporaryDirectory(prefix="oc-1for1-", dir=oc_env.get("TMPDIR")) as td:
            td_path = Path(td)
            for f in data_dir.iterdir():
                if f.is_file():
                    shutil.copy2(f, td_path / f.name)
            s_decks = sorted(td_path.glob("*_0000.rad"))
            if not s_decks:
                return {}
            r_s = subprocess.run(
                [str(starter), "-i", s_decks[0].name, "-np", "1"],
                cwd=td,
                env=oc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
            )
            if r_s.returncode != 0:
                return {"oc_status": "STARTER_FAIL"}
            e_decks = sorted(td_path.glob("*_000[1-9].rad"))
            if not e_decks:
                return {}
            t0 = time.monotonic()
            for ed in e_decks:
                r_e = subprocess.run(
                    [str(engine), "-i", ed.name, "-nt", "1"],
                    cwd=td,
                    env=oc_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=timeout_s,
                )
                if r_e.returncode != 0:
                    return {"oc_status": "ENGINE_FAIL"}
            oc_wall_s = time.monotonic() - t0
            return {"oc_wall_s": round(oc_wall_s, 3), "oc_status": "OK"}
    except subprocess.TimeoutExpired:
        return {"oc_status": "TIMEOUT"}


def run_one(
    item: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    target_dir: Path,
    log_dir: Path,
    env: dict[str, str],
    miniqa_map: dict[str, list[dict[str, str]]],
    oc_timing_ctx: tuple[Path, Path, Path] | None = None,
) -> dict[str, Any]:
    bin_name = item["bin"]
    target = registry[bin_name]
    exe = qa_targets.executable(target, target_dir / "release")
    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            [str(exe)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=item["timeout_seconds"],
        )
        out = proc.stdout
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout.decode(errors="replace") if exc.stdout else "")
        out += f"\nTIMEOUT after {item['timeout_seconds']}s\n"
        rc = 124
    wall_s = time.monotonic() - t0

    log_path = log_dir / f"{bin_name}.log"
    log_path.write_text(out)

    qa_result = parse_qa_result(out)
    acc = summarize_accuracy(qa_result)
    perf = parse_sonium_perf(out)
    if qa_result:
        timings = (qa_result.get("evidence") or {}).get("timings_ms") or {}
        if isinstance(timings.get("solve_ms"), (int, float)):
            perf["solve_s"] = round(float(timings["solve_ms"]) / 1000.0, 3)
        if isinstance(timings.get("load_ms"), (int, float)):
            perf["load_s"] = round(float(timings["load_ms"]) / 1000.0, 3)

    if timed_out:
        status = "TIMEOUT"
    elif rc != 0:
        status = "FAIL"
    elif qa_result and qa_result.get("status") == "failed":
        status = "FAIL"
    elif qa_result and qa_result.get("status") == "passed":
        status = "PASS"
    elif qa_result and qa_result.get("status") == "skipped":
        status = "SKIP"
    elif "FAILED" in out:
        status = "FAIL"
    elif "SUCCESS" in out or "PASS:" in out:
        status = "PASS"
    else:
        status = "SKIP"

    cases = miniqa_map.get(bin_name, [])
    miniqa_case_label = ", ".join(c["case"] for c in cases) if cases else "-"

    oc_perf: dict[str, Any] = {}
    if oc_timing_ctx is not None and len(cases) == 1:
        miniqa_root, starter, engine = oc_timing_ctx
        oc_perf = time_opencourant_miniqa_case(
            cases[0]["case"], miniqa_root, starter, engine, env
        )

    return {
        "bin": bin_name,
        "group": item["group"],
        "tier": item["tier"],
        "miniqa_case": miniqa_case_label,
        "status": status,
        "exit_code": rc,
        "wall_s": round(wall_s, 3),
        "checks_passed": acc["checks_passed"],
        "checks_total": acc["checks_total"],
        "worst_metric_kind": acc["worst_metric_kind"],
        "worst_metric_value": acc["worst_metric_value"],
        "worst_metric_name": acc["worst_metric_name"],
        **perf,
        **oc_perf,
        "log": str(log_path),
    }


def run_lib_suite(
    desc: str,
    cmd: list[str],
    log_dir: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    wall_s = time.monotonic() - t0
    log_path = log_dir / f"{desc.replace(' ', '_')}.log"
    log_path.write_text(proc.stdout)
    m = re.search(r"(\d+)\s+passed;\s+(\d+)\s+failed", proc.stdout)
    passed = int(m.group(1)) if m else None
    failed = int(m.group(2)) if m else None
    total = (passed + failed) if (passed is not None and failed is not None) else None
    return {
        "bin": desc,
        "group": "unit-suite",
        "tier": "unit",
        "miniqa_case": "-",
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "exit_code": proc.returncode,
        "wall_s": round(wall_s, 3),
        "checks_passed": passed,
        "checks_total": total,
        "worst_metric_kind": None,
        "worst_metric_value": None,
        "worst_metric_name": None,
        "log": str(log_path),
    }


def format_accuracy_cell(row: dict[str, Any]) -> str:
    parts: list[str] = []
    if row.get("checks_total"):
        parts.append(f"{row['checks_passed']}/{row['checks_total']}")
    val = row.get("worst_metric_value")
    kind = row.get("worst_metric_kind")
    if val is not None:
        if kind == "budget":
            parts.append(f"max_budget={val:.3g}")
        elif kind == "rel_err":
            parts.append(f"max_rel={val * 100:.2f}%")
    return ", ".join(parts) if parts else "-"


def format_perf_cell(row: dict[str, Any]) -> str:
    wall = f"{row['wall_s']:.2f}s"
    solve_s = row.get("solve_s")
    ns = row.get("ns_per_dof_cycle")
    if solve_s is not None:
        return f"{wall} (solve {solve_s:.2f}s)"
    if ns is not None:
        return f"{wall} ({ns:.1f} ns/dof/cyc)"
    return wall


def format_oc_perf_cell(row: dict[str, Any]) -> tuple[str, str]:
    oc_wall = row.get("oc_wall_s")
    if oc_wall is None:
        status = row.get("oc_status")
        return (status or "-", "-")
    oc_str = f"{oc_wall:.2f}s"
    if oc_wall > 0:
        sonium_s = row["solve_s"] if row.get("solve_s") is not None else row["wall_s"]
        ratio = sonium_s / oc_wall
        return (oc_str, f"{ratio:.2f}x")
    return (oc_str, "-")


def render_markdown_table(
    rows: list[dict[str, Any]],
    build_s: float,
    total_wall_s: float,
    jobs: int,
) -> str:
    has_oc = any(r.get("oc_wall_s") is not None or r.get("oc_status") for r in rows)
    lines = [
        "# OpenCourant & miniqa QA — Accuracy + Performance Summary",
        "",
        f"- Build time (release, once): **{build_s:.2f}s**",
        f"- Parallel execution wall time (`--jobs {jobs}`): **{total_wall_s:.2f}s**",
        f"- Sum of per-leg wall times: **{sum(r['wall_s'] for r in rows):.2f}s**",
        "",
    ]
    if has_oc:
        lines += [
            "| Status | Group | Target | miniqa case | Accuracy | Sonium | OpenCourant (orig) | Ratio |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            oc_str, ratio_str = format_oc_perf_cell(r)
            lines.append(
                f"| {r['status']} | {r['group']} | `{r['bin']}` | `{r['miniqa_case']}` "
                f"| {format_accuracy_cell(r)} | {format_perf_cell(r)} | {oc_str} | {ratio_str} |"
            )
    else:
        lines += [
            "| Status | Group | Target | miniqa case | Accuracy | Performance |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            lines.append(
                f"| {r['status']} | {r['group']} | `{r['bin']}` | `{r['miniqa_case']}` "
                f"| {format_accuracy_cell(r)} | {format_perf_cell(r)} |"
            )
    passed = sum(1 for r in rows if r["status"] == "PASS")
    failed = sum(1 for r in rows if r["status"] in ("FAIL", "TIMEOUT"))
    skipped = sum(1 for r in rows if r["status"] == "SKIP")
    lines += [
        "",
        f"**Total:** {passed} passed, {failed} failed, {skipped} skipped ({len(rows)} legs).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("standard", "expensive", "miniqa", "c3", "all"),
        default="standard",
        help="Suite: standard (1-for-1 C3 + fast miniqa), expensive (tier=expensive or timeout>120s gates), miniqa, c3, or all.",
    )
    parser.add_argument(
        "--include-expensive",
        action="store_true",
        help="Include the expensive (tier=expensive or timeout>120s) miniqa parity gates.",
    )
    parser.add_argument(
        "--time-oc",
        action="store_true",
        help="Also time OpenCourant engine_linux64_gf 1-for-1 on each original miniqa deck.",
    )
    parser.add_argument(
        "--include-replay",
        action="store_true",
        default=True,
        help="Include the 6 non-spatial miniqa replay/integrity/contract gates (default: on).",
    )
    parser.add_argument(
        "--no-replay",
        dest="include_replay",
        action="store_false",
        help="Exclude the 6 non-spatial miniqa replay/integrity/contract gates.",
    )
    parser.add_argument(
        "--no-unit-suites",
        action="store_true",
        help="Skip cargo test -p sonium-qa --lib suites.",
    )
    parser.add_argument("--filter", default=None, help="Run only targets containing this substring.")
    parser.add_argument(
        "--max-timeout",
        type=int,
        default=None,
        help="Skip targets whose manifest timeout_seconds exceeds this value.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=int(
            os.environ.get(
                "SONIUM_QA_PARALLELISM",
                str(max(4, min(32, (os.cpu_count() or 4) // 4))),
            )
        ),
        help="Max concurrent QA binaries.",
    )
    parser.add_argument(
        "--threads-per-job",
        type=int,
        default=int(os.environ.get("SONIUM_QA_INNER_THREADS", "4")),
        help="OMP/Rayon threads per QA binary.",
    )
    parser.add_argument("--cargo", default="cargo", help="Cargo executable (e.g. cargo or mbx).")
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("SONIUM_QA_LOG_DIR", str(ROOT / "target/qa-opencourant")),
        help="Directory for per-leg logs and summary.{md,json}.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print selected targets and exit.")
    args = parser.parse_args()

    registry = qa_targets.targets()
    manifest_by_bin = load_manifest()
    miniqa_map = load_miniqa_case_map(registry)

    items = select_targets(
        suite=args.suite,
        include_expensive=args.include_expensive,
        include_replay=args.include_replay,
        filter_substr=args.filter,
        max_timeout=args.max_timeout,
        manifest_by_bin=manifest_by_bin,
        registry=registry,
    )

    if args.dry_run:
        for item in items:
            cases = ", ".join(c["case"] for c in miniqa_map.get(item["bin"], [])) or "-"
            print(
                f"{item['group']:18s} {item['bin']:44s} timeout={item['timeout_seconds']:5d}s  miniqa={cases}"
            )
        print(f"Total selected binaries: {len(items)}")
        return 0

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = configure_opencourant_env(os.environ, args.threads_per_job)
    target_dir = Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))

    build_s = build_all(items, registry, args.cargo, env)
    print(f"Build finished in {build_s:.2f}s. Running {len(items)} targets with --jobs {args.jobs}...", flush=True)

    rows: list[dict[str, Any]] = []
    t_run = time.monotonic()

    if args.suite in ("c3", "standard", "all") and not args.no_unit_suites and not args.filter:
        for desc, cmd in (
            ("sonium-qa lib", [args.cargo, "test", "-q", "--release", "-p", "sonium-qa", "--lib"]),
            (
                "sonium-qa lib [funct-python]",
                [args.cargo, "test", "-q", "--release", "-p", "sonium-qa", "--features", "funct-python", "--lib"],
            ),
        ):
            r = run_lib_suite(desc, cmd, log_dir, env)
            rows.append(r)
            print(f"{r['status']:7s} {r['wall_s']:7.2f}s  {r['bin']}  ({format_accuracy_cell(r)})", flush=True)

    oc_timing_ctx: tuple[Path, Path, Path] | None = None
    if args.time_oc:
        pair = resolve_opencourant_pair(env)
        miniqa_root = resolve_miniqa_root(env)
        if pair and miniqa_root:
            oc_timing_ctx = (miniqa_root, pair[0], pair[1])
        else:
            print("note: --time-oc requested but OPENCOURANT_EXE or OPENCOURANT_MINIQA not found; skipping OC timing.", flush=True)

    # Sort longest timeout first so long jobs start immediately (LPT scheduling)
    ordered = sorted(items, key=lambda x: (-x["timeout_seconds"], x["bin"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        future_map = {
            pool.submit(run_one, item, registry, target_dir, log_dir, env, miniqa_map, oc_timing_ctx): item
            for item in ordered
        }
        for fut in concurrent.futures.as_completed(future_map):
            r = fut.result()
            rows.append(r)
            oc_note = f"  oc={r['oc_wall_s']:.2f}s" if r.get("oc_wall_s") is not None else ""
            print(
                f"{r['status']:7s} {r['wall_s']:7.2f}s{oc_note}  {r['bin']:44s}  {format_accuracy_cell(r)}",
                flush=True,
            )

    total_wall_s = time.monotonic() - t_run
    rows.sort(key=lambda r: (r["group"], r["bin"]))

    md = render_markdown_table(rows, build_s, total_wall_s, args.jobs)
    (log_dir / "summary.md").write_text(md)
    (log_dir / "summary.json").write_text(
        json.dumps(
            {
                "suite": args.suite,
                "include_expensive": args.include_expensive,
                "jobs": args.jobs,
                "build_s": round(build_s, 3),
                "total_wall_s": round(total_wall_s, 3),
                "results": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print("\n" + md, flush=True)
    print(f"Summary written to {log_dir / 'summary.md'} and {log_dir / 'summary.json'}", flush=True)

    failed = [r for r in rows if r["status"] in ("FAIL", "TIMEOUT")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
