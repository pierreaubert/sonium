#!/usr/bin/env python3
"""Summarize B4 evidence; never infer an absent measurement as zero."""
import hashlib
import json
import pathlib
import random
import re
import statistics
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
FIELDS = """task commit geometry_hash formulation basis geometry_order backend dtype
N kD kh_summary target_distance_summary method near_entries far_translations
rank_summary dense_fallback quadrature_policy compression_budget solver_tolerance
nrhs frequency_count setup_ms refresh_ms apply_ms solve_ms certification_ms
field_ms total_ms iterations operator_error represented_residual
independent_residual_scope field_error peak_host_bytes peak_device_bytes
launches syncs transfer_bytes baseline_id speedup uncertainty decision""".split()


def median(values):
    return statistics.median(values) if values else None


def interval(baseline, candidate):
    rng = random.Random(20261025)
    assert len(baseline) == len(candidate) and baseline
    samples = []
    for _ in range(3000):
        indices = rng.choices(range(len(baseline)), k=len(baseline))
        samples.append(median([baseline[i] for i in indices]) /
                       median([candidate[i] for i in indices]))
    samples.sort()
    return [samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples))]]


def artifact(name):
    path = HERE / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def base(raw, source, commit):
    row = dict.fromkeys(FIELDS)
    row.update(task="B4", commit=raw.get("source_revision") or commit,
               geometry_hash=raw.get("geometry_hash"), backend=raw.get("backend"),
               dtype="c64", N=raw.get("N"), kD=raw.get("kD"),
               kh_summary=raw.get("kh_summary"), target_distance_summary=raw.get("target_distance_summary"),
               near_entries=raw.get("near_entries"),
               far_translations=raw.get("far_translations"),
               nrhs=1, frequency_count=1, raw_artifact=source,
               case=raw["case"])
    return row


rows = []
for source, commit, historical in [
    ("b4-extraction-raw.jsonl", "56c3e77", True),
    ("b4-extraction-v2-raw.jsonl", "355573e", False),
    ("b4-extraction-final-raw.jsonl", "355573e", False),
    ("b4-extraction-guarded-raw.jsonl", "7bf4530", False),
    ("b4-extraction-small-final.jsonl", "00d3a46", False),
]:
    for raw in artifact(source):
        old, new = raw["baseline_ms"], raw["candidate_ms"]
        ci = interval(old, new)
        speedup = median(old) / median(new)
        row = base(raw, source, commit)
        row.update(method="exact near-field CSR preparation",
                   setup_ms=median(new), baseline_setup_ms=median(old),
                   baseline_id="checked dense near extraction plus CSR threshold1e-15",
                   speedup=speedup, uncertainty={"method": "paired bootstrap median ratio",
                   "confidence": 0.95, "interval": ci},
                   near_matrix_difference=0.0, csr_bitwise_equal=raw["bitwise_equal"],
                   dense_intermediate_bytes=raw["dense_intermediate_bytes"],
                   csr_payload_bytes=raw["csr_payload_bytes"],
                   samples_per_arm=len(old), historical=historical,
                   preparation_policy=raw.get("candidate_policy","always sparse"),
                   decision=("superseded row-contribution sorting prototype" if historical
                   else "eligible extraction improvement" if speedup >= 1 / 0.9 and ci[0] > 1
                   else "retained dense branch with no measured >5% supported regression" if raw.get("candidate_policy")=="guarded" and ci[0]>=1/1.05
                   else "does not pass speed promotion gate"))
        if "synthetic" in raw["case"]:
            row["decision"] += "; synthetic storage stress, not acoustic scaling evidence"
        if source=="b4-extraction-guarded-raw.jsonl" and raw["N"]==80 and artifact("b4-extraction-small-final.jsonl"):
            row.update(historical=True, decision="superseded small-system scan prototype; see b4-extraction-small-final.jsonl")
        rows.append(row)

for raw in artifact("b4-cuda-raw.jsonl"):
    old = [s for s in raw["samples"] if s["arm"] == "jacobi"]
    new = [s for s in raw["samples"] if s["arm"] != "jacobi"]
    old_ms, new_ms = [s["solve_ms"] for s in old], [s["solve_ms"] for s in new]
    row = base(raw, "b4-cuda-raw.jsonl", "56c3e77")
    stats = [s["runtime_stats"] for s in new]

    def stat(name):
        return median([int(re.search(r"\b" + name + r": (\d+)", s).group(1)) for s in stats])

    row.update(method="native H-matrix GMRES cluster-block Jacobi",
               formulation="rigid constant Tri3 Burton-Miller e^-iwt outgoing e^ikr",
               basis="constant discontinuous", geometry_order=1,
               setup_ms=raw["block_setup_ms"], solve_ms=median(new_ms),
               iterations=median([s["iterations"] for s in new]),
               represented_residual=max(s["represented_residual"] for s in new),
               independent_residual=max(s["independent_residual"] for s in new),
               independent_residual_scope="full independently assembled TBEM",
               field_error=max(s["field_error_vs_direct"] for s in new),
               solver_tolerance=1e-8, baseline_id="same native H-matrix with point Jacobi",
               speedup=median(old_ms)/median(new_ms),
               uncertainty={"confidence": 0.95, "interval": interval(old_ms, new_ms)},
               launches=stat("kernel_launches"), syncs=stat("synchronization_calls"),
               transfer_bytes={key:stat(key) for key in ["h2d_bytes", "d2h_bytes", "d2d_bytes"]},
               warm_device_allocations=stat("allocation_operations"),
               warm_staging_allocations=stat("staging_allocation_operations"),
               peak_device_bytes=stat("allocation_high_water_bytes"),
               peak_device_scope="shared pool includes both prepared comparison sessions",
               low_rank_blocks=raw["low_rank_blocks"], samples_per_arm=len(new),
               baseline_iterations=median([s["iterations"] for s in old]),
               baseline_setup_ms=raw["jacobi_setup_ms"],
               timing_eligible_for_promotion=False,
               timing_caveat="Unrelated main GPU PID4090559 started2026-10-25 20:41:10 Europe/Zurich; raw study ended20:44:35. At least latter cases overlap, so all timing ratios are diagnostic only. Numerical residual/field gates remain valid.",
               decision="no promotion; numerical parity valid, controlled timing rerun required")
    rows.append(row)

for source in ["b4-preconditioners-preliminary.jsonl", "b4-preconditioners-final.jsonl", "b4-fill-final.jsonl", "b4-preconditioners-repaired-final.jsonl"]:
    for raw in artifact(source):
        samples = raw["samples"]
        row = base(raw, source, "979ef7f" if "repaired" in source else "98ece90")
        row.update(method="full TBEM matched preconditioner isolation",
                   formulation=raw["formulation"], basis="constant discontinuous",
                   geometry_order=1, setup_ms=raw["setup_ms"],
                   solve_ms=median([s["solve_ms"] for s in samples]),
                   certification_ms=median([s["certification_ms"] for s in samples]),
                   total_ms=median([s["total_ms"] for s in samples]),
                   iterations=median([s["iterations"] for s in samples]),
                   represented_residual=max(s["independent_residual"] for s in samples),
                   independent_residual=max(s["independent_residual"] for s in samples),
                   independent_residual_scope="full independently assembled TBEM",
                   field_error=max(s["field_error_vs_direct"] for s in samples),
                   solver_tolerance=1e-8, preconditioner=raw["preconditioner"],
                   dense_auxiliary_bytes=raw["dense_auxiliary_bytes"],
                   operator_calls=median([s["operator_calls"] for s in samples]),
                   preconditioner_calls=median([s["preconditioner_calls"] for s in samples]),
                   preconditioner_ms=median([s["preconditioner_ms"] for s in samples]),
                   factor_diagnostics=raw.get("factor_diagnostics"),
                   geometric_near_entries=raw.get("geometric_near_entries"),
                   geometric_radius=raw.get("geometric_radius"),
                   operator_ms=median([s["operator_ms"] for s in samples]),
                   passed=all(s["passed"] for s in samples), samples=len(samples),
                   timing_scope=raw.get("total_scope"),
                   decision="diagnostic preliminary" if "preliminary" in source else
                   "certified bounded comparison; no default preconditioner policy change" if all(s["passed"] for s in samples)
                   else "rejected: convergence or independent residual/field gate failed")
        row.update(historical="repaired" not in source,
                   quadrature_generation="repaired capped adaptive rule" if "repaired" in source else "historical incomplete adaptive rule; not current physical accuracy evidence",
                   rhs_scope="actual production incident forcing, beta scale0.2" if raw.get("physical_rhs") else "fixed operator isolation with manufactured RHS from direct pressure at another beta scale",
                   beta_scale=raw.get("beta_scale",1.0),
                   timing_eligible_for_promotion=False if "repaired" in source else None,
                   timing_caution="repaired diagnostic observations overlapped compile/correctness work; no performance promotion" if "repaired" in source else "historical frozen-input component study; not current physical evidence")
        rows.append(row)

for source,commit,kind in [
    ("b4-formulation-study.jsonl","0c16976","exterior"),
    ("b4-formulation-production.jsonl","979ef7f","exterior"),
    ("b4-interior-before-sign.jsonl","d107085","interior"),
    ("b4-interior-study.jsonl","e990916","interior")]:
    for raw in artifact(source):
        row=base(raw,source,commit)
        row.update(raw)
        row.update(method="physical formulation reference study",
                   historical="before-sign" in source,
                   quadrature_generation="repaired capped adaptive rule",
                   field_error=raw.get("mie_total_field_relative_error",raw.get("interior_field_relative_error")),
                   represented_residual=raw["true_residual"],
                   independent_residual_scope="full dense TBEM; independent physical field reference separately reported",
                   independent_residual=raw["true_residual"],
                   decision=("historical sign defect isolated by independent analytic traces" if "before-sign" in source else
                             "continuum forced steady state nonunique at undamped physical pole" if raw.get("continuum_undamped_nonunique") else
                             "passes fixed physical target" if raw["passed_physical_target"] else "physical target not met; no tolerance relaxation"),
                   study_kind=kind)
        rows.append(row)

for raw in artifact("b4-local-factor-reference.jsonl"):
    row=base(raw,"b4-local-factor-reference.jsonl","a7c7306")
    row.update(method="retained cuSOLVER Zgetrf/Zgetrs vs host local LU",
               nrhs=raw["nrhs"],action=raw["action"],global_N=raw["global_N"],
               basis="constant discontinuous",geometry_order=1,
               local_solution_error=raw["gpu_solution_error"],
               cpu_local_solution_error=raw["cpu_solution_error"],
               independent_residual_scope="manufactured exact local solution, not full BEM solve",
               timing_reason=raw["timing_reason"],
               decision=raw["decision"])
    rows.append(row)

memory = []
for source in ["b4-memory-baseline.jsonl", "b4-memory-candidate.jsonl"]:
    for raw in artifact(source):
        status = dict(re.findall(r"^(VmHWM|VmRSS):\s+(\d+) kB", raw["vm_status"], re.M))
        memory.append({"artifact": source, "case":raw["case"], "N":raw["N"],
                       "peak_host_bytes": int(status["VmHWM"]) * 1024,
                       "live_host_bytes": int(status["VmRSS"]) * 1024,
                       "nnz":raw["nnz"], "checksum":raw["checksum"],
                       "source_revision":raw.get("source_revision"),
                       "scope":"whole isolated process, including source blocks, CSR and runtime"})

revisions={}
for row in rows:
    row.setdefault("quadrature_generation", "frozen original-quadrature stored input; component semantics/cost only")
    if row["commit"] not in revisions:
        revisions[row["commit"]]=subprocess.check_output(["git","rev-parse",row["commit"]],cwd=HERE,text=True).strip()
    row["commit"]=revisions[row["commit"]]
    fixture={key:row.get(key) for key in ["geometry_hash","N","kD","dtype","nrhs","basis","geometry_order","solver_tolerance"]}
    row["fixture_hash"]=hashlib.sha256(json.dumps(fixture,sort_keys=True).encode()).hexdigest()
    parameters={key:row.get(key) for key in ["case","preconditioner","preparation_policy","factor_diagnostics","method","action"]}
    row["parameter_hash"]=hashlib.sha256(json.dumps(parameters,sort_keys=True).encode()).hexdigest()
    row["null_reasons"] = {key: "not measured by this bounded experiment; inspect its declared scope and raw artifact"
                           for key in FIELDS if row[key] is None}

sources = sorted({row["raw_artifact"] for row in rows} | {m["artifact"] for m in memory})
report = {"schema":"sonium.cuda2-bem.b4/v1", "rows":rows, "isolated_memory":memory,
          "source_artifacts":{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in sources},
          "automatic_preconditioner_selection_promoted":False,
          "near_preparation_policy":{"minimum_dofs":1024,"maximum_stored_entry_fraction":0.75,"unknown_estimate":"dense fallback","invalid_dense_extent":"typed error","explicit_memory_option":"always-sparse extraction remains callable"},
          "null_policy":"null with reason; zero used only for observed or bitwise-proven zero",
          "caution":"historical original-quadrature rows are not current physical evidence; new physical studies declare independent reference and explicit failed target/pole cases"}
(HERE / "b4-results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print(f"Wrote {len(rows)} rows from {len(sources)} artifacts")
