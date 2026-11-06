"""Audit original full-duration LEAK_MAT source refinements without qualifying natives."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from diagnose_qbat_transient import budget, series

STARTERS = {
    "LOIS/LEAK_MAT/run2_LAW19_quads": "902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab",
    "LOIS/LEAK_MAT/run2_LAW58_quads": "c1a195d0eddec01c0a124210118e8396ce6300d597a3fbaf4707e895f009b3e7",
}
ENGINE = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df"
QADIAGS = "bba8224a249c55a7551e2aec5931e327b104bf14d030a4f5f8f0784d691ed7e6"
REFERENCE_STATE = "45f246bf9d23e63cf7718eb97aef7046a9bfb90e9d47930cb7136c3ad78dad15"
ENGINE_DECKS = {"coarse": "8a182f03e30ab9f924065a7fd5cf8b9a1caff54d9ac0943820e42cdbd18de70b",
                "fine": "8ba6430aa77a9a893b9327244362f2716bf4865afaa09d30cd4cfedfda75e9b1"}
DECKS_BY_SCALE = {
    .45: ENGINE_DECKS["coarse"], .225: ENGINE_DECKS["fine"],
    .1125: "6b016408d0eb13c8bc3314fc64a50871c800a129bbec909be4c864e5cd345d83",
    .05625: "07298996001329b5643ebfd787b793ece69cc348e3eb749ebfab1ac0ef441204",
    .028125: "b1b039d20a121ec42bb39c59ae8efd6212261beb4d8fbb7ad4660e13826f2df8",
    .0140625: "cd52619360df1743183d004bd661085afa0f4c96a5f8c022da5c21f4dbe3a6d9",
    .00703125: "9fb118c0929cefa49532804289bb40f2cef23fe8e05bb9e8754bc4427907e8a8",
    .003515625: "74e20e31b67d0016382ce3aabd8be9107b26f67529c48ec63556d32f94cbefea",
}
REFINEMENT_PAIRS = [[.45, .225], [.225, .1125], [.1125, .05625],
                    [.05625, .028125], [.028125, .0140625], [.0140625, .00703125],
                    [.00703125, .003515625]]
GOLDENS = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa"


def load(path, job):
    if job.get("source_error_termination") is True or job.get("complete") is False:
        raise ValueError("Incomplete or failed source execution cannot supply a reference")
    raw = path.read_bytes()
    doc = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    case = job["case"]
    if case not in STARTERS or doc.get("case") != case:
        raise ValueError("Unrelated original bag case")
    if job.get("reference_state_sha256") != REFERENCE_STATE:
        raise ValueError("Original physical reference-state geometry changed")
    expected_deck = DECKS_BY_SCALE.get(job.get("scale"))
    if expected_deck is None or job.get("engine_deck_sha256") != expected_deck or job.get("end") != 40 or job.get("output_interval") != .01:
        raise ValueError("Source timestep/output deck changed")
    if job.get("executed_input_sha256") != {
            "RBPLI_0000.rad": STARTERS[case], "RBPLI_0001.rad": expected_deck,
            "REFSTA_file": REFERENCE_STATE, "qadiags.inc": QADIAGS}:
        raise ValueError("Executed original physical input identities changed")
    meta = doc.get("meta", {})
    if meta.get("normal_termination") is not True:
        raise ValueError("Reference lacks normal termination")
    if meta.get("exe_sha256", {}).get("engine") != ENGINE:
        raise ValueError("Original source executable changed")
    if meta.get("deck_sha256", {}).get("starter") != STARTERS[case]:
        raise ValueError("Original physical starter changed")
    if meta.get("deck_sha256", {}).get("engine") != job["engine_deck_sha256"]:
        raise ValueError("Source timestep/output deck changed")
    times = doc["time"]
    if len(times) < 2 or times[0] != 0. or times[-1] < 39.989 or times[-1] > 40.:
        raise ValueError("Incomplete original END40 history")
    channels = {name: (times, values["values"]) for name, values in doc["channels"].items()
                if name != "TIME STEP"}
    if len(channels) != 36:
        raise ValueError("Original physical history coverage changed")
    original = json.loads((GOLDENS / (case + ".json")).read_text())
    if channels.keys() != original["channels"].keys() - {"TIME STEP"}:
        raise ValueError("Original physical history identities changed")
    for history in channels.values():
        series(*history)
    return channels


def audit(paths, jobs):
    if len(paths) != 2 or len(jobs) != 2 or [j["level"] for j in jobs] != ["coarse", "fine"]:
        raise ValueError("Original coarse/fine pair required")
    if jobs[0]["case"] != jobs[1]["case"] or [j["scale"] for j in jobs] not in REFINEMENT_PAIRS:
        raise ValueError("Original case or refinement pair changed")
    sources = [load(path, job) for path, job in zip(paths, jobs, strict=True)]
    if sources[0].keys() != sources[1].keys():
        raise ValueError("Original physical history names changed")
    values = {name: budget(sources[0][name], sources[1][name], .01) for name in sorted(sources[0])}
    return dict(case=jobs[0]["case"], verified=False, physical_work_certified=False,
                time_step_scales=[j["scale"] for j in jobs],
                scope="All36 original physical histories; exact union-knot piecewise-linear RMS,1% relative and1e-8 absolute. Source convergence only; no native model qualification.",
                passed_histories=sum(value <= 1. for value in values.values()), physical_histories=36,
                budgets=values, artifact_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("case", choices=STARTERS)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    jobs = [row for row in json.loads(args.jobs.read_text())["runs"] if row["case"] == args.case]
    result = audit([args.coarse, args.fine], jobs)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{result['passed_histories']}/36 original source histories converge; no native qualification.")
