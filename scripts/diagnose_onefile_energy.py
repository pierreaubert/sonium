"""Audit available onefile energy terms without certifying an unclosed work balance."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def energy_terms(row):
    """Keep physical state, source reporting and signed defects separate."""
    observation = row["observation"]
    contact = row["contact_work_diagnostic"]
    terms = {
        "kinetic": observation["translational_kinetic"] + observation["rotational_kinetic"],
        "internal": row["internal_energy"],
        "hourglass_work": row["hourglass_work"],
        "contact_potential": row["contact_energy"],
        "normal_contact_dissipation": contact["normal_dissipation"],
        "stationary_projection_loss": sum(row["stationary_wall_predicted_kinetic_loss"]),
        "source_reported_wall_work": row["rigid_wall_reported_work"],
        "contact_geometric_defect": contact["geometric_defect"],
        "contact_interpolation_defect": contact["interpolation_defect"],
        "plastic_work_diagnostic": row["plastic_work"],
    }
    if "moving_wall_predicted_kinetic_work" in row:
        wall, body = row["moving_wall_predicted_kinetic_work"]
        terms.update(moving_wall_reaction_predictor_work=wall,
                     moving_body_projection_work=body,
                     moving_pair_net_predictor_change=wall+body)
    if not all(math.isfinite(value) for value in terms.values()):
        raise ValueError("nonfinite onefile energy term")
    # Internal force work already includes plastic response. Plastic work is
    # a separate reported diagnostic, not another stored-energy reservoir.
    terms["available_energy_sum"] = sum(terms[k] for k in (
        "kinetic", "internal", "hourglass_work", "contact_potential", "normal_contact_dissipation"))
    if not math.isfinite(terms["available_energy_sum"]):
        raise ValueError("overflow in onefile energy sum")
    return terms


def audit_rows(rows):
    if not rows:
        raise ValueError("missing onefile energy history")
    times = [r["time"] for r in rows]
    if not all(math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("invalid onefile energy times")
    terms = [energy_terms(r) for r in rows]
    if any(t.keys() != terms[0].keys() for t in terms):
        raise ValueError("inconsistent onefile energy diagnostic fields")
    initial = terms[0]["available_energy_sum"]
    if initial <= 0.:
        raise ValueError("nonpositive initial energy scale")
    result = {}
    for name, include_stationary in [("available_terms_only", False), ("with_stationary_projection_loss", True)]:
        values = [t["available_energy_sum"] - initial + (t["stationary_projection_loss"]
                  - terms[0]["stationary_projection_loss"] if include_stationary else 0.) for t in terms]
        index = max(range(len(values)), key=lambda i: abs(values[i]))
        result[name] = {"endpoint_signed_residual": values[-1],
                        "maximum_absolute_residual": abs(values[index]), "peak_time": times[index],
                        "maximum_relative_residual": abs(values[index])/initial}
    return {"verified": False, "physical_work_certified": False,
            "reason": "Moving-wall transfer and post-wall rigid/BC projection work are not independently closed.",
            "initial_energy": initial, "first_time": times[0], "last_time": times[-1],
            "samples": len(rows), "residuals": result, "endpoint_terms": terms[-1],
            "excluded_from_balance": ["plastic_work_diagnostic (already included in internal force work)",
                "source_reported_wall_work (reporting convention, not independent physical work)",
                "contact_geometric_defect and contact_interpolation_defect (signed discretization defects)"]}


def diagnose(path):
    encoded = path.read_bytes()
    raw = gzip.decompress(encoded) if encoded[:2] == b"\x1f\x8b" else encoded
    if not raw.endswith(b"\n"):
        raise ValueError("incomplete native energy record")
    meta, *rows = [json.loads(line) for line in raw.splitlines()]
    if (meta.get("nodes"), meta.get("shells"), meta.get("end")) != (851, 768, 20.):
        raise ValueError("original onefile scope changed")
    if meta.get("shell_frame") != "CNVEC3 ISHFRAM=2 /SHFRA/V4":
        raise ValueError("original V4 frame missing")
    if meta.get("observation_phase") != "after constrained acceleration, before motion":
        raise ValueError("energy observation phase mismatch")
    if not rows or rows[0]["step"] != 0 or rows[-1]["step"] != meta["steps"] or abs(rows[-1]["time"]-20.)>1e-8:
        raise ValueError("native run has not completed original duration")
    result = audit_rows(rows)
    result.update(native_sha256=hashlib.sha256(raw).hexdigest(), dt=meta["dt"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = diagnose(args.native)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["residuals"], indent=2))
