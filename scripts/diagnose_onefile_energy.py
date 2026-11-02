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
        "hourglass_work": row.get("hourglass_physical_work", row["hourglass_work"]),
        "contact_potential": row["contact_energy"],
        "normal_contact_dissipation": contact["normal_dissipation"],
        "stationary_projection_loss": sum(row["stationary_wall_predicted_kinetic_loss"]),
        "source_reported_wall_work": row["rigid_wall_reported_work"],
        "contact_geometric_defect": contact["geometric_defect"],
        "contact_interpolation_defect": contact["interpolation_defect"],
        "plastic_work_diagnostic": row["plastic_work"],
    }
    if "hourglass_physical_work" in row:
        terms["source_reported_hourglass_work"] = row["hourglass_work"]
    if "hourglass_viscous_work" in row:
        terms["hourglass_viscous_work"] = row["hourglass_viscous_work"]
        terms["hourglass_elastic_work"] = terms["hourglass_work"]-row["hourglass_viscous_work"]
        if row["hourglass_viscous_work"] < 0.:
            raise ValueError("negative hourglass viscous work")
    if "moving_wall_predicted_kinetic_work" in row:
        wall, body = row["moving_wall_predicted_kinetic_work"]
        terms.update(moving_wall_reaction_predictor_work=wall,
                     moving_body_projection_work=body,
                     moving_pair_net_predictor_change=wall+body)
    if "constraint_physical_work" in row:
        terms["constraint_physical_work"] = row["constraint_physical_work"]
    if "wall_constraint_predictor_work" in row:
        terms["wall_constraint_predictor_work"] = row["wall_constraint_predictor_work"]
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
    variants = [("available_terms_only", None, 0.),
                ("with_stationary_projection_loss", "stationary_projection_loss", 1.)]
    combined_work = "wall_constraint_predictor_work" in terms[0]
    if combined_work:
        # The combined measurement includes stationary losses and the subsequent
        # rigid/BC corrections. Adding the old per-wall loss would count it twice.
        variants.append(("with_all_constraint_predictor_work", "wall_constraint_predictor_work", -1.))
    if "constraint_physical_work" in terms[0]:
        variants.append(("with_physical_constraint_work", "constraint_physical_work", -1.))
    for name, field, sign in variants:
        values = [t["available_energy_sum"] - initial + (sign * (t[field] - terms[0][field])
                  if field is not None else 0.) for t in terms]
        index = max(range(len(values)), key=lambda i: abs(values[i]))
        result[name] = {"endpoint_signed_residual": values[-1],
                        "maximum_absolute_residual": abs(values[index]), "peak_time": times[index],
                        "maximum_relative_residual": abs(values[index])/initial}
    pairing = None
    if "constraint_physical_work" in terms[0]:
        # This isolates an independently measured spatial pairing defect. It
        # neither replaces the physical residual nor certifies physical closure.
        defects = [t["contact_geometric_defect"] + t["contact_interpolation_defect"]
                   for t in terms]
        defects = [d-defects[0] for d in defects]
        remainder = [t["available_energy_sum"]-initial
                     -t["constraint_physical_work"]+terms[0]["constraint_physical_work"]-d
                     for t,d in zip(terms,defects)]
        index = max(range(len(remainder)), key=lambda i: abs(remainder[i]))
        pairing = {"physical_work_certified": False,
                   "endpoint_signed_source_defect": defects[-1],
                   "maximum_absolute_source_defect": max(map(abs, defects)),
                   "endpoint_signed_remainder": remainder[-1],
                   "maximum_absolute_remainder": abs(remainder[index]),
                   "maximum_relative_remainder": abs(remainder[index])/initial,
                   "peak_remainder_time": times[index]}
    return {"verified": False, "physical_work_certified": False,
            "reason": ("Reaction-force and instantaneous impulse work are measured; full-duration convergence and contact/material work certification remain required."
                       if "constraint_physical_work" in terms[0] else
                       "Discrete wall/rigid/BC predictor work is measured; it is not physical reaction work."
                       if combined_work else "Moving-wall transfer and post-wall rigid/BC projection work are not independently closed."),
            "initial_energy": initial, "first_time": times[0], "last_time": times[-1],
            "samples": len(rows), "residuals": result, "endpoint_terms": terms[-1],
            "source_pairing_diagnostic": pairing,
            "excluded_from_balance": ["plastic_work_diagnostic (already included in internal force work)",
                "source_reported_wall_work (reporting convention, not independent physical work)",
                "source_reported_hourglass_work (endpoint rule; physical modal work is used when available)",
                "contact_geometric_defect and contact_interpolation_defect (signed discretization defects)"]
                + (["hourglass_viscous_work and hourglass_elastic_work (already included in hourglass_work)"]
                   if "hourglass_viscous_work" in terms[0] else [])}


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
    result.update(native_sha256=hashlib.sha256(raw).hexdigest(), dt=meta["dt"],
                  native_contact_velocity_epoch=meta.get("contact_velocity_epoch", "stored previous halfstep"),
                  native_hourglass_velocity_epoch=meta.get("hourglass_velocity_epoch", "stored previous halfstep"),
                  native_hourglass_elastic_history_epoch=meta.get("hourglass_elastic_history_epoch", "source endpoint"),
                  native_hourglass_work_rule=meta.get("hourglass_physical_work_rule", "elastic drift mean + drift quadratic power"),
                  native_type7_quadratic_damping_ratio=meta.get("type7_quadratic_damping_ratio"),
                  native_shell_npt3_rule=meta.get("shell_npt3_rule"),
                  native_contact_parameters_match_source=meta.get("type7_quadratic_damping_ratio") == .4)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = diagnose(args.native)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["residuals"], indent=2))
