"""Report the provisional staggered small_boule energy ledger without certification."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def diagnose(path, case="original"):
    case_identity = {"original": "INTERF/INT_7/small_boule", "igsti": "INTERF/INT_7/igsti/small_boule_igsti"}[case]
    encoded = path.read_bytes()
    raw = gzip.decompress(encoded) if encoded[:2] == b"\x1f\x8b" else encoded
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete energy record")
    rows = [json.loads(line) for line in raw.splitlines()]
    time = [r["time"] for r in rows]
    if time[0] != 0. or abs(time[-1]-.13) > 1e-14 or any(b <= a for a,b in zip(time,time[1:])):
        raise ValueError("Original full-duration observation grid required")
    scale = max(abs(r["wall_loss"]) for r in rows)
    if scale <= 0.:
        raise ValueError("Missing moving-wall transfer scale")
    physical, remainders, defects = [], [], []
    for r in rows:
        available = sum(sum(r[k]) for k in ["internal", "hourglass_physical_work", "kinetic", "rotation"])
        available += r["contact_elastic"]+r["contact_damping"]+r["wall_loss"]-r["imposed_work"]
        defect = r["contact_interpolation_work"]+r["contact_geometric_work"]
        if not all(map(math.isfinite,[available,defect,r["reported_wall_external_work"]])):
            raise ValueError("Nonfinite energy term")
        physical.append(available)
        defects.append(defect)
        remainders.append(available-defect)

    def summary(values):
        i = max(range(len(values)),key=lambda i:abs(values[i]))
        return dict(endpoint_signed_residual=values[-1],maximum_absolute_residual=abs(values[i]),
                    maximum_relative_residual=abs(values[i])/scale,peak_time=time[i])

    epochs = None
    if "centered_kinetic" in rows[0]:
        epochs = {}
        for name in ["centered_kinetic", "cross_kinetic"]:
            values = [sum(sum(r[k]) for k in ["internal", "hourglass_physical_work", name])
                      +r["contact_elastic"]+r["contact_damping"]
                      -r["constraint_reaction_work"]-r["imposed_work"] for r in rows]
            if not all(map(math.isfinite,values)):
                raise ValueError("Nonfinite kinetic/reaction-work diagnostic")
            epochs[name] = dict(available_ledger=summary(values),
                               signed_source_defect_remainder=summary([v-d for v,d in zip(values,defects)]))
            if "material_frame_work_defect" in rows[0]:
                names = ["material_frame_work_defect", "material_increment_work_defect", "hourglass_work_defect"]
                if "contact_potential_quadrature_work_defect" in rows[0]:
                    names += ["contact_potential_quadrature_work_defect", "contact_force_time_work_defect"]
                operator_terms = [sum(r[k] for k in names)
                                  for r in rows]
                epochs[name]["analytic_operator_defect_remainder"] = summary(
                    [v-d-o for v,d,o in zip(values,defects,operator_terms)])
                epochs[name]["analytic_operator_defects"] = {
                    k:summary([r[k] for r in rows]) for k in names}
        if "kinetic_staggering_energy" in rows[0]:
            identity = [sum(r["centered_kinetic"])-sum(r["cross_kinetic"])-sum(r["kinetic_staggering_energy"]) for r in rows]
            if any(min(r["kinetic_staggering_energy"])<0. for r in rows):
                raise ValueError("Negative kinetic staggering correction")
            epochs["kinetic_staggering_energy"] = summary([sum(r["kinetic_staggering_energy"]) for r in rows])
            epochs["kinetic_identity_error"] = summary(identity)

    return dict(case=case_identity,verified=False,physical_work_certified=False,
                reason="Provisional stored-halfstep kinetic energy and moving-wall projection ledger; kinetic/reaction-work epochs require independent validation. Source-reported work is kept separate.",
                end=time[-1],samples=len(rows),normalization="Peak absolute moving-wall projection kinetic change",
                scale=scale,available_staggered_ledger=summary(physical),
                source_pairing_diagnostic_remainder=summary(remainders),
                signed_contact_defect=summary(defects),
                kinetic_epoch_diagnostics=epochs,
                endpoint_source_reported_wall_work=rows[-1]["reported_wall_external_work"],
                endpoint_hourglass_reporting_difference=sum(rows[-1]["hourglass"])-sum(rows[-1]["hourglass_physical_work"]),
                raw_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--case", choices=["original", "igsti"], default="original")
    args = parser.parse_args()
    result = diagnose(args.native,args.case)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["available_staggered_ledger"]))
