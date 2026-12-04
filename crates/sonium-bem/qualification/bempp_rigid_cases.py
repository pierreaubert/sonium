#!/usr/bin/env python3
"""Bempp-cl cross-checks for non-spherical rigid geometries.

Consumes ``rigid_cases.json`` exported by
``bem_qualification_probe export-rigid-cases`` (cube at two interior
eigenfrequencies, thin-gap sphere pairs, rectangular enclosure).
The nonresonant cube pair uses a P1 direct equation with analytic static
inter-body integration. The other cases use the
combined-field P1 formulation in ``bempp_crosscheck.py`` (whose
signs are calibrated there against Mie on the sphere case) using
the eta sign selected by that calibration, eta = -1/k. Reported
QoI deltas are sonium vs Bempp surface traces (element centroids)
and total pressures at the exported evaluation points.

Usage:
    python3 bempp_rigid_cases.py [rigid_cases.json] [results.json]
"""

import json
import sys

import numpy as np

from bempp_crosscheck import relative_l2, solve_rigid_geometry

ETA_SIGN = -1.0


def subdivide_mesh(nodes, connectivity):
    """One uniform 1-to-4 triangle subdivision (welded midpoints)."""
    nodes = [list(node) for node in nodes]
    midpoints = {}

    def midpoint(a, b):
        key = (min(a, b), max(a, b))
        if key not in midpoints:
            midpoints[key] = len(nodes)
            nodes.append(
                [
                    0.5 * (nodes[a][axis] + nodes[b][axis])
                    for axis in range(3)
                ]
            )
        return midpoints[key]

    elements = []
    for a, b, c in connectivity:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        elements.extend(
            [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        )
    return nodes, elements


def main():
    case_path = sys.argv[1] if len(sys.argv) > 1 else "rigid_cases.json"
    results_path = (
        sys.argv[2] if len(sys.argv) > 2 else "bempp_rigid_cases_results.json"
    )
    with open(case_path) as handle:
        payload = json.load(handle)

    rows = []
    for entry in payload["cases"]:
        is_cube_pair = entry["name"] == "two_cubes_gap_h_0.10"
        args = (entry["frequency_hz"], payload["speed_of_sound_m_per_s"],
                entry["incident_direction"], entry["eval_points"])

        def solve_mesh(nodes, elements):
            if is_cube_pair:
                from bempp_close_gap import solve_cube_pair

                return solve_cube_pair(nodes, elements, *args)
            surface, field, _ = solve_rigid_geometry(nodes, elements, *args, ETA_SIGN)
            return surface, field, None

        bempp_surface, bempp_eval, diagnostics = solve_mesh(entry["nodes"], entry["connectivity"])
        sonium_surface = np.array(
            [complex(re, im) for re, im in entry["sonium_surface_pressure"]]
        )
        sonium_eval = np.array(
            [
                complex(re, im)
                for re, im in entry["sonium_total_pressure_at_eval_points"]
            ]
        )
        row = {
            "name": entry["name"],
            "frequency_hz": entry["frequency_hz"],
            "surface_delta_sonium_vs_bempp_rel_l2": relative_l2(
                sonium_surface, bempp_surface
            ),
            "eval_delta_sonium_vs_bempp_rel_l2": relative_l2(sonium_eval, bempp_eval),
            "max_eval_delta_sonium_vs_bempp": float(
                np.max(np.abs(sonium_eval - bempp_eval))
            ),
            "bempp_eval_total_pressure": [
                [float(value.real), float(value.imag)] for value in bempp_eval
            ],
        }
        if "gap" in entry["name"]:
            # Preserve the facets, physical gap and receiver positions.
            fine_nodes, fine_connectivity = subdivide_mesh(
                entry["nodes"], entry["connectivity"]
            )
            _fine_surface, fine_eval, fine_diagnostics = solve_mesh(fine_nodes, fine_connectivity)
            if is_cube_pair:
                row["reference_method"] = "P1 direct Galerkin, analytic inter-body Laplace double layer"
                row["quadrature_convergence"] = [diagnostics, fine_diagnostics]
            row["eval_delta_sonium_vs_bempp_refined_rel_l2"] = relative_l2(
                sonium_eval, fine_eval
            )
            row["bempp_refined_eval_total_pressure"] = [
                [float(value.real), float(value.imag)] for value in fine_eval
            ]
        rows.append(row)
        print(
            "{name} surfΔ={sd:.3e} evalΔ={ed:.3e} maxEvalΔ={md:.3e}".format(
                name=entry["name"],
                sd=row["surface_delta_sonium_vs_bempp_rel_l2"],
                ed=row["eval_delta_sonium_vs_bempp_rel_l2"],
                md=row["max_eval_delta_sonium_vs_bempp"],
            )
        )

    output = {
        "case": payload["case"],
        "bempp_cl_version": "0.4.2",
        "eta_sign": ETA_SIGN,
        "rows": rows,
    }
    with open(results_path, "w") as handle:
        json.dump(output, handle, indent=2)
    print(f"# wrote {results_path}")


if __name__ == "__main__":
    main()
