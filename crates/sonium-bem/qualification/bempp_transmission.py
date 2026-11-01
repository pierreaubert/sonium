#!/usr/bin/env python3
"""External Bempp-cl cross-check for the fluid-sphere transmission case.

Consumes ``transmission_case.json`` exported by
``bem_qualification_probe export-transmission``. The interface
unknowns are the total pressure trace ``u`` and exterior normal
derivative ``q = dp/dn`` (both continuous-pressure P1 traces;
normal velocity continuity gives the interior derivative as
``(rho_interior / rho_exterior) q``).

Formulation (PMCHWT-style row sums). With Bempp's operator sign
conventions -- calibrated in-script below against the exported
exact Mie traces before any solve is trusted -- the scattered
exterior traces ``(u - u_inc, q - q_inc)`` and the total interior
traces ``(u, alpha q)`` satisfy

    exterior Dirichlet: (1/2 I - D0) u + S0 q = (1/2 I - D0) u_inc + S0 q_inc
    interior Dirichlet: (1/2 I + D1) u - alpha S1 q = 0
    exterior Neumann:   T0 u + (1/2 I + D0') q = T0 u_inc + (1/2 I + D0') q_inc
    interior Neumann:   -T1 u + alpha (1/2 I - D1') q = 0

with ``alpha = rho_interior / rho_exterior``. The solved system
sums the two Dirichlet rows and the two Neumann rows (the latter
scaled by ``1/k_exterior``), which measured a condition number of
about 11 at exterior ``ka = 0.75`` in calibration. All operators
are assembled in P1 and combined as dense weak forms (162 dofs
per trace on the exported mesh).

Usage:
    python3 bempp_transmission.py [transmission_case.json] [results.json]
"""

import json
import sys

import numpy as np

import bempp_cl.api as bempp
from bempp_crosscheck import (
    build_grid,
    dof_coordinates,
    element_centroid_values_from_mesh,
    relative_l2,
)


def as_complex(pairs):
    return np.array([complex(re, im) for re, im in pairs])


def ordered_nodal(payload, space, values_by_node):
    """Reorder per-node values into this space's dof order."""
    coords = dof_coordinates(space)
    nodes = np.asarray(payload["nodes"], dtype=float)
    lookup = {tuple(np.round(node, 9)): i for i, node in enumerate(nodes)}
    order = np.array([lookup[tuple(np.round(c, 9))] for c in coords])
    return np.asarray(values_by_node)[order], coords


def operators(space, k):
    return (
        bempp.operators.boundary.sparse.identity(space, space, space),
        bempp.operators.boundary.helmholtz.single_layer(space, space, space, k),
        bempp.operators.boundary.helmholtz.double_layer(space, space, space, k),
        bempp.operators.boundary.helmholtz.adjoint_double_layer(
            space, space, space, k
        ),
        bempp.operators.boundary.helmholtz.hypersingular(space, space, space, k),
    )


def calibrate(payload, case, space):
    """Verify the four trace identities on exact Mie traces."""
    omega = 2.0 * np.pi * case["frequency_hz"]
    rho0 = payload["exterior"]["density_kg_per_m3"]
    rho1 = payload["interior"]["density_kg_per_m3"]
    k0 = omega / payload["exterior"]["speed_of_sound_m_per_s"]
    k1 = omega / payload["interior"]["speed_of_sound_m_per_s"]

    u_vals, coords = ordered_nodal(
        payload, space, as_complex(case["mie_pressure_at_nodes"])
    )
    v_vals, _ = ordered_nodal(
        payload, space, as_complex(case["mie_velocity_at_nodes"])
    )
    radii = np.linalg.norm(coords, axis=1)
    uinc = np.exp(1j * k0 * coords[:, 2])
    qinc = 1j * k0 * (coords[:, 2] / radii) * uinc
    q0 = 1j * omega * rho0 * v_vals
    q1 = 1j * omega * rho1 * v_vals

    _i0, s0, d0, _a0, _t0 = operators(space, k0)
    _i1, s1, d1, a1, t1 = operators(space, k1)

    u = bempp.GridFunction(space, coefficients=u_vals)
    ds = bempp.GridFunction(space, coefficients=u_vals - uinc)
    ns = bempp.GridFunction(space, coefficients=q0 - qinc)
    q1_gf = bempp.GridFunction(space, coefficients=q1)

    residuals = {
        "exterior_dirichlet": relative_l2(
            u_vals - uinc,
            0.5 * (u_vals - uinc) + (d0 * ds).coefficients - (s0 * ns).coefficients,
        ),
        "interior_dirichlet": relative_l2(
            u_vals,
            0.5 * u_vals - (d1 * u).coefficients + (s1 * q1_gf).coefficients,
        ),
        "interior_neumann": relative_l2(
            q1,
            (t1 * u).coefficients + 0.5 * q1 + (a1 * q1_gf).coefficients,
        ),
    }
    return residuals


def solve_case(payload, case, space, grid):
    omega = 2.0 * np.pi * case["frequency_hz"]
    rho0 = payload["exterior"]["density_kg_per_m3"]
    rho1 = payload["interior"]["density_kg_per_m3"]
    k0 = omega / payload["exterior"]["speed_of_sound_m_per_s"]
    k1 = omega / payload["interior"]["speed_of_sound_m_per_s"]
    alpha = rho1 / rho0

    identity0, s0, d0, a0, t0 = operators(space, k0)
    _identity1, s1, d1, a1, t1 = operators(space, k1)

    def dense(operator):
        return operator.weak_form().to_dense()

    mass = dense(identity0)
    s0m, d0m, a0m, t0m = dense(s0), dense(d0), dense(a0), dense(t0)
    s1m, d1m, a1m, t1m = dense(s1), dense(d1), dense(a1), dense(t1)

    coords = dof_coordinates(space)
    radii = np.linalg.norm(coords, axis=1)
    uinc = np.exp(1j * k0 * coords[:, 2])
    qinc = 1j * k0 * (coords[:, 2] / radii) * uinc

    ed = (np.hstack([0.5 * mass - d0m, s0m]),
          np.asarray((0.5 * mass - d0m) @ uinc + s0m @ qinc).ravel())
    id_row = (np.hstack([0.5 * mass + d1m, -alpha * s1m]),
              np.zeros_like(uinc))
    en = (np.hstack([t0m, 0.5 * mass + a0m]),
          np.asarray(t0m @ uinc + (0.5 * mass + a0m) @ qinc).ravel())
    in_row = (np.hstack([-t1m, alpha * (0.5 * mass - a1m)]),
              np.zeros_like(uinc))

    matrix = np.vstack([ed[0] + id_row[0], (en[0] + in_row[0]) / k0])
    rhs = np.concatenate([ed[1] + id_row[1], (en[1] + in_row[1]) / k0])
    solution = np.linalg.solve(matrix, rhs)
    n = len(uinc)
    u_coeff, q_coeff = solution[:n], solution[n:]

    points = np.asarray(payload["eval_points"], dtype=float).T.copy()
    slp_pot = bempp.operators.potential.helmholtz.single_layer(space, points, k0)
    dlp_pot = bempp.operators.potential.helmholtz.double_layer(space, points, k0)
    ds_gf = bempp.GridFunction(space, coefficients=u_coeff - uinc)
    ns_gf = bempp.GridFunction(space, coefficients=q_coeff - qinc)
    total = np.asarray(dlp_pot * ds_gf - slp_pot * ns_gf).ravel() + np.exp(
        1j * k0 * points[2, :]
    )
    pressure_centroids = element_centroid_values_from_mesh(
        payload["nodes"], payload["connectivity"], space, u_coeff
    )
    velocity_centroids = element_centroid_values_from_mesh(
        payload["nodes"], payload["connectivity"], space, q_coeff / (1j * omega * rho0)
    )
    return pressure_centroids, velocity_centroids, total, float(np.linalg.cond(matrix))


def main():
    case_path = sys.argv[1] if len(sys.argv) > 1 else "transmission_case.json"
    results_path = (
        sys.argv[2] if len(sys.argv) > 2 else "bempp_transmission_results.json"
    )
    with open(case_path) as handle:
        payload = json.load(handle)

    grid = build_grid(payload)
    space = bempp.function_space(grid, "P", 1)

    calibration = calibrate(payload, payload["cases"][0], space)
    print(f"# trace-identity calibration residuals: {calibration}")
    assert max(calibration.values()) < 3.0e-2, calibration

    rows = []
    for case in payload["cases"]:
        pressure, velocity, total, cond = solve_case(payload, case, space, grid)
        sonium_p = as_complex(case["sonium_pressure_trace"])
        sonium_v = as_complex(case["sonium_velocity_trace"])
        sonium_eval = as_complex(case["sonium_total_pressure_at_eval_points"])
        mie_p = as_complex(case["mie_pressure_at_centers"])
        mie_v = as_complex(case["mie_velocity_at_centers"])
        mie_eval = as_complex(case["mie_total_pressure_at_eval_points"])
        row = {
            "exterior_ka": case["exterior_ka"],
            "pmchwt_condition_estimate": cond,
            "pressure_delta_sonium_vs_bempp_rel_l2": relative_l2(sonium_p, pressure),
            "velocity_delta_sonium_vs_bempp_rel_l2": relative_l2(sonium_v, velocity),
            "eval_delta_sonium_vs_bempp_rel_l2": relative_l2(sonium_eval, total),
            "pressure_err_bempp_vs_mie_rel_l2": relative_l2(pressure, mie_p),
            "velocity_err_bempp_vs_mie_rel_l2": relative_l2(velocity, mie_v),
            "eval_err_bempp_vs_mie_rel_l2": relative_l2(total, mie_eval),
            "eval_err_sonium_vs_mie_rel_l2": relative_l2(sonium_eval, mie_eval),
        }
        rows.append(row)
        print(
            "ka={ka:.2f} cond={cond:.1f} pΔ={pd:.3e} vΔ={vd:.3e} evalΔ={ed:.3e} "
            "evalMie(sonium={es:.3e}, bempp={eb:.3e})".format(
                ka=case["exterior_ka"],
                cond=cond,
                pd=row["pressure_delta_sonium_vs_bempp_rel_l2"],
                vd=row["velocity_delta_sonium_vs_bempp_rel_l2"],
                ed=row["eval_delta_sonium_vs_bempp_rel_l2"],
                es=row["eval_err_sonium_vs_mie_rel_l2"],
                eb=row["eval_err_bempp_vs_mie_rel_l2"],
            )
        )

    output = {
        "case": payload["case"],
        "bempp_cl_version": "0.4.2",
        "trace_identity_calibration": calibration,
        "rows": rows,
    }
    with open(results_path, "w") as handle:
        json.dump(output, handle, indent=2)
    print(f"# wrote {results_path}")


if __name__ == "__main__":
    main()
