#!/usr/bin/env python3
"""External BEM cross-check for sonium-bem (Phase C1, muse-20261031.md).

Solves the identical rigid-sphere scattering case exported by
``examples/bem_qualification_probe.rs export-crosscheck`` with the
independent Bempp-cl Galerkin BEM library (no shared code with
sonium: different discretization family, kernels, quadrature and
linear algebra), and compares quantities of interest three ways:
sonium vs Bempp, each against the analytic Mie series computed here
with SciPy.

Case: rigid sphere a = 0.2 m, 320 constant panels (icosphere
subdivision 2), unit plane wave exp(i k z), Burton--Miller /
combined-field formulation on both sides, ka in {0.5, 1, pi, 4.4934}
-- the last two are interior Dirichlet eigenfrequencies of the
sphere, i.e. fictitious frequencies of the plain formulation.

Usage:
    python3 bempp_crosscheck.py [crosscheck_case.json] [results.json]

Requires: bempp-cl, numpy, scipy (tested with bempp-cl 0.4.2).
Both codes use the exp(-i w t) convention with outgoing factor
exp(+i k r); the script verifies the combined-field sign choices
empirically against Mie at ka = 0.5 before trusting them at the
eigenfrequencies.
"""

import json
import sys

import numpy as np
from scipy.special import eval_legendre, spherical_jn, spherical_yn

import bempp_cl.api as bempp


@bempp.real_callable
def _probe_x(x, normal, domain_index, result):
    result[0] = x[0]


@bempp.real_callable
def _probe_y(x, normal, domain_index, result):
    result[0] = x[1]


@bempp.real_callable
def _probe_z(x, normal, domain_index, result):
    result[0] = x[2]


def dof_coordinates(space):
    """Physical coordinates of a space's dofs, via linear probes."""
    return np.column_stack(
        [
            bempp.GridFunction(space, fun=probe).coefficients
            for probe in (_probe_x, _probe_y, _probe_z)
        ]
    )


def element_centroid_values_from_mesh(nodes, connectivity, space, coefficients):
    """P1 nodal coefficients -> per-element centroid values."""
    coords = dof_coordinates(space)
    lookup = {
        tuple(np.round(coord, 9)): index for index, coord in enumerate(coords)
    }
    nodes = np.asarray(nodes, dtype=float)
    connectivity = np.asarray(connectivity, dtype=int)
    values = np.empty(len(connectivity), dtype=complex)
    for element, vertices in enumerate(connectivity):
        dofs = [lookup[tuple(np.round(nodes[v], 9))] for v in vertices]
        values[element] = np.mean(coefficients[dofs])
    return values


def element_centroid_values(case, space, coefficients):
    return element_centroid_values_from_mesh(
        case["nodes"], case["connectivity"], space, coefficients
    )


def mie_total_pressure(k, a, r, theta, n_terms=60):
    """Total pressure for a rigid sphere, incident exp(i k z)."""
    cos_theta = np.cos(theta)
    total = np.zeros(np.broadcast(r, theta).shape, dtype=complex)
    ka = k * a
    kr = k * np.asarray(r, dtype=float)
    for n in range(n_terms):
        jn_a = spherical_jn(n, ka, derivative=True)
        hn_a = jn_a + 1j * spherical_yn(n, ka, derivative=True)
        coeff = jn_a / hn_a
        radial = spherical_jn(n, kr) - coeff * (
            spherical_jn(n, kr) + 1j * spherical_yn(n, kr)
        )
        total = total + (2 * n + 1) * (1j**n) * radial * eval_legendre(n, cos_theta)
    return total


def build_grid(case):
    vertices = np.asarray(case["nodes"], dtype=float).T.copy()
    elements = np.asarray(case["connectivity"], dtype=int).T.copy()
    return bempp.Grid(vertices, elements)


def subdivided_potential_evaluation(
    nodes,
    connectivity,
    nodal_dirichlet_scattered,
    eval_points,
    wavenumber,
    direction,
    separation_ratio=3.0,
):
    """Evaluate rigid-scattering potentials on an adaptively split mesh.

    Bempp's potential operators use whole-panel rules, which are
    inaccurate for evaluation points much closer than one panel
    size (the same failure mode sonium fixed in its evaluator).
    For such points this builds a DP0 mesh in which panels near an
    evaluation point are recursively split until
    distance/subpanel-size >= separation_ratio (depth cap 8), samples the P1
    scattered Dirichlet trace and the analytic incident Neumann
    trace at subpanel centroids, and evaluates
    ``D[u_scat] + S[q_inc]`` on that composite mesh. Returns
    ``None`` when every point is well separated.
    """
    nodes = np.asarray(nodes, dtype=float)
    connectivity = np.asarray(connectivity, dtype=int)
    eval_points = np.asarray(eval_points, dtype=float)
    centroids = nodes[connectivity].mean(axis=1)
    edges = np.linalg.norm(
        nodes[connectivity[:, [1, 2, 0]]] - nodes[connectivity], axis=2
    )
    mean_h = float(np.mean(np.max(edges, axis=1)))
    distances = np.linalg.norm(
        centroids[:, None, :] - eval_points[None, :, :], axis=2
    )
    min_distance = float(np.min(distances))
    if min_distance >= separation_ratio * mean_h:
        return None

    direction = np.asarray(direction, dtype=float)
    sub_vertices = []
    sub_elements = []
    sub_dirichlet = []
    sub_neumann = []

    def add_triangle(points, values, normal, depth):
        centroid = np.mean(points, axis=0)
        size = max(
            np.linalg.norm(points[1] - points[0]),
            np.linalg.norm(points[2] - points[1]),
            np.linalg.norm(points[0] - points[2]),
        )
        nearest = np.min(np.linalg.norm(eval_points - centroid, axis=1))
        if depth < 8 and nearest < separation_ratio * size:
            mid01 = 0.5 * (points[0] + points[1])
            mid12 = 0.5 * (points[1] + points[2])
            mid20 = 0.5 * (points[2] + points[0])
            val01 = 0.5 * (values[0] + values[1])
            val12 = 0.5 * (values[1] + values[2])
            val20 = 0.5 * (values[2] + values[0])
            for sub_points, sub_values in (
                ([points[0], mid01, mid20], [values[0], val01, val20]),
                ([mid01, points[1], mid12], [val01, values[1], val12]),
                ([mid20, mid12, points[2]], [val20, val12, values[2]]),
                ([mid01, mid12, mid20], [val01, val12, val20]),
            ):
                add_triangle(
                    np.asarray(sub_points), np.asarray(sub_values), normal, depth + 1
                )
            return
        base = len(sub_vertices)
        sub_vertices.extend(points)
        sub_elements.append([base, base + 1, base + 2])
        sub_dirichlet.append(np.mean(values))
        phase = np.exp(1j * wavenumber * float(direction @ centroid))
        sub_neumann.append(1j * wavenumber * float(direction @ normal) * phase)

    for element in connectivity:
        points = nodes[element]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        norm = np.linalg.norm(normal)
        if norm == 0.0:
            continue
        add_triangle(points, nodal_dirichlet_scattered[element], normal / norm, 0)

    sub_grid = bempp.Grid(
        np.asarray(sub_vertices, dtype=float).T.copy(),
        np.asarray(sub_elements, dtype=int).T.copy(),
    )
    sub_space = bempp.function_space(sub_grid, "DP", 0)
    points_t = eval_points.T.copy()
    slp_pot = bempp.operators.potential.helmholtz.single_layer(
        sub_space, points_t, wavenumber
    )
    dlp_pot = bempp.operators.potential.helmholtz.double_layer(
        sub_space, points_t, wavenumber
    )
    dirichlet_gf = bempp.GridFunction(
        sub_space, coefficients=np.asarray(sub_dirichlet)
    )
    neumann_gf = bempp.GridFunction(sub_space, coefficients=np.asarray(sub_neumann))
    scattered = np.asarray(dlp_pot * dirichlet_gf + slp_pot * neumann_gf).ravel()
    incident = np.exp(1j * wavenumber * (eval_points @ direction))
    return scattered + incident


def relative_l2(values, reference):
    return float(
        np.linalg.norm(np.asarray(values) - np.asarray(reference))
        / max(np.linalg.norm(reference), 1e-300)
    )


def solve_bempp(case, ka, eta_sign):
    """Combined-field solve for the surface (Dirichlet) trace.

    Unknown x = total pressure on the surface (P1). With
    u_inc = exp(i k z), g = d(u_inc)/dn, and rigid data
    d(u_scat)/dn = -g, the Dirichlet and Neumann trace identities
    for the scattered field combine (Burton--Miller style) to

        [(1/2 I - D) - i eta T] x
            = [(1/2 I - D) - i eta T] u_inc + S g - i eta (1/2 I + D') g

    with eta = eta_sign / k. eta_sign = 0 gives the plain
    (Dirichlet-trace) formulation.

    Sign note: Bempp's hypersingular and adjoint-double-layer
    operators carry the opposite sign to the Colton--Kress
    convention used to derive this combination in textbooks. The
    signs above were calibrated empirically: applied to the exact
    Mie traces at ka = 0.5, the Bempp operators satisfy
    ds = 1/2 ds + D ds - S ns (residual 8e-3) and
    ns = -T ds + 1/2 ns - D' ns (residual 7.5e-3), from which the
    combined equation above follows.
    """
    a = case["radius_m"]
    c = case["speed_of_sound_m_per_s"]
    frequency = ka * c / (2.0 * np.pi * a)
    return solve_rigid_geometry(
        case["nodes"],
        case["connectivity"],
        frequency,
        c,
        [0.0, 0.0, 1.0],
        case["eval_points"],
        eta_sign,
    )


def solve_rigid_geometry(
    nodes,
    connectivity,
    frequency,
    speed_of_sound,
    direction,
    eval_points,
    eta_sign,
):
    """Combined-field rigid scattering solve on an arbitrary triangle mesh."""
    k = 2.0 * np.pi * frequency / speed_of_sound
    direction = np.asarray(direction, dtype=float)
    d0, d1, d2 = (float(direction[0]), float(direction[1]), float(direction[2]))

    vertices = np.asarray(nodes, dtype=float).T.copy()
    elements = np.asarray(connectivity, dtype=int).T.copy()
    grid = bempp.Grid(vertices, elements)
    # Continuous P1 for every space: Bempp's hypersingular
    # operator requires p1_discontinuous shapesets for both its
    # domain and its dual, and one space throughout keeps the
    # combined system square. Surface values are compared at
    # element centroids (mean of the element's vertex values).
    space = bempp.function_space(grid, "P", 1)

    identity = bempp.operators.boundary.sparse.identity(space, space, space)
    slp = bempp.operators.boundary.helmholtz.single_layer(space, space, space, k)
    dlp = bempp.operators.boundary.helmholtz.double_layer(space, space, space, k)
    adlp = bempp.operators.boundary.helmholtz.adjoint_double_layer(
        space, space, space, k
    )
    hyp = bempp.operators.boundary.helmholtz.hypersingular(space, space, space, k)

    @bempp.complex_callable
    def incident(x, normal, domain_index, result):
        result[0] = np.exp(1j * k * (d0 * x[0] + d1 * x[1] + d2 * x[2]))

    @bempp.complex_callable
    def incident_neumann(x, normal, domain_index, result):
        result[0] = (
            1j
            * k
            * (d0 * normal[0] + d1 * normal[1] + d2 * normal[2])
            * np.exp(1j * k * (d0 * x[0] + d1 * x[1] + d2 * x[2]))
        )

    u_inc = bempp.GridFunction(space, fun=incident)
    g_inc = bempp.GridFunction(space, fun=incident_neumann)

    eta = eta_sign / k
    lhs = 0.5 * identity - dlp - 1j * eta * hyp
    rhs = (lhs * u_inc) + (slp * g_inc) - 1j * eta * ((0.5 * identity + adlp) * g_inc)

    x_gf = bempp.linalg.lu(lhs, rhs)

    # Scattered-field Cauchy data: Dirichlet trace x - u_inc,
    # Neumann trace -g. Representation formula (exterior):
    # u_scat = D[u_scat_trace] - S[d u_scat/dn] = D[x-u_inc] + S[g].
    points = np.asarray(eval_points, dtype=float).T.copy()
    slp_pot = bempp.operators.potential.helmholtz.single_layer(space, points, k)
    dlp_pot = bempp.operators.potential.helmholtz.double_layer(space, points, k)
    scat_trace = bempp.GridFunction(
        space, coefficients=x_gf.coefficients - u_inc.coefficients
    )
    scattered = np.asarray(dlp_pot * scat_trace + slp_pot * g_inc).ravel()
    incident_at_points = np.exp(
        1j * k * (d0 * points[0, :] + d1 * points[1, :] + d2 * points[2, :])
    )
    total_at_points = scattered + incident_at_points
    # Near-surface evaluation points need composite (subdivided)
    # potential evaluation; see subdivided_potential_evaluation.
    dof_coords = dof_coordinates(space)
    node_lookup = {
        tuple(np.round(node, 9)): index
        for index, node in enumerate(np.asarray(nodes, dtype=float))
    }
    dof_to_node = np.array(
        [node_lookup[tuple(np.round(coord, 9))] for coord in dof_coords]
    )
    nodal_scattered = np.empty_like(scat_trace.coefficients)
    nodal_scattered[dof_to_node] = scat_trace.coefficients
    composite = subdivided_potential_evaluation(
        nodes,
        connectivity,
        nodal_scattered,
        np.asarray(eval_points, dtype=float),
        k,
        direction,
    )
    if composite is not None:
        total_at_points = composite
    centroid_values = element_centroid_values_from_mesh(
        nodes, connectivity, space, x_gf.coefficients
    )
    return centroid_values, total_at_points, k


def main():
    case_path = sys.argv[1] if len(sys.argv) > 1 else "crosscheck_case.json"
    results_path = sys.argv[2] if len(sys.argv) > 2 else "bempp_crosscheck_results.json"
    with open(case_path) as handle:
        case = json.load(handle)

    # Verify the P1 dof-to-node mapping before any physics
    # comparison relies on element ordering: the linear probe's
    # centroid values must reproduce the exported centers.
    grid = build_grid(case)
    probe_space = bempp.function_space(grid, "P", 1)
    probe_values = dof_coordinates(probe_space)
    probe_coefficients = (
        probe_values[:, 0] + 2.0 * probe_values[:, 1] + 3.0 * probe_values[:, 2]
    )
    grouped = element_centroid_values(case, probe_space, probe_coefficients)
    centers = np.asarray(case["element_centers"], dtype=float)
    expected = centers[:, 0] + 2.0 * centers[:, 1] + 3.0 * centers[:, 2]
    grouping_error = np.max(np.abs(grouped - expected))
    assert grouping_error < 1e-9, f"P1 dof mapping mismatch: {grouping_error:.3e}"
    print(f"# P1 dof mapping verified (max deviation {grouping_error:.2e})")
    a = case["radius_m"]
    theta_centers = np.arccos(np.clip(centers[:, 2] / a, -1.0, 1.0))
    eval_points = np.asarray(case["eval_points"], dtype=float)
    eval_r = np.linalg.norm(eval_points, axis=1)
    eval_theta = np.arccos(np.clip(eval_points[:, 2] / eval_r, -1.0, 1.0))

    # Formulation selection against Mie: the correct combined-field
    # coupling must reproduce Mie to discretization accuracy both
    # at ka = 0.5 and at the interior eigenfrequency ka = pi
    # (where unique solvability actually bites). The plain
    # formulation (eta = 0) is included as a control.
    selection = {}
    for eta_sign in (1.0, -1.0, 0.0):
        errors = []
        for ka_probe in (0.5, float(np.pi)):
            surface, _total, k = solve_bempp(case, ka_probe, eta_sign)
            mie_surface = mie_total_pressure(k, a, a, theta_centers)
            errors.append(relative_l2(surface, mie_surface))
        selection[eta_sign] = errors
    chosen = min((1.0, -1.0), key=lambda s: max(selection[s]))
    print(f"# formulation check (surface rel L2 vs Mie at ka=0.5, pi): {selection}")
    print(f"# chosen combined-field coupling sign: eta = {chosen:+.0f}/k")

    rows = []
    for entry in case["cases"]:
        ka = entry["ka"]
        frequency = entry["frequency_hz"]
        k = 2.0 * np.pi * frequency / case["speed_of_sound_m_per_s"]
        sonium_surface = np.array(
            [complex(re, im) for re, im in entry["sonium_surface_pressure"]]
        )
        sonium_eval = np.array(
            [complex(re, im) for re, im in entry["sonium_total_pressure_at_eval_points"]]
        )
        bempp_surface, bempp_eval, _ = solve_bempp(case, ka, chosen)
        mie_surface = mie_total_pressure(k, a, a, theta_centers)
        mie_eval = mie_total_pressure(k, a, eval_r, eval_theta)
        row = {
            "ka": ka,
            "surface_delta_sonium_vs_bempp_rel_l2": relative_l2(
                sonium_surface, bempp_surface
            ),
            "eval_delta_sonium_vs_bempp_rel_l2": relative_l2(sonium_eval, bempp_eval),
            "surface_err_sonium_vs_mie_rel_l2": relative_l2(sonium_surface, mie_surface),
            "surface_err_bempp_vs_mie_rel_l2": relative_l2(bempp_surface, mie_surface),
            "eval_err_sonium_vs_mie_rel_l2": relative_l2(sonium_eval, mie_eval),
            "eval_err_bempp_vs_mie_rel_l2": relative_l2(bempp_eval, mie_eval),
            "max_eval_delta_sonium_vs_bempp": float(
                np.max(np.abs(sonium_eval - bempp_eval))
            ),
        }
        rows.append(row)
        print(
            "ka={ka:.4f} surfΔ={sd:.3e} evalΔ={ed:.3e} "
            "surfMie(sonium={ss:.3e}, bempp={sb:.3e}) "
            "evalMie(sonium={es:.3e}, bempp={eb:.3e})".format(
                ka=ka,
                sd=row["surface_delta_sonium_vs_bempp_rel_l2"],
                ed=row["eval_delta_sonium_vs_bempp_rel_l2"],
                ss=row["surface_err_sonium_vs_mie_rel_l2"],
                sb=row["surface_err_bempp_vs_mie_rel_l2"],
                es=row["eval_err_sonium_vs_mie_rel_l2"],
                eb=row["eval_err_bempp_vs_mie_rel_l2"],
            )
        )

    payload = {
        "case": case["case"],
        "bempp_cl_version": "0.4.2",
        "formulation_check_surface_rel_l2_vs_mie_at_ka_0.5_and_pi": {
            str(sign): value for sign, value in selection.items()
        },
        "chosen_eta_sign": chosen,
        "rows": rows,
    }
    with open(results_path, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(f"# wrote {results_path}")


if __name__ == "__main__":
    main()
