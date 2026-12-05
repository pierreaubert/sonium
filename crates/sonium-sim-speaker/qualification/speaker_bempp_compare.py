"""Independent Galerkin exterior radiation comparison for the frozen cabinet.

Run with Python from target/review-python:
python speaker_bempp_compare.py speaker-bempp-input.json result.json [--refine ...]
Uses the outgoing kernel, outward normals and combined-field signs calibrated
in crates/sonium-bem/qualification/bempp_crosscheck.py.
"""
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import bempp_cl.api as bempp
import numpy as np
import scipy.linalg
import scipy.sparse


def canonical_mesh(payload):
    raw_nodes = np.asarray(payload["nodes"])
    _, first, indices = np.unique(
        np.round(raw_nodes, 12), axis=0, return_index=True, return_inverse=True
    )
    nodes = raw_nodes[first]
    triangles = indices[payload["connectivity"]]
    assert np.max(np.abs(raw_nodes - nodes[indices])) <= 1e-12
    oriented = Counter((a, b) for i, j, k in triangles for a, b in ((i, j), (j, k), (k, i)))
    assert all(count == 1 and oriented[b, a] == 1 for (a, b), count in oriented.items())
    points = nodes[triangles]
    cross = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    assert np.min(np.linalg.norm(cross, axis=1)) > 0
    volume = float(np.sum(np.einsum("ij,ij->i", points[:, 0], cross)) / 6)
    assert abs(volume - 0.36 * 0.22 * 0.20) < 1e-12
    return nodes, triangles, volume


def even_split(nodes, triangles, regions):
    refined_nodes = nodes.tolist()
    edges = {}

    def midpoint(a, b):
        edge = tuple(sorted((a, b)))
        if edge not in edges:
            edges[edge] = len(refined_nodes)
            refined_nodes.append(((nodes[a] + nodes[b]) / 2).tolist())
        return edges[edge]

    refined_triangles = []
    for a, b, c in triangles:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        refined_triangles.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
    return np.asarray(refined_nodes), np.asarray(refined_triangles), np.repeat(regions, 4)


def complex_pairs(values):
    return np.column_stack([values.real, values.imag]).tolist()


def solve(payload, nodes, triangles, regions, order):
    begin = perf_counter()
    omega = 2 * np.pi * payload["frequency_hz"]
    k = omega / payload["speed_of_sound"]
    eta = -1 / k
    i_omega_rho = 1j * omega * payload["air_density"]
    admittance = complex(*payload["cabinet_outward_velocity_admittance"])
    boundary = bempp.operators.boundary
    potential = bempp.operators.potential.helmholtz
    config = bempp.DefaultParameters()
    config.quadrature.regular = order
    config.quadrature.singular = order
    grid = bempp.Grid(nodes.T.copy(), triangles.T.copy())
    pressure_space = bempp.function_space(grid, "P", 1)
    velocity_space = bempp.function_space(grid, "DP", 1)
    p_indices = pressure_space.local2global
    q_indices = velocity_space.local2global
    assert p_indices.shape == q_indices.shape == (len(triangles), 3)
    assert np.array_equal(p_indices, triangles)
    assert len(np.unique(q_indices)) == velocity_space.global_dof_count
    velocity_coefficients = np.zeros(velocity_space.global_dof_count, complex)
    velocity_coefficients[q_indices[regions == "woofer"]] = payload["woofer_outward_peak_velocity_m_per_s"]
    normal_derivative_drive = i_omega_rho * velocity_coefficients
    # q = q_drive + Y * i omega rho * p on the wall, with discontinuities
    # retained at the source patch boundaries by the DP1 Neumann trace.
    coupling = scipy.sparse.coo_matrix(
        (
            np.repeat(i_omega_rho * admittance * (regions == "cabinet"), 3),
            (q_indices.ravel(), p_indices.ravel()),
        ),
        shape=(velocity_space.global_dof_count, pressure_space.global_dof_count),
    ).tocsc()
    args = {"parameters": config, "device_interface": "numba"}
    hel = boundary.helmholtz
    identity = boundary.sparse.identity(pressure_space, pressure_space, pressure_space)
    trace_identity = boundary.sparse.identity(velocity_space, pressure_space, pressure_space)
    # For p = D p - S q, the two exterior trace equations are
    # (I/2-D) p = -S q and T p = -(I/2+D') q.
    def dense(operator, label):
        print(f"assembling {label}", flush=True)
        return np.asarray(operator.weak_form().to_dense())

    left = (
        0.5 * dense(identity, "identity")
        - dense(hel.double_layer(pressure_space, pressure_space, pressure_space, k, **args), "D")
        - 1j * eta * dense(hel.hypersingular(pressure_space, pressure_space, pressure_space, k, **args), "T")
    )
    prescribed = (
        -dense(hel.single_layer(velocity_space, pressure_space, pressure_space, k, **args), "S")
        + 1j * eta * (
            0.5 * dense(trace_identity, "mixed identity")
            + dense(hel.adjoint_double_layer(velocity_space, pressure_space, pressure_space, k, **args), "D'")
        )
    )
    lhs = left - prescribed @ coupling
    rhs = prescribed @ normal_derivative_drive
    trace = scipy.linalg.solve(lhs, rhs)
    residual = np.linalg.norm(lhs @ trace - rhs) / np.linalg.norm(rhs)
    q = normal_derivative_drive + coupling @ trace
    pgf = bempp.GridFunction(pressure_space, coefficients=trace)
    qgf = bempp.GridFunction(velocity_space, coefficients=q)
    points = np.asarray(payload["receiver_positions_m"]).T.copy()
    pressure = np.asarray(
        potential.double_layer(pressure_space, points, k, **args) * pgf
        - potential.single_layer(velocity_space, points, k, **args) * qgf
    ).ravel()
    spl = 20 * np.log10(np.abs(pressure) / np.sqrt(2) / 20e-6)
    sonium = np.array([complex(*p) for p in payload["sonium_pressure_peak_pa"]])
    reference = np.asarray(payload["sonium_spl_db"])
    summary = {
        "panels": len(triangles), "vertices": len(nodes), "quadrature_order_regular_and_singular": order,
        "relative_linear_residual": float(residual), "elapsed_seconds": perf_counter() - begin,
        "bempp_pressure_peak_pa": complex_pairs(pressure), "bempp_spl_db": spl.tolist(),
        "bempp_minus_sonium_spl_db": (spl - reference).tolist(),
        "relative_complex_field_difference_vs_coarse_sonium": float(np.linalg.norm(pressure-sonium)/np.linalg.norm(sonium)),
        "loaded_woofer_area_m2": float(np.sum(grid.volumes[regions == "woofer"])),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refine", action="count", default=0, help="refine once per occurrence")
    parser.add_argument("--orders", default="4,6")
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    nodes, triangles, volume = canonical_mesh(payload)
    regions = np.asarray(payload["regions"])
    orders = [int(item) for item in args.orders.split(",")]
    result = {
        "bempp_cl_version": version("bempp-cl"), "fixture": str(args.input),
        "volume_m3": volume, "closed_oriented_edges": True,
        "time_convention": "exp(-i omega t)", "outgoing_kernel": "exp(+i k r)",
        "eta_times_k": -1, "rows": [],
    }

    def run(points, elements, labels, order):
        summary = solve(payload, points, elements, labels, order)
        result["rows"].append(summary)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"panels={len(elements)} order={order} H0={summary['bempp_spl_db'][0]:.6f} H180={summary['bempp_spl_db'][18]:.6f} residual={summary['relative_linear_residual']:.2e}", flush=True)

    for order in orders:
        run(nodes, triangles, regions, order)
    for _ in range(args.refine):
        nodes, triangles, regions = even_split(nodes, triangles, regions)
        run(nodes, triangles, regions, orders[-1])


if __name__ == "__main__":
    main()
