"""P1 Galerkin reference for the rigid, disjoint cube pair at kL = 2.

At this nonresonant frequency the exterior total trace satisfies
(1/2 I - D_k) p = p_inc. Across the gap, Bempp's ordinary product
quadrature under-resolves D_0. Integrate that static kernel analytically
in the source triangle; leave D_k - D_0 and both self blocks to Bempp.
"""

import bempp_cl.api as bempp
from bempp_cl.api.integration.triangle_gauss import rule
from numba import njit, prange
import numpy as np
from scipy.linalg import solve

from bempp_crosscheck import dof_coordinates, subdivided_potential_evaluation


@njit
def _static_panel(target, vertices, normal, jacobian, lengths, gradients, edge_projections):
    """Integral of the Laplace double layer times each linear shape function."""
    offset = target - vertices[0]
    distance = np.dot(offset, normal)
    if distance == 0.0:
        return np.zeros(3)

    radii = np.array([np.linalg.norm(target - vertices[j]) for j in range(3)])
    denominator = radii.prod()
    edge_integrals = np.empty(3)
    for j in range(3):
        h = (j + 1) % 3
        vertex_dot = 0.5 * (radii[j]**2 + radii[h]**2 - lengths[j]**2)
        denominator += vertex_dot * radii[(j + 2) % 3]
        edge_integrals[j] = np.log1p(2 * lengths[j] / (radii[j] + radii[h] - lengths[j]))

    # Integral of distance/r^3 is the signed solid angle. For the linear
    # remainder, integration by parts leaves an integral of 1/r on each edge.
    angle = 2 * np.arctan2(distance * jacobian, denominator)
    shape_at_projection = gradients @ offset
    shape_at_projection[0] += 1
    return (angle * shape_at_projection - distance * (edge_projections @ edge_integrals)) / (4 * np.pi)


@njit(parallel=True)
def _test_panels(targets, weights, shapes, vertices, connectivity, node_count,
                 normals, jacobians, lengths, gradients, projections):
    # Assemble element rows in parallel before scattering shared target DOFs.
    blocks = np.zeros((len(targets), 3, node_count))
    for t in prange(len(targets)):
        for q in range(len(weights)):
            for s in range(len(vertices)):
                potentials = _static_panel(targets[t, q], vertices[s], normals[s], jacobians[s],
                                           lengths[s], gradients[s], projections[s])
                for i in range(3):
                    for j in range(3):
                        blocks[t, i, connectivity[s, j]] += weights[q] * shapes[q, i] * potentials[j]
    return blocks


def _cross_block(nodes, sources, targets, order):
    xy, weights = rule(order)
    shapes = np.ascontiguousarray(np.column_stack((1 - xy[0] - xy[1], xy[0], xy[1])))
    vertices = nodes[sources]
    edges = np.roll(vertices, -1, axis=1) - vertices
    normals = np.cross(edges[:, 0], -edges[:, 2])
    jacobians = np.linalg.norm(normals, axis=1)
    normals /= jacobians[:, None]
    lengths = np.linalg.norm(edges, axis=2)
    outward = np.cross(edges / lengths[:, :, None], normals[:, None, :])
    gradients = np.cross(normals[:, None, :], np.roll(edges, -1, axis=1)) / jacobians[:, None, None]
    projections = gradients @ outward.transpose(0, 2, 1)

    faces = nodes[targets]
    target_jacobians = np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    blocks = _test_panels(shapes @ faces, weights, shapes, vertices, sources, len(nodes),
                          normals, jacobians, lengths, gradients, projections)
    matrix = np.zeros((len(nodes), len(nodes)))
    for i in range(3):
        np.add.at(matrix, targets[:, i], target_jacobians[:, None] * blocks[:, i])
    return matrix


TARGET_ORDERS = (8, 12)


def solve_cube_pair(nodes, connectivity, frequency, speed, direction, points):
    """Return the P1 centroid trace, receiver fields and quadrature convergence."""
    k = 2 * np.pi * frequency / speed
    nodes = np.asarray(nodes)
    elements = np.asarray(connectivity)
    side = nodes[:, 0] > 0
    if np.any(side[elements] != side[elements[:, :1]]):
        raise ValueError("Expected disjoint bodies separated by the x=0 plane")
    left, right = elements[~side[elements[:, 0]]], elements[side[elements[:, 0]]]
    grid = bempp.Grid(nodes.T.copy(), elements.T.copy())
    space = bempp.function_space(grid, "P", 1)
    boundary = bempp.operators.boundary
    identity = boundary.sparse.identity(space, space, space)
    helmholtz = boundary.helmholtz.double_layer(space, space, space, k)
    laplace = boundary.laplace.double_layer(space, space, space)
    lhs = (0.5 * identity - helmholtz).weak_form().to_dense()
    discrete_static = laplace.weak_form().to_dense()

    direction = np.asarray(direction, dtype=float)
    @bempp.complex_callable
    def incident(x, normal, domain, result):
        result[0] = np.exp(1j * k * (direction[0]*x[0] + direction[1]*x[1] + direction[2]*x[2]))

    u_inc = bempp.GridFunction(space, fun=incident)
    coordinates = dof_coordinates(space)
    lookup = {tuple(x.round(9)): i for i, x in enumerate(nodes)}
    ids = np.array([lookup[tuple(x.round(9))] for x in coordinates])
    cross = side[ids, None] != side[ids][None, :]
    fields = []
    for order in TARGET_ORDERS:
        static = _cross_block(nodes, left, right, order) + _cross_block(nodes, right, left, order)
        matrix = lhs + cross * (discrete_static - static[np.ix_(ids, ids)])
        trace = solve(matrix, u_inc.projections(space))
        nodal = np.empty_like(trace)
        nodal[ids] = trace - u_inc.coefficients
        field = subdivided_potential_evaluation(nodes, elements, nodal, points, k, direction)
        if field is None:
            raise ValueError("Expected a receiver in the cube gap")
        fields.append(field)
    finer_evaluation = subdivided_potential_evaluation(nodes, elements, nodal, points, k, direction,
                                                       separation_ratio=6.0)
    diagnostics = {
        "panel_count": len(elements),
        "target_quadrature_orders": TARGET_ORDERS,
        "max_pressure_change_target_order": float(np.max(np.abs(fields[1] - fields[0]))),
        "max_pressure_change_field_subdivision": float(np.max(np.abs(finer_evaluation - fields[1]))),
    }
    # Unit incident pressure. Enforce numerical stability of the reference
    # separately from the larger spatial-discretization error of either solve.
    if not (diagnostics["max_pressure_change_target_order"] <= 1e-4
            and diagnostics["max_pressure_change_field_subdivision"] <= 2e-3):
        raise ValueError(f"Cube-pair reference quadrature did not converge: {diagnostics}")
    nodal[ids] = trace
    return nodal[elements].mean(axis=1), finer_evaluation, diagnostics
