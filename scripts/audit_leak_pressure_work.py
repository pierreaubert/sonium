"""Differentiate the original bag volume independently of its pressure loads."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from probe_leak_nodal_startup import PIN
from retain_leak_runtime_nodes import CYCLES

ROOT = Path(__file__).resolve().parents[1]
PHYSICAL = ROOT / 'crates/sonium-fem/tests/fixtures/fabric58_reference_inputs.json'
PHYSICAL_SHA = '711c8a0e161594946445d7d9f0ccbd1433b2eb3dc6d8bc06b215b84a0cfaf495'
DIRECTORY = ROOT / 'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT'
SOURCES = [
    ('LOIS/LEAK_MAT/run2_LAW19_quads', 'nodal_runtime_source_v1.json.gz',
     '49b4655af7d46ae6828d33f30008c4c785913a5f319802c7b2cc591e326551d4', 141192),
    ('LOIS/LEAK_MAT/run2_LAW58_quads', 'law58_nodal_runtime_source_v1.json.gz',
     '7f11c237f0403694b0fefcaa03d53efd42607c8ff494264f2a64ece2e92f440f', 123247),
]


def add(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def sub(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def scale(a, factor):
    return [factor * x for x in a]


def volume(points):
    """Original midpoint/diagonal volume functional, supporting complex probes."""
    x = points if len(points) == 4 else [*points, points[-1]]
    normal = scale(cross(sub(x[2], x[0]), sub(x[3], x[1])), .5)
    return dot(normal, scale(add(x[0], x[1]), .5)) / 3.


def face_power(points, velocity):
    if len(points) not in (3, 4) or len(points) != len(velocity):
        raise ValueError('Matching triangle or quadrilateral position/velocity arrays required')
    if any(len(v) != 3 for v in points + velocity) or any(
            not math.isfinite(x) for v in points + velocity for x in v):
        raise ValueError('Finite three-dimensional positions and velocities required')
    arity = len(points)
    x = points if arity == 4 else [*points, points[-1]]
    v = velocity if arity == 4 else [*velocity, velocity[-1]]
    a, b = sub(x[2], x[0]), sub(x[3], x[1])
    normal = scale(cross(a, b), .5)
    if dot(normal, normal) <= 1e-40:
        raise ValueError('Collapsed pressure face')
    normal_rate = scale(add(cross(sub(v[2], v[0]), b),
                            cross(a, sub(v[3], v[1]))), .5)
    center, center_rate = scale(add(x[0], x[1]), .5), scale(add(v[0], v[1]), .5)
    analytic_rate = (dot(normal_rate, center) + dot(normal, center_rate)) / 3.
    # The volume functional is a cubic polynomial. Complex-step differentiation
    # checks the product rule without subtracting nearly equal volumes.
    step = 1e-30
    perturbed = [[complex(x, step*w) for x, w in zip(p, v, strict=True)]
                 for p, v in zip(points, velocity, strict=True)]
    complex_rate = volume(perturbed).imag / step
    nodal_power = math.fsum(dot(normal, w) for w in velocity) / arity
    return volume(points), nodal_power, analytic_rate, complex_rate


def volume_increment(points, displacement):
    """Evaluate the cubic volume change without subtracting nearly equal volumes."""
    x = points if len(points) == 4 else [*points, points[-1]]
    d = displacement if len(points) == 4 else [*displacement, displacement[-1]]
    a, b, da, db = sub(x[2], x[0]), sub(x[3], x[1]), sub(d[2], d[0]), sub(d[3], d[1])
    center, delta_center = scale(add(x[0], x[1]), .5), scale(add(d[0], d[1]), .5)
    n0 = scale(cross(a, b), .5)
    n1 = scale(add(cross(da, b), cross(a, db)), .5)
    n2 = scale(cross(da, db), .5)
    return math.fsum([dot(n0, delta_center), dot(n1, center), dot(n1, delta_center),
                      dot(n2, center), dot(n2, delta_center)]) / 3.


def face_drift_work(points, displacement, pressure):
    """Resolve explicit pressure work into geometric and quadrature contributions."""
    if not math.isfinite(pressure):
        raise ValueError('Finite held pressure required')
    samples = [face_power([add(p, scale(d, fraction)) for p, d in
                           zip(points, displacement, strict=True)], displacement)
               for fraction in (0., .5, 1.)]
    # Along a straight nodal drift, normals are quadratic and volume is cubic.
    # Simpson quadrature therefore integrates both powers exactly. These are
    # independently evaluated field integrals, not a global balance residual.
    integrated_power = math.fsum(weight * row[1] for weight, row in
                                 zip((1./6., 2./3., 1./6.), samples, strict=True))
    geometry_defect = pressure * math.fsum(weight * (row[1] - row[2]) for weight, row in
                                          zip((1./6., 2./3., 1./6.), samples, strict=True))
    physical_work = pressure * volume_increment(points, displacement)
    applied_work = pressure * samples[0][1]
    time_defect = pressure * (samples[0][1] - integrated_power)
    closure = applied_work - math.fsum([physical_work, geometry_defect, time_defect])
    magnitude = max(1., abs(applied_work), abs(physical_work), abs(geometry_defect), abs(time_defect))
    if not math.isfinite(closure) or abs(closure)/magnitude > 1e-11:
        raise ValueError('Independently evaluated local pressure-work components do not close')
    return dict(explicit_applied_work=applied_work, physical_volume_work=physical_work,
                spatial_lumping_defect=geometry_defect, explicit_time_quadrature_defect=time_defect,
                component_closure_error=closure)


def analyze_epoch(epoch, faces):
    nodes = epoch['nodes']
    values = [face_power([nodes[str(n)]['position'] for n in face['nodes']],
                         [nodes[str(n)]['velocity'] for n in face['nodes']]) for face in faces]
    total_volume, power, rate, complex_rate = [math.fsum(row[i] for row in values) for i in range(4)]
    magnitude = max(math.fsum(abs(row[1]) for row in values),
                    math.fsum(abs(row[2]) for row in values), 1e-30)
    derivative_error = abs(rate - complex_rate) / max(1., magnitude)
    if not math.isfinite(derivative_error) or derivative_error > 1e-11:
        raise ValueError('Analytic volume derivative disagrees with independent complex-step evaluation')
    result = dict(cycle=epoch['cycle'], time=epoch['time'], volume=total_volume,
                unit_pressure_nodal_power=power, analytic_volume_rate=rate,
                complex_step_volume_rate=complex_rate, normalized_derivative_error=derivative_error,
                pressure_geometry_power_defect=power-rate,
                relative_pressure_geometry_power_defect=abs(power-rate)/magnitude)
    if 'dt' in epoch:
        dt = epoch['dt']
        if not math.isfinite(dt) or dt <= 0.:
            raise ValueError('Positive actual force-epoch timestep required')
        components = [face_drift_work([nodes[str(n)]['position'] for n in face['nodes']],
                                     [scale(nodes[str(n)]['velocity'], dt) for n in face['nodes']], 1.)
                      for face in faces]
        result['finite_virtual_drift'] = dict(dt=dt,
            **{key: math.fsum(row[key] for row in components) for key in components[0]})
    return result


def analyze_source(data, mesh, case, saved_values):
    if (data['commit'] != PIN or mesh['commit'] != PIN or data['case'] != case
            or data['full_case_qualified'] is not False
            or data['physical_work_certified'] is not False
            or data['source_response_drives_motion'] is not False
            or data['unchanged_saved_values'] != saved_values
            or [e['cycle'] for e in data['epochs']] != CYCLES):
        raise ValueError('Complete pinned observation-only original source scope required')
    faces = mesh['quads'] + mesh['triangles']
    if len(mesh['quads']) != 588 or len(mesh['triangles']) != 24:
        raise ValueError('Full original pressure surface required')
    for epoch in data['epochs']:
        if set(epoch['nodes']) != set(mesh['nodes']) or len(epoch['nodes']) != 602:
            raise ValueError('All602 original nodes required at every force epoch')
    if any(data['epochs'][0]['nodes'][node]['position'] != position
           for node, position in mesh['nodes'].items()):
        raise ValueError('Original folded geometry changed')
    reports = [analyze_epoch(epoch, faces) for epoch in data['epochs']]
    return dict(case=case, force_epochs=len(reports), nodes_per_epoch=602, pressure_faces=612,
                source_saved_values_unchanged=saved_values, epochs=reports,
                worst=max(reports, key=lambda r: r['relative_pressure_geometry_power_defect']))


def audit():
    raw = PHYSICAL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PHYSICAL_SHA:
        raise ValueError('Pinned original physical mesh/reference inputs changed')
    mesh, results = json.loads(raw), {}
    for case, name, digest, count in SOURCES:
        path = DIRECTORY / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Pinned complete source observer changed')
        result = analyze_source(json.loads(gzip.decompress(raw)), mesh, case, count)
        result.update(source=str(path.relative_to(ROOT)), source_sha256=digest)
        results[case] = result
    return dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
                source_response_drives_motion=False, physical_input_sha256=PHYSICAL_SHA,
                results=results,
                scope='Independent unit-pressure virtual work and differentiated geometric volume at23 '
                      'actual original force epochs per fabric. Product-rule rates are checked by complex '
                      'differentiation of the cubic volume polynomial. The measured geometry/load defect '
                      'is retained explicitly. Finite virtual drifts along incoming velocities separate '
                      'spatial lumping and explicit time-quadrature terms using exact cubic integration; '
                      'they are not the actual constrained outgoing drifts or a complete energy certificate.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({case: value['worst']['relative_pressure_geometry_power_defect']
           for case, value in result['results'].items()})
