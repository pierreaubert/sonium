#!/usr/bin/env python3
"""VTU visualization tool using Plotly.

Parses VTK Unstructured Grid (.vtu) XML files and renders interactive
HTML visualizations using Plotly. Works with 2D triangulations and 3D
tetrahedral meshes.

Usage:
    python visualize.py result.vtu                       # plot first scalar field
    python visualize.py result.vtu --field pressure      # specific field
    python visualize.py result.vtu --field velocity      # vector field (magnitude)
    python visualize.py result.vtu --list                # list available fields
    python visualize.py *.vtu                            # batch mode
    python visualize.py result.vtu --output result.html  # custom output name
"""

import base64
import os
import argparse
import xml.etree.ElementTree as ET
import numpy as np

try:
    import plotly.graph_objects as go
except ImportError:
    go = None


def parse_vtu(path):
    """Parse a VTU XML file and return mesh data."""
    tree = ET.parse(path)
    root = tree.getroot()

    piece = root.find('.//Piece')
    n_points = int(piece.attrib['NumberOfPoints'])
    n_cells = int(piece.attrib['NumberOfCells'])

    def read_array(element, default_type):
        dtype = np.dtype(element.get('type', default_type).lower())
        encoding = element.get('format', 'ascii')
        content = element.text or ''
        if encoding == 'ascii':
            return np.array(content.split(), dtype=dtype)
        if encoding != 'binary' or root.get('compressor'):
            raise ValueError(f"Unsupported VTU array encoding: {encoding}, {root.get('compressor')}")
        # vtkio writes inline base64, with a byte-count header in the file byte order.
        byte_order = '<' if root.get('byte_order', 'LittleEndian') == 'LittleEndian' else '>'
        header = np.dtype(root.get('header_type', 'UInt32').lower()).newbyteorder(byte_order)
        raw = base64.b64decode(''.join(content.split()), validate=True)
        byte_count = int(np.frombuffer(raw, dtype=header, count=1)[0])
        if byte_count != len(raw) - header.itemsize:
            raise ValueError("VTU binary array has an inconsistent byte count")
        values = np.frombuffer(raw, dtype=dtype.newbyteorder(byte_order), offset=header.itemsize)
        return values.astype(dtype, copy=False)

    coords = read_array(piece.find('Points/DataArray'), 'Float64').reshape(n_points, 3)
    def cell_array(name):
        return read_array(piece.find(f'Cells/DataArray[@Name="{name}"]'), 'Int64')

    connectivity = cell_array('connectivity')
    offsets = cell_array('offsets')
    cell_types = cell_array('types')
    if len(offsets) != n_cells or len(cell_types) != n_cells:
        raise ValueError("VTU cell count differs from the topology array lengths")
    elements = []
    start = 0
    for end in offsets:
        elements.append(connectivity[start:end])
        start = end

    def fields(association, count):
        result = {}
        for array in piece.findall(f'{association}/DataArray'):
            values = read_array(array, 'Float64')
            components = int(array.get('NumberOfComponents', '1'))
            shape = (count, components) if components > 1 else (count,)
            result[array.attrib['Name']] = values.reshape(shape)
        return result

    return {
        'coords': coords,
        'elements': elements,
        'cell_types': cell_types,
        'point_data': fields('PointData', n_points),
        'cell_data': fields('CellData', n_cells),
        'n_points': n_points,
        'n_cells': n_cells,
    }


# VTK local face ordering, outward for a positively oriented volume cell.
_TET_FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
_VOLUME_FACES = {
    10: _TET_FACES,
    12: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
    13: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    14: ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    24: ((0, 2, 1, 6, 5, 4), (0, 1, 3, 4, 8, 7),
         (1, 2, 3, 5, 9, 8), (2, 0, 3, 6, 7, 9)),
}
_SURFACE_ARITY = {5: 3, 9: 4, 22: 6}


def _triangulate(face):
    if len(face) == 3:
        return [face]
    if len(face) == 4:
        a, b, c, d = face
        return [(a, b, c), (a, c, d)]
    a, b, c, ab, bc, ca = face
    return [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]


def _surface_triangles(mesh):
    """Return the exterior triangle indices and the VTU cell owning each."""
    surface = []
    volume = {}
    explicit_faces = set()
    for owner, (kind, nodes) in enumerate(zip(mesh['cell_types'], mesh['elements'], strict=True)):
        if kind in _SURFACE_ARITY:
            if len(nodes) != _SURFACE_ARITY[kind]:
                raise ValueError(f"Wrong number of nodes for VTK cell {owner} (type {kind})")
            face = tuple(nodes)
            surface.append((face, owner))
            explicit_faces.add(tuple(sorted(face[:3] if kind == 22 else face)))
        elif kind in _VOLUME_FACES:
            for indices in _VOLUME_FACES[kind]:
                face = tuple(nodes[i] for i in indices)
                corners = face[:3] if kind == 24 else face
                key = tuple(sorted(corners))
                volume[key] = None if key in volume else (face, owner)
        elif kind not in (1, 2, 3, 4, 21):  # Vertex and line cells have no surface.
            raise ValueError(f"Unsupported VTK cell type {kind} in cell {owner}")

    surface.extend(entry for key, entry in volume.items() if entry and key not in explicit_faces)
    triangles, owners = [], []
    for face, owner in surface:
        parts = _triangulate(face)
        triangles.extend(parts)
        owners.extend([owner] * len(parts))
    return np.asarray(triangles, dtype=int).reshape(-1, 3), np.asarray(owners, dtype=int)


def extract_triangles(mesh):
    """Extract triangle connectivity for Plotly Mesh3d."""
    triangles, _ = _surface_triangles(mesh)
    return tuple(triangles.T)


def is_2d(mesh):
    """Check if mesh is essentially 2D (all z ≈ 0)."""
    z = mesh['coords'][:, 2]
    return np.ptp(z) < 1e-10 * max(np.ptp(mesh['coords'][:, 0]), 1e-10)


def display_coordinates(coords):
    """Use local scene coordinates when world offsets cost Float32 precision."""
    lower, upper = coords.min(axis=0), coords.max(axis=0)
    span = upper - lower
    largest = np.maximum(np.abs(lower), np.abs(upper))
    # Keep the original coordinates when Float32 still has the local extent's precision.
    needs_origin = largest > 8 * span
    origin = np.where(needs_origin, lower, 0.0)
    labels = [
        f"{axis} (origin {offset:.16g})" if offset else axis
        for axis, offset in zip("xyz", origin, strict=True)
    ]
    return coords.astype(np.float64, copy=False) - origin, labels


def plot_scalar_field(mesh, field_name, title=None, *, cell_field=False):
    """Plot a scalar field on the mesh as a colored triangulation."""
    coords, (x_label, y_label, z_label) = display_coordinates(mesh['coords'])
    x, y, z = coords.T
    triangles, owners = _surface_triangles(mesh)
    i, j, k = triangles.T

    if not cell_field and field_name in mesh['point_data']:
        values = mesh['point_data'][field_name]
        intensitymode = 'vertex'
    elif field_name in mesh['cell_data']:
        values = mesh['cell_data'][field_name][owners]
        intensitymode = 'cell'
    else:
        print(f"Field '{field_name}' not found.")
        return None
    if values.ndim > 1:
        values = np.linalg.norm(values, axis=1)
        field_name = f"|{field_name}|"

    if title is None:
        title = field_name

    flat = is_2d(mesh)

    if flat:
        # 2D: use Mesh3d with top-down camera
        fig = go.Figure(data=[
            go.Mesh3d(
                x=x, y=y, z=z,
                i=i, j=j, k=k,
                intensity=values, intensitymode=intensitymode,
                colorscale='RdBu_r',
                colorbar=dict(title=field_name),
                flatshading=True,
                showscale=True,
            )
        ])
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title=x_label, yaxis_title=y_label, zaxis_title=z_label,
                camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0)),
                aspectmode='data',
                zaxis=dict(visible=False),
            ),
            width=1000, height=700,
        )
    else:
        # 3D
        fig = go.Figure(data=[
            go.Mesh3d(
                x=x, y=y, z=z,
                i=i, j=j, k=k,
                intensity=values, intensitymode=intensitymode,
                colorscale='RdBu_r',
                colorbar=dict(title=field_name),
                flatshading=True,
                opacity=0.9,
            )
        ])
        fig.update_layout(
            title=title,
            scene=dict(xaxis_title=x_label, yaxis_title=y_label, zaxis_title=z_label, aspectmode='data'),
            width=1000, height=700,
        )

    return fig


def plot_vector_field(mesh, field_name, title=None, scale=0.02, skip=1):
    """Plot a vector field as quiver arrows on the mesh."""
    coords, (x_label, y_label, z_label) = display_coordinates(mesh['coords'])

    if field_name not in mesh['point_data']:
        print(f"Vector field '{field_name}' not found in point data.")
        return None

    vectors = mesh['point_data'][field_name]
    if vectors.ndim != 2 or vectors.shape[1] not in (2, 3):
        print(f"Field '{field_name}' must have two or three vector components.")
        return None

    x, y, z = coords[::skip].T
    u, v = vectors[::skip, :2].T
    w = vectors[::skip, 2] if vectors.shape[1] == 3 else np.zeros_like(u)

    if title is None:
        title = f"{field_name} (vectors)"

    # Quiver as scatter with arrows
    fig = go.Figure()

    # Background: scalar magnitude on mesh
    i_tri, j_tri, k_tri = extract_triangles(mesh)
    all_mag = np.linalg.norm(vectors, axis=1)
    fig.add_trace(go.Mesh3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        i=i_tri, j=j_tri, k=k_tri,
        intensity=all_mag,
        colorscale='Viridis',
        colorbar=dict(title='|v|'),
        flatshading=True,
        opacity=0.6,
    ))

    # Arrows using Cone
    arrow_scale = scale * np.ptp(coords, axis=0).max()

    fig.add_trace(go.Cone(
        x=x, y=y, z=z,
        u=u, v=v, w=w,
        sizemode='absolute',
        sizeref=arrow_scale,
        colorscale='Reds',
        showscale=False,
        anchor='tail',
    ))

    scene = dict(xaxis_title=x_label, yaxis_title=y_label, zaxis_title=z_label, aspectmode='data')
    if is_2d(mesh):
        scene.update(camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0)),
                     zaxis=dict(visible=False))
    fig.update_layout(title=title, scene=scene, width=1100, height=700)
    return fig


def plot_all_fields(mesh, basename):
    """Generate one HTML per field in the mesh."""
    figs = []

    for name, values in mesh['point_data'].items():
        if values.ndim > 1:
            # Vector: plot both magnitude and quiver
            fig = plot_scalar_field(mesh, name, title=f"{basename}: |{name}|")
            if fig:
                out = f"{basename}_{name}_magnitude.html"
                fig.write_html(out)
                print(f"  Wrote {out}")
                figs.append(out)

            fig = plot_vector_field(mesh, name, title=f"{basename}: {name}", skip=max(1, len(values)//500))
            if fig:
                out = f"{basename}_{name}_vectors.html"
                fig.write_html(out)
                print(f"  Wrote {out}")
                figs.append(out)
        else:
            fig = plot_scalar_field(mesh, name, title=f"{basename}: {name}")
            if fig:
                out = f"{basename}_{name}.html"
                fig.write_html(out)
                print(f"  Wrote {out}")
                figs.append(out)

    for name, values in mesh['cell_data'].items():
        fig = plot_scalar_field(mesh, name, title=f"{basename}: {name} (cell)", cell_field=True)
        if fig:
            out = f"{basename}_{name}_cell.html"
            fig.write_html(out)
            print(f"  Wrote {out}")
            figs.append(out)

    return figs


def list_fields(mesh):
    """Print available fields in the mesh."""
    print("Point data:")
    for name, values in mesh['point_data'].items():
        shape = values.shape
        vtype = "vector" if values.ndim > 1 else "scalar"
        print(f"  {name:30s} {vtype:8s} {shape}")
    print("Cell data:")
    for name, values in mesh['cell_data'].items():
        shape = values.shape
        print(f"  {name:30s} scalar   {shape}")


def main():
    parser = argparse.ArgumentParser(description="Visualize VTU files with Plotly")
    parser.add_argument('files', nargs='+', help='VTU file(s) to visualize')
    parser.add_argument('--field', '-f', help='Field name to plot (default: first available)')
    parser.add_argument('--output', '-o', help='Output HTML filename')
    parser.add_argument('--list', '-l', action='store_true', help='List available fields')
    parser.add_argument('--all', '-a', action='store_true', help='Plot all fields')
    parser.add_argument('--vectors', '-v', action='store_true', help='Plot as vector field')
    parser.add_argument('--skip', type=int, default=1, help='Skip factor for vector arrows')
    args = parser.parse_args()
    if go is None and not args.list:
        parser.error("Plotly is required to render a figure. Install it with pip install plotly.")

    for vtu_path in args.files:
        if not os.path.exists(vtu_path):
            print(f"File not found: {vtu_path}")
            continue

        print(f"\nParsing {vtu_path}...")
        mesh = parse_vtu(vtu_path)
        print(f"  {mesh['n_points']} nodes, {mesh['n_cells']} elements, "
              f"{len(mesh['point_data'])} point fields, {len(mesh['cell_data'])} cell fields")

        if args.list:
            list_fields(mesh)
            continue

        basename = os.path.splitext(os.path.basename(vtu_path))[0]

        if args.all:
            plot_all_fields(mesh, basename)
            continue

        # Determine which field to plot
        field = args.field
        if field is None:
            # Auto-select: prefer pressure, then first scalar, then first vector magnitude
            for candidate in ['pressure', 'temperature', 'u', 'velocity_magnitude']:
                if candidate in mesh['point_data']:
                    field = candidate
                    break
            if field is None and mesh['point_data']:
                field = list(mesh['point_data'].keys())[0]
            if field is None and mesh['cell_data']:
                field = list(mesh['cell_data'].keys())[0]
            if field is None:
                print("No fields found in VTU file.")
                continue

        print(f"  Plotting field: {field}")

        if args.vectors and field in mesh['point_data'] and mesh['point_data'][field].ndim > 1:
            fig = plot_vector_field(mesh, field, title=f"{basename}: {field}",
                                   skip=args.skip or max(1, mesh['n_points']//500))
        else:
            fig = plot_scalar_field(mesh, field, title=f"{basename}: {field}")

        if fig is None:
            continue

        output = args.output or f"{basename}_{field}.html"
        fig.write_html(output)
        print(f"  Wrote {output}")

        # Open in browser
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(output)}")


if __name__ == '__main__':
    main()
