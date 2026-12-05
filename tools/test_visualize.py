import base64
import tempfile
import unittest
from pathlib import Path

import numpy as np

from visualize import (
    display_coordinates, extract_triangles, go, parse_vtu, plot_scalar_field,
    plot_vector_field,
)


class SurfaceTopologyTests(unittest.TestCase):
    def test_adjacent_tetrahedra_expose_six_faces_with_cell_values(self):
        xml = """<VTKFile><UnstructuredGrid><Piece NumberOfPoints="5" NumberOfCells="2">
        <Points><DataArray>0 0 0  1 0 0  0 1 0  0 0 1  0 0 -1</DataArray></Points>
        <Cells><DataArray Name="connectivity">0 1 2 3  0 2 1 4</DataArray>
        <DataArray Name="offsets">4 8</DataArray><DataArray Name="types">10 10</DataArray></Cells>
        <CellData><DataArray Name="p">4 9</DataArray></CellData></Piece></UnstructuredGrid></VTKFile>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'two.vtu'
            path.write_text(xml)
            mesh = parse_vtu(path)
        faces = list(zip(*extract_triangles(mesh)))
        self.assertEqual(len(faces), 6)
        self.assertTrue(all(set(face) != {0, 1, 2} for face in faces))
        if go is not None:
            trace = plot_scalar_field(mesh, 'p').data[0]
            self.assertEqual(trace.intensitymode, 'cell')
            for face, value in zip(faces, trace.intensity, strict=True):
                self.assertEqual(value, 4 if 3 in face else 9)

    def test_quadratic_triangle_uses_every_midside_node(self):
        mesh = {'elements': [list(range(6))], 'cell_types': [22]}
        faces = np.column_stack(extract_triangles(mesh))
        np.testing.assert_array_equal(faces, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])

    @unittest.skipIf(go is None, "Plotly unavailable")
    def test_inline_binary_quadratic_field_reaches_plotly(self):
        def array(kind, values, name=''):
            data = np.asarray(values, dtype=np.dtype(kind.lower()).newbyteorder('>')).tobytes()
            payload = base64.b64encode(len(data).to_bytes(8, 'big') + data).decode()
            return f'<DataArray type="{kind}" Name="{name}" format="binary">{payload}</DataArray>'

        coords = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (.5, 0, .1), (.5, .5, 0), (0, .5, 0)]
        xml = f"""<VTKFile byte_order="BigEndian" header_type="UInt64"><UnstructuredGrid>
        <Piece NumberOfPoints="6" NumberOfCells="1"><Points>{array("Float64", coords)}</Points>
        <Cells>{array("UInt64", range(6), "connectivity")}{array("UInt64", [6], "offsets")}
        {array("UInt8", [22], "types")}</Cells><PointData>{array("Float64", range(6), "p")}
        </PointData></Piece></UnstructuredGrid></VTKFile>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'quadratic.vtu'
            path.write_text(xml)
            trace = plot_scalar_field(parse_vtu(path), 'p').data[0]
        self.assertEqual(trace.intensitymode, 'vertex')
        self.assertEqual(len(trace.i), 4)
        self.assertEqual(trace.z[3], .1)
        np.testing.assert_array_equal(trace.intensity, range(6))

    def test_local_scene_coordinates_retain_a_millimeter(self):
        world = np.array([[1e6, 0, 0], [1e6 + 0.001, 0.5, 0], [1e6 + 1, 1, 0]])
        self.assertEqual(world.astype(np.float32)[0, 0], world.astype(np.float32)[1, 0])
        local, labels = display_coordinates(world)
        self.assertEqual(labels, ["x (origin 1000000)", "y", "z"])
        self.assertAlmostEqual(float(local.astype(np.float32)[1, 0]), 0.001, places=9)
        self.assertEqual(float(np.ptp(local[:, 0])), 1.0)
        np.testing.assert_array_equal(local[:, 1:], world[:, 1:])

    @unittest.skipIf(go is None, "Plotly unavailable")
    def test_plotly_trace_retains_deformed_bounds_and_axial_vector(self):
        coords = np.array([[1e6, 0, 0], [1e6 + 0.001, 1, 0], [1e6 + 1, 0, 0.001]])
        mesh = {
            'coords': coords, 'elements': [[0, 1, 2]], 'cell_types': [5],
            'point_data': {'pressure (Pa)': np.array([-1., 0., 1.]),
                           'velocity': np.array([[0., 0., 2.]] * 3)},
            'cell_data': {},
        }
        scalar = plot_scalar_field(mesh, 'pressure (Pa)')
        displayed = scalar.data[0]
        self.assertAlmostEqual(float(np.float32(displayed.x[1])), 0.001, places=9)
        self.assertAlmostEqual(float(np.ptp(displayed.x)), 1.0, places=12)
        self.assertEqual(displayed.intensitymode, 'vertex')
        np.testing.assert_array_equal(displayed.intensity, [-1., 0., 1.])
        self.assertEqual(scalar.layout.scene.xaxis.title.text, 'x (origin 1000000)')
        self.assertEqual(displayed.colorbar.title.text, 'pressure (Pa)')

        vector = plot_vector_field(mesh, 'velocity')
        np.testing.assert_array_equal(vector.data[1].z, coords[:, 2])
        np.testing.assert_array_equal(vector.data[1].w, [2., 2., 2.])
        np.testing.assert_array_equal(vector.data[0].intensity, [2., 2., 2.])

    def test_quad_and_tet_with_four_nodes_have_distinct_surfaces(self):
        for kind, count in [(9, 2), (10, 4), (12, 12), (24, 16)]:
            mesh = {'elements': [list(range({9: 4, 10: 4, 12: 8, 24: 10}[kind]))],
                    'cell_types': [kind]}
            self.assertEqual(len(extract_triangles(mesh)[0]), count)


if __name__ == '__main__':
    unittest.main()
