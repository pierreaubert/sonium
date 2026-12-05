//! Checked six-node topology and explicit precision through the public VTU API.

// Rust guideline compliant 2026-10-09

use sonium_xem::io::vtu::{CellKind, MeshView, VtuWriter};
use vtkio::model::{Attribute, CellType, DataSet, IOBuffer, Piece};

struct Triangle {
    count: usize,
    offset_x: f64,
}
impl MeshView for Triangle {
    fn num_nodes(&self) -> usize {
        6
    }
    fn num_cells(&self) -> usize {
        1
    }
    fn nodes(&self) -> Box<dyn Iterator<Item = [f64; 3]> + '_> {
        Box::new(
            [
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0.5, 0., 0.],
                [0.5, 0.5, 0.],
                [0., 0.5, 0.],
            ]
            .into_iter()
            .map(|[x, y, z]| [x + self.offset_x, y, z]),
        )
    }
    fn cells(&self) -> Box<dyn Iterator<Item = (CellKind, Vec<u64>)> + '_> {
        Box::new(std::iter::once((
            CellKind::QuadraticTriangle,
            (0..self.count as u64).collect(),
        )))
    }
}

#[test]
fn precision_opt_in_retains_low_bits_and_legacy_default_remains_float32() {
    let mesh = Triangle {
        count: 6,
        offset_x: 0.0,
    };
    let exact = 1. + f64::EPSILON;
    let directory = tempfile::tempdir().unwrap();
    for f64_fields in [false, true] {
        let writer = VtuWriter::new(&mesh);
        let mut writer = if f64_fields {
            writer.with_f64_fields()
        } else {
            writer
        };
        writer.try_add_point_scalar("exact", &[exact; 6]).unwrap();
        writer.try_add_cell_scalar("cell", &[exact]).unwrap();
        let path = directory.path().join(format!("{f64_fields}.vtu"));
        writer.write(&path).unwrap();
        let vtk =
            vtkio::Vtk::parse_xml(std::io::Cursor::new(std::fs::read(path).unwrap())).unwrap();
        let DataSet::UnstructuredGrid { mut pieces, .. } = vtk.data else {
            panic!("VTU grid")
        };
        let Some(Piece::Inline(piece)) = pieces.pop() else {
            panic!("inline piece")
        };
        assert_eq!(piece.cells.types, [CellType::QuadraticTriangle]);
        for a in piece.data.point.iter().chain(&piece.data.cell) {
            let Attribute::DataArray(array) = a else {
                panic!("numeric array")
            };
            match (&array.data, f64_fields) {
                (IOBuffer::F64(values), true) => {
                    assert!(values.iter().all(|&v| v.to_bits() == exact.to_bits()))
                }
                (IOBuffer::F32(values), false) => assert!(values.iter().all(|&v| v == 1.)),
                _ => panic!("field storage differs from explicit policy"),
            }
        }
    }
}

#[test]
fn six_node_cell_rejects_corner_only_or_out_of_bounds_connectivity() {
    for count in [3, 7] {
        let mesh = Triangle {
            count,
            offset_x: 0.0,
        };
        let writer = VtuWriter::new(&mesh);
        assert!(writer.write_to(&mut Vec::new()).is_err());
    }
}

#[test]
fn independent_vtk_probes_quadratic_field_and_viewer_retains_bounds() {
    use std::process::Command;
    use std::time::Instant;

    let available = Command::new("python3")
        .args(["-c", "import vtk, numpy"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(
            std::env::var_os("SONIUM_REQUIRE_VTK_CLIENT").is_none(),
            "SONIUM_REQUIRE_VTK_CLIENT needs Python VTK and NumPy"
        );
        eprintln!(
            "independent VTK client test skipped because Python dependencies are unavailable"
        );
        return;
    }

    let offset = 1_000_000.001;
    let mesh = Triangle {
        count: 6,
        offset_x: offset,
    };
    let pressure = [0.0, 2.0, 0.0, 0.75, 0.75, 0.0];
    let mut writer = VtuWriter::new(&mesh).with_f64_fields();
    writer
        .try_add_point_scalar("pressure_pa", &pressure)
        .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("deformed.vtu");
    let start = Instant::now();
    writer.write(&path).unwrap();
    let export_us = start.elapsed().as_micros();

    let probe = r#"
import importlib.util
import sys
from time import perf_counter_ns

import numpy as np
import vtk
sys.path.insert(0, sys.argv[2])

path = sys.argv[1]
origin = 1000000.001
started = perf_counter_ns()
reader = vtk.vtkXMLUnstructuredGridReader()
reader.SetFileName(path)
reader.Update()
grid = reader.GetOutput()
load_us = (perf_counter_ns() - started) / 1000
assert grid.GetNumberOfPoints() == 6
assert grid.GetCellType(0) == vtk.VTK_QUADRATIC_TRIANGLE
assert grid.GetPoints().GetData().GetDataType() == vtk.VTK_DOUBLE
assert grid.GetCellData().GetArray("pressure_pa") is None
assert grid.GetPointData().GetArray("pressure_pa").GetNumberOfTuples() == 6

points = vtk.vtkPoints()
points.SetDataTypeToDouble()
samples = [(0.18, 0.21), (0.37, 0.27), (0.61, 0.12)]
for x, y in samples:
    points.InsertNextPoint(origin + x, y, 0)
probe_input = vtk.vtkPolyData()
probe_input.SetPoints(points)
probe = vtk.vtkProbeFilter()
probe.SetInputData(probe_input)
probe.SetSourceData(grid)
probe.Update()
data = probe.GetOutput().GetPointData()
assert all(data.GetArray("vtkValidPointMask").GetTuple1(i) for i in range(3))
interpolation_error = max(
    abs(data.GetArray("pressure_pa").GetTuple1(i) - (x*x + x))
    for i, (x, _) in enumerate(samples)
)
assert interpolation_error < 1e-8, interpolation_error

started = perf_counter_ns()
grid.GetPointData().SetActiveScalars("pressure_pa")
contour = vtk.vtkContourFilter()
contour.SetInputData(grid)
contour.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
contour.SetValue(0, 0.75)
contour.Update()
contour_us = (perf_counter_ns() - started) / 1000
isolines = contour.GetOutput()
assert isolines.GetNumberOfPoints() >= 2
assert all(abs(isolines.GetPoint(i)[0] - (origin + 0.5)) < 1e-8
           for i in range(isolines.GetNumberOfPoints()))

from visualize import display_coordinates, parse_vtu
mesh = parse_vtu(path)
local, labels = display_coordinates(mesh['coords'])
assert labels[0].startswith("x (origin ")
assert (min(local[:, 0]), max(local[:, 0])) == (0, 1)
assert (min(local[:, 0]) + origin, max(local[:, 0]) + origin) == grid.GetBounds()[:2]
first_figure_us = "unavailable"
if importlib.util.find_spec("plotly") is not None:
    from visualize import plot_scalar_field
    started = perf_counter_ns()
    mesh = parse_vtu(path)
    figure = plot_scalar_field(mesh, "pressure_pa")
    first_figure_us = round((perf_counter_ns() - started) / 1000)
    trace = figure.data[0]
    assert len(trace.i) == 4
    assert trace.intensitymode == "vertex"
    np.testing.assert_array_equal(trace.intensity, [0, 2, 0, 0.75, 0.75, 0])
    assert (min(trace.x), max(trace.x)) == (0, 1)
    assert figure.layout.scene.xaxis.title.text == labels[0]
print(f"points=6 association=point units=Pa interpolation_error_pa={interpolation_error:.3g} "
      f"world_bounds_x={grid.GetBounds()[:2]} scene_bounds_x={(0, 1)} load_us={load_us:.0f} "
      f"contour_us={contour_us:.0f} first_figure_us={first_figure_us}")
"#;
    let tools_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools");
    let output = Command::new("python3")
        .args(["-c", probe])
        .arg(&path)
        .arg(tools_dir)
        .output()
        .expect("run independent VTK client");
    assert!(
        output.status.success(),
        "VTK probe failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    println!(
        "export_us={export_us} {}",
        String::from_utf8_lossy(&output.stdout).trim()
    );
}
