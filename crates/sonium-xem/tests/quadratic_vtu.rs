//! Checked six-node topology and explicit precision through the public VTU API.

// Rust guideline compliant 2026-10-09

use sonium_xem::io::vtu::{CellKind, MeshView, VtuWriter};
use vtkio::model::{Attribute, CellType, DataSet, IOBuffer, Piece};

struct Triangle {
    count: usize,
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
            .into_iter(),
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
    let mesh = Triangle { count: 6 };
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
        let mesh = Triangle { count };
        let writer = VtuWriter::new(&mesh);
        assert!(writer.write_to(&mut Vec::new()).is_err());
    }
}
