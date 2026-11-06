//! Manufactured analytic continuation checks of the cylindrical PML weak form.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_fem::assembly::assemble_bilinear;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::mesh::{ElementType, Mesh, Point};
use sonium_fem::physics::acoustics::pressure::resolved::{
    AxisymmetricPmlHelmholtzForm, positive_iomega_axisymmetric_exterior_pml,
};
use sonium_fem::spaces::H1Space;
use sonium_sim_speaker_modeling::ResolvedAcousticConfig;
use sonium_sim_speaker_modeling::resolved_pml::AxisymmetricRadiationPmlForm;

fn patch(n: usize, z0: f64, z1: f64) -> Mesh {
    let mut mesh = Mesh::new(2);
    for iz in 0..=n {
        for ir in 0..=n {
            mesh.add_node(Point::new_2d(
                0.16 + 0.20 * ir as f64 / n as f64,
                z0 + (z1 - z0) * iz as f64 / n as f64,
            ));
        }
    }
    for iz in 0..n {
        for ir in 0..n {
            let a = iz * (n + 1) + ir;
            let b = a + 1;
            let c = a + n + 1;
            let d = c + 1;
            mesh.add_element_with_marker(ElementType::Triangle, vec![a, b, d], 43);
            mesh.add_element_with_marker(ElementType::Triangle, vec![a, d, c], 43);
        }
    }
    mesh
}

#[test]
fn stretched_monopole_satisfies_radial_and_corner_weak_forms_under_refinement() {
    let k = 3.;
    let config = ResolvedAcousticConfig {
        pml_sigma_max: 4.,
        radial_pml_thickness_m: 0.20,
        upper_pml_thickness_m: 0.20,
        lower_pml_thickness_m: 0.20,
        ..Default::default()
    };
    let space = H1Space::new(PolynomialDegree::P1);
    for (name, z0, z1) in [
        ("radial", -0.08, 0.08),
        ("upper-corner", 0.16, 0.36),
        ("lower-corner", -0.36, -0.16),
    ] {
        let mut errors = Vec::new();
        for n in [8, 16, 32] {
            let mesh = patch(n, z0, z1);
            let pressure = mesh
                .nodes
                .iter()
                .map(|node| {
                    // Analytic outgoing p=exp(-ik R)/R in complex cylindrical
                    // coordinates. The monopole singularity lies outside this patch.
                    let xr = ((node.x - 0.16) / 0.20).clamp(0., 1.);
                    let rz = Complex64::new(node.x, -4. * 0.20 * xr.powi(3) / 3.);
                    let axial = if node.y > 0.16 {
                        Complex64::new(node.y, -4. * 0.20 * ((node.y - 0.16) / 0.20).powi(3) / 3.)
                    } else if node.y < -0.16 {
                        Complex64::new(node.y, 4. * 0.20 * ((-0.16 - node.y) / 0.20).powi(3) / 3.)
                    } else {
                        Complex64::new(node.y, 0.)
                    };
                    let radius = (rz * rz + axial * axial).sqrt();
                    (-Complex64::I * k * radius).exp() / radius
                })
                .collect::<Vec<_>>();
            let bubble = mesh
                .nodes
                .iter()
                .map(|node| {
                    let x = 2. * (node.x - 0.16) / 0.20 - 1.;
                    let z = 2. * (node.y - z0) / (z1 - z0) - 1.;
                    (1. - x * x).powi(2) * (1. - z * z).powi(2)
                })
                .collect::<Vec<_>>();
            let form = AxisymmetricRadiationPmlForm::new(&config, Complex64::new(k, 0.)).unwrap();
            let doubled =
                AxisymmetricRadiationPmlForm::new(&config, Complex64::new(2. * k, 0.)).unwrap();
            let action = assemble_bilinear(&form, &space, &space, &mesh, 4)
                .to_csr()
                .matvec(&pressure);
            let other = assemble_bilinear(&doubled, &space, &space, &mesh, 4)
                .to_csr()
                .matvec(&pressure);
            // Normalize by the mass action, independent of weak-residual
            // cancellation. A(2k)-A(k)=-3k^2 M for this fixed stretch.
            let scale = action
                .iter()
                .zip(&other)
                .zip(&bubble)
                .map(|((a, b), test)| ((a - b) * test / 3.).norm())
                .sum::<f64>();
            let residual = action
                .iter()
                .zip(&bubble)
                .map(|(value, test)| value * test)
                .sum::<Complex64>()
                .norm()
                / scale;
            let regions = positive_iomega_axisymmetric_exterior_pml(
                0.16, 0.20, 0.16, 0.20, -0.16, 0.20, 1., 4.,
            );
            let legacy = AxisymmetricPmlHelmholtzForm::new(Complex64::new(k, 0.), regions);
            let legacy_action = assemble_bilinear(&legacy, &space, &space, &mesh, 4)
                .to_csr()
                .matvec(&pressure);
            let legacy_residual = legacy_action
                .iter()
                .zip(&bubble)
                .map(|(value, test)| value * test)
                .sum::<Complex64>()
                .norm()
                / scale;
            eprintln!("{name}, n={n}: weak residual={residual}, old metric={legacy_residual}");
            assert!(scale.is_finite() && scale > 1e-10);
            errors.push(residual);
            if n == 32 {
                assert!(residual < 0.01 && legacy_residual > 10. * residual);
            }
        }
        assert!(errors.windows(2).all(|pair| pair[1] < pair[0]));
    }
}
