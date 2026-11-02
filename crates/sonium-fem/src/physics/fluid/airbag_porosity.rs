//! Constant fabric permeability for the original LAW19/LAW58 airbag decks.

// Rust guideline compliant 2026-02-21

/// Contact treatment in the AIRBAGB1 fabric-area calculation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FabricContact {
    /// No contacting interface (`INTBAG=0`); all fabric area contributes.
    #[default]
    None,
    /// Contact blocks the covered area (`IBLOCKAGE=1`).
    ExcludeBlocked,
    /// Covered area contributes with the material's contact-area coefficient.
    PermeableBlocked,
}

/// Constant `/LEAK/MAT` permeability (`Ileak=1`).
///
/// `LC * AC` scales current geometric area; `AC'` scales the contact-covered
/// contribution. These parameters affect gas outflow, never fabric stress.
/// Time/pressure-dependent and strain-dependent leakage formulations are
/// separate laws and are not represented by this type.
///
/// # Examples
///
/// ```
/// use sonium_fem::physics::fluid::airbag::{FabricContact, FabricPorosity};
/// let cloth = FabricPorosity::new(1.0, 1.0, 0.0).unwrap();
/// let areas = cloth.effective_areas(100.0, 0.25, FabricContact::ExcludeBlocked).unwrap();
/// assert_eq!(areas, [75.0, 0.0]);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FabricPorosity {
    leakage: f64,
    area: f64,
    contact: f64,
}

impl FabricPorosity {
    /// Creates the constant leakage law from processed material coefficients.
    ///
    /// The starter clamps `AC'` to `[0,1]` before calling this API.
    ///
    /// # Errors
    /// Rejects nonfinite or negative coefficients, overflowing `LC * AC`,
    /// and a contact coefficient outside `[0,1]`.
    pub fn new(leakage: f64, area: f64, contact: f64) -> Result<Self, String> {
        if ![leakage, area, contact]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
            || contact > 1.
            || !(leakage * area).is_finite()
        {
            return Err("invalid constant fabric permeability coefficients".into());
        }
        Ok(Self {
            leakage,
            area,
            contact,
        })
    }

    /// Returns the unblocked and contact-covered effective flow areas.
    ///
    /// `area` is the current surface area, and `blocked_fraction` is the
    /// structural contact coverage `PORO` used by AIRBAGB1. A zero contact
    /// coefficient closes the covered portion. With no contact interface,
    /// the source deliberately ignores the coverage value.
    ///
    /// # Errors
    /// Rejects nonfinite/negative area, coverage outside `[0,1]`, or overflow.
    pub fn effective_areas(
        &self,
        area: f64,
        blocked_fraction: f64,
        contact: FabricContact,
    ) -> Result<[f64; 2], String> {
        if !area.is_finite()
            || area < 0.
            || !blocked_fraction.is_finite()
            || !(0. ..=1.).contains(&blocked_fraction)
        {
            return Err("invalid fabric area or contact coverage".into());
        }
        let factor = self.leakage * self.area;
        // Preserve the source's product grouping: first SVTFAC=LC*AC,
        // then its geometric/contact factors. Do not clamp the result.
        let areas = match contact {
            FabricContact::None => [area * factor, 0.],
            FabricContact::ExcludeBlocked => [(1. - blocked_fraction) * area * factor, 0.],
            FabricContact::PermeableBlocked => [
                (1. - blocked_fraction) * area * factor,
                self.contact * blocked_fraction * area * factor,
            ],
        };
        if !areas.iter().all(|v| v.is_finite()) || !(areas[0] + areas[1]).is_finite() {
            return Err("fabric flow area overflow".into());
        }
        Ok(areas)
    }
}

/// Gas-side observation of one porous fabric surface.
#[derive(Debug, Clone, Copy, Default)]
pub struct PorousSample {
    /// Current effective leakage area including the covered contribution.
    pub open_area: f64,
    /// Common isentropic exit speed after the joint vent/porosity limiter.
    pub velocity: f64,
    /// Outgoing mass rate computed in the latest B-phase.
    pub mass_rate: f64,
    /// Outgoing enthalpy rate computed in the latest B-phase.
    pub energy_rate: f64,
    /// Cumulative mass leaving this surface, consumed by A-phases.
    pub mass_out: f64,
    /// Cumulative enthalpy leaving this surface, consumed by A-phases.
    pub energy_out: f64,
}

/// Current structural geometry and gas-flow state of one porous surface.
///
/// The structural solver updates geometry/contact coverage before the gas
/// B-phase. Flow and cumulative losses are advanced by `Chambers`, using
/// the same gas mixture and joint limiter as all ordinary vents.
#[derive(Debug, Clone)]
pub struct PorousSurface {
    law: FabricPorosity,
    area: f64,
    blocked_fraction: f64,
    contact: FabricContact,
    pub(super) flow: PorousSample,
}

impl PorousSurface {
    /// Creates a surface with validated geometry and zero accumulated flow.
    ///
    /// # Errors
    /// Rejects invalid geometry/contact coverage or an overflowing flow area.
    pub fn new(
        law: FabricPorosity,
        area: f64,
        blocked_fraction: f64,
        contact: FabricContact,
    ) -> Result<Self, String> {
        law.effective_areas(area, blocked_fraction, contact)?;
        Ok(Self {
            law,
            area,
            blocked_fraction,
            contact,
            flow: PorousSample::default(),
        })
    }

    /// Updates structural geometry without changing previous gas fluxes or losses.
    ///
    /// # Errors
    /// Rejects invalid geometry/contact coverage atomically, preserving old state.
    pub fn update_geometry(
        &mut self,
        area: f64,
        blocked_fraction: f64,
        contact: FabricContact,
    ) -> Result<(), String> {
        self.law.effective_areas(area, blocked_fraction, contact)?;
        self.area = area;
        self.blocked_fraction = blocked_fraction;
        self.contact = contact;
        Ok(())
    }

    /// Returns the latest gas-side surface observation.
    pub fn sample(&self) -> PorousSample {
        self.flow
    }

    pub(super) fn effective_area(&self) -> f64 {
        self.law
            .effective_areas(self.area, self.blocked_fraction, self.contact)
            .expect("validated porous surface geometry")
            .iter()
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_area_and_blockage_match_compiled_original_source() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/fabric_porosity_source.json"
        ))
        .unwrap();
        let controls = fixture["controls"].as_array().unwrap();
        assert_eq!(controls.len(), 972);
        for row in controls {
            let value = |key: &str| row[key].as_f64().unwrap();
            let law = FabricPorosity::new(
                value("leakage"),
                value("area_coefficient"),
                value("contact_coefficient"),
            )
            .unwrap();
            let mode = match row["contact"].as_u64().unwrap() {
                0 => FabricContact::None,
                1 => FabricContact::ExcludeBlocked,
                2 => FabricContact::PermeableBlocked,
                _ => unreachable!(),
            };
            let actual = law
                .effective_areas(value("area"), value("blocked_fraction"), mode)
                .unwrap();
            for (i, result) in actual.iter().enumerate() {
                let expected = row["expected"][i].as_f64().unwrap();
                assert!(
                    (result - expected).abs() <= 1e-14 * (1. + expected.abs()),
                    "{row}"
                );
            }
        }
    }

    #[test]
    fn geometry_rejection_preserves_the_previous_physical_surface() {
        let law = FabricPorosity::new(1., 1., 0.).unwrap();
        let mut surface =
            PorousSurface::new(law, 12., 0.25, FabricContact::ExcludeBlocked).unwrap();
        assert_eq!(surface.effective_area(), 9.);
        for (area, blocked) in [
            (-1., 0.),
            (f64::NAN, 0.),
            (1., -0.1),
            (1., 1.1),
            (1., f64::INFINITY),
        ] {
            assert!(
                surface
                    .update_geometry(area, blocked, FabricContact::None)
                    .is_err()
            );
            assert_eq!(surface.effective_area(), 9.);
        }
        assert!(FabricPorosity::new(-1., 1., 0.).is_err());
        assert!(FabricPorosity::new(1., 1., 1.1).is_err());
        assert!(FabricPorosity::new(f64::MAX, 2., 0.).is_err());
        assert!(
            FabricPorosity::new(2., 1., 0.)
                .unwrap()
                .effective_areas(f64::MAX, 0., FabricContact::None)
                .is_err()
        );
    }
}
