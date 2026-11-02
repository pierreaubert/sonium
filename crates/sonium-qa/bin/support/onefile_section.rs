//! Original shell section's moving frame and accumulated force/moment histories.

// Rust guideline compliant 2026-02-21
use super::State;

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| a[d] - b[d])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|d| a[d] * b[d]).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: [f64; 3]) -> Result<[f64; 3], String> {
    let length = dot(a, a).sqrt();
    if !length.is_finite() || length <= 0. {
        return Err("degenerate onefile section frame".into());
    }
    Ok(a.map(|v| v / length))
}

impl State {
    /// Accumulates the original nine section fields over the velocity interval.
    ///
    /// SECTION_SKEW IFRAM=0 uses axis 13→813 and normal from node 413.
    /// The moment origin projects node 413 onto that axis. SECTION_C adds the
    /// selected elements' internal nodal forces and moments with positive sign.
    ///
    /// # Errors
    /// Rejects invalid intervals, nonfinite loads or a degenerate moving frame.
    pub fn record_section(&mut self, velocity_dt: f64) -> Result<(), String> {
        if !velocity_dt.is_finite()
            || velocity_dt <= 0.
            || self
                .section_force
                .values()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("invalid onefile section interval or load".into());
        }
        let x1 = self.position[&13];
        let x2 = self.position[&813];
        let x3 = self.position[&413];
        let ex = unit(sub(x2, x1))?;
        let ez = unit(cross(ex, sub(x3, x1)))?;
        let ey = unit(cross(ez, ex))?;
        let distance = dot(sub(x3, x1), ex);
        let origin = std::array::from_fn(|d| x1[d] + distance * ex[d]);
        for (&n, f) in &self.section_force {
            let force = [f[0], f[1], f[2]];
            let normal = dot(force, ez);
            let mut moment = cross(sub(self.position[&n], origin), force);
            for d in 0..3 {
                moment[d] += f[3 + d];
                self.section_history[d] += velocity_dt * normal * ez[d];
                self.section_history[3 + d] += velocity_dt * (force[d] - normal * ez[d]);
            }
            for (d, axis) in [ex, ey, ez].into_iter().enumerate() {
                self.section_history[6 + d] += velocity_dt * dot(moment, axis);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_section_frame_projects_force_and_includes_nodal_couple() {
        let mut s = State::original().unwrap();
        assert_eq!(s.section_elements.len(), 16);
        assert_eq!(s.section_force.len(), 17);
        s.section_force.insert(13, [20., 0., 0., 0., 10., 0.]);
        s.record_section(0.1).unwrap();
        assert_eq!(s.section_history, [2., 0., 0., 0., 0., 0., -1., -80., 0.]);
    }
    #[test]
    fn section_extracts_only_the_listed_side_under_uniform_extension() {
        let mut s = State::original().unwrap();
        for (&n, v) in s.velocity.iter_mut() {
            v[0] = 1e-4 * s.position[&n][0];
        }
        s.shell_forces(1e-4).unwrap();
        s.record_section(1e-4).unwrap();
        assert!(s.section_history[0] > 0.);
        assert_eq!(s.section_history[1], 0.);
        assert_eq!(s.section_history[2], 0.);
    }
}
