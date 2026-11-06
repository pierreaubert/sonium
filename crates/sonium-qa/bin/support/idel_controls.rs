//! Admits the original IDEL controller branch without floor activation.
//!
//! CST element freezing, nodal mass scaling and DEL removal are inactive only
//! while their physical bounds exceed the original engine's thresholds. Reject
//! activation before committing a drift; refinement caps are not those bounds.

// Rust guideline compliant 2026-10-09
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Debug)]
pub(crate) struct Controls {
    pub(crate) factor: f64,
    pub(crate) shell_floor: f64,
    pub(crate) triangle_floor: f64,
    pub(crate) nodal_floor: f64,
    pub(crate) contact_del_floor: f64,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct Admission {
    pub(crate) shell_dt: f64,
    pub(crate) nodal_dt: f64,
    pub(crate) contact_kinematic_dt: f64,
}

impl Controls {
    /// Uses the admitted source refinement's fixed CST targets without added mass.
    ///
    /// Physical inputs, safety factor and DEL threshold retain their originals.
    /// Only the numerical CST targets change, matching both dense source levels.
    ///
    /// # Errors
    /// Rejects changed original engine cards before applying this fixed policy.
    pub(crate) fn refined() -> Result<Self, String> {
        let mut c = Self::original()?;
        // source_dense_validation_v1.json admits this same target at both levels.
        c.shell_floor = 1e-12;
        c.triangle_floor = 1e-12;
        c.nodal_floor = 1e-12;
        Ok(c)
    }

    /// Reads numerical controls from the original hash-checked engine cards.
    ///
    /// # Errors
    /// Rejects missing, malformed, inconsistent or unsupported control cards.
    pub(crate) fn original() -> Result<Self, String> {
        let engine = include_str!("../../decks/idel_original/IDEL8_0001.rad");
        if format!("{:x}", Sha256::digest(engine.as_bytes()))
            != "be29e17d343154c233883b9b1befab34db9a9ac340acfb9811e54bc1e8976257"
        {
            return Err("changed original IDEL controller cards".into());
        }
        let mut cards = BTreeMap::new();
        let mut active = "";
        for line in engine.lines().map(str::trim) {
            if line.is_empty() || line.starts_with(['#', '$']) {
                continue;
            }
            if line.starts_with('/') {
                active = line;
            } else if active.starts_with("/DT") {
                let values = line
                    .split_whitespace()
                    .map(|v| v.parse::<f64>().map_err(|e| e.to_string()))
                    .collect::<Result<Vec<_>, _>>()?;
                if values.len() != 2
                    || values.iter().any(|v| !v.is_finite())
                    || cards.insert(active, [values[0], values[1]]).is_some()
                {
                    return Err("invalid original IDEL timestep card".into());
                }
            }
        }
        let get = |key| {
            cards
                .get(key)
                .copied()
                .ok_or_else(|| format!("missing IDEL {key}"))
        };
        let [factor, global_floor] = get("/DT")?;
        let [brick_factor, brick_floor] = get("/DT/BRICK/CST/0")?;
        let [shell_factor, shell_floor] = get("/DT/SHELL/CST")?;
        let [triangle_factor, triangle_floor] = get("/DT/SH_3N/CST")?;
        let [nodal_factor, nodal_floor] = get("/DT/INTER/CST")?;
        let [contact_factor, contact_del_floor] = get("/DT/INTER/DEL")?;
        if cards.len() != 6
            || factor <= 0.
            || global_floor != 0.
            || [
                brick_factor,
                shell_factor,
                triangle_factor,
                nodal_factor,
                contact_factor,
            ]
            .into_iter()
            .any(|f| f != factor)
            || [
                brick_floor,
                shell_floor,
                triangle_floor,
                nodal_floor,
                contact_del_floor,
            ]
            .into_iter()
            .any(|f| f <= 0.)
        {
            return Err("unsupported original IDEL timestep controls".into());
        }
        // All 24 bricks belong to the rigid plate: their deformable-element CST
        // branch is absent. Model::original checks that physical ownership.
        Ok(Self {
            factor,
            shell_floor,
            triangle_floor,
            nodal_floor,
            contact_del_floor,
        })
    }

    /// Checks the physical controller limits before committing an unchanged-mass step.
    ///
    /// # Errors
    /// Rejects nonfinite/nonpositive bounds or any active floor branch. Active
    /// freezing, mass scaling and DEL thresholds require separate implementations.
    pub(crate) fn admit(
        &self,
        shell_dt: f64,
        nodal_dt: f64,
        contact_kinematic_dt: f64,
    ) -> Result<Admission, String> {
        if [shell_dt, nodal_dt, contact_kinematic_dt]
            .into_iter()
            .any(|x| !x.is_finite() || x <= 0.)
        {
            return Err("invalid IDEL physical controller bound".into());
        }
        // CDT3/C3DT3 use <= for CST, DTNODA uses < for mass scaling,
        // and I7FOR3 uses <= on the unscaled half-clearance time for DEL.
        if shell_dt <= self.shell_floor.max(self.triangle_floor)
            || nodal_dt < self.nodal_floor
            || contact_kinematic_dt <= self.contact_del_floor
        {
            return Err(format!(
                "IDEL controller floor activation requires physical state changes: shell={shell_dt},nodal={nodal_dt},contact={contact_kinematic_dt}"
            ));
        }
        Ok(Admission {
            shell_dt,
            nodal_dt,
            contact_kinematic_dt,
        })
    }
}
