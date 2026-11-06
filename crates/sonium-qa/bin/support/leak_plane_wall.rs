//! Selected fixed frictionless RGWALL plane projection and original candidate groups.

// Rust guideline compliant 2026-02-21
use sonium_qa::rad_parse::{CardKind, RadDeck, TypedCard};
use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub(crate) struct PlaneWall {
    pub(crate) point: [f64; 3],
    pub(crate) normal: [f64; 3],
    pub(crate) candidates: BTreeSet<i64>,
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Projection {
    pub(crate) predicted_penetration: bool,
    pub(crate) projected: bool,
    /// Impulse on the node, opposite the source F1/F2/F3 wall observation.
    pub(crate) node_impulse: [f64; 3],
    pub(crate) reported_work: f64,
    /// Predictor kinetic-energy loss; independent of source-reported work.
    pub(crate) kinetic_loss: f64,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
impl PlaneWall {
    /// Resolves the original fixed, frictionless, infinite plane and candidate groups.
    ///
    /// # Errors
    /// Rejects unsupported wall modes, invalid geometry, or invalid node groups.
    pub(crate) fn from_deck(deck: &RadDeck) -> Result<Self, String> {
        let cards: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind.as_str().starts_with("/RWALL/"))
            .collect();
        if cards.len() != 1 || cards[0].kind != CardKind::RwallPlane {
            return Err("expected one original plane wall".into());
        }
        let card = cards[0];
        let Some(TypedCard::Rwall(header)) = &card.typed else {
            return Err("missing typed plane wall".into());
        };
        if header.node != 0
            || header.slide != 0
            || header.grnds.len() != 2
            || card.fields.len() != 4
            || card.fields[1].iter().any(|v| v.parse::<f64>() != Ok(0.))
        {
            return Err("unsupported original plane wall controls".into());
        }
        let vector = |row: usize| -> Result<[f64; 3], String> {
            let values = card.fields[row]
                .iter()
                .map(|v| {
                    v.parse::<f64>()
                        .map_err(|_| "invalid plane coordinate".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?;
            values
                .try_into()
                .map_err(|_| "plane point needs three coordinates".into())
        };
        let point = vector(2)?;
        let other = vector(3)?;
        let delta = std::array::from_fn(|i| other[i] - point[i]);
        let length = dot(delta, delta).sqrt();
        if !length.is_finite() || length <= 0. || point.iter().any(|x| !x.is_finite()) {
            return Err("invalid plane wall normal".into());
        }
        let mut candidates =
            super::assembly::initial::group(deck, header.grnds[0], &mut BTreeSet::new())?;
        let excluded =
            super::assembly::initial::group(deck, header.grnds[1], &mut BTreeSet::new())?;
        candidates.retain(|id| !excluded.contains(id));
        if candidates.is_empty() {
            return Err("empty plane wall candidate group".into());
        }
        Ok(Self {
            point,
            normal: delta.map(|v| v / length),
            candidates,
        })
    }

    /// Projects closing predicted contacts before the original velocity kick.
    ///
    /// Inputs have already passed nodal validation. ITIED=0 leaves tangential
    /// motion unchanged, allows outward release, and does not repair positions.
    pub(crate) fn project(
        &self,
        position: [f64; 3],
        velocity: &mut [f64; 3],
        acceleration: &mut [f64; 6],
        mass: f64,
        previous_dt: f64,
        dt: f64,
    ) -> Projection {
        let velocity_dt = 0.5 * (previous_dt + dt);
        let predictor = std::array::from_fn(|i| velocity[i] + acceleration[i] * velocity_dt);
        let offset = std::array::from_fn(|i| position[i] + predictor[i] * dt - self.point[i]);
        if dot(offset, self.normal) > 0. {
            return Projection::default();
        }
        let mut result = Projection {
            predicted_penetration: true,
            ..Projection::default()
        };
        if dot(predictor, self.normal) > 0. {
            return result;
        }
        result.projected = true;
        let dv = dot(*velocity, self.normal);
        let da = dot(
            [acceleration[0], acceleration[1], acceleration[2]],
            self.normal,
        );
        let dvt = (dv + da * velocity_dt) * mass;
        let wall_impulse = self.normal.map(|n| dvt * n);
        // RGWALL forms FACT first, then TFXTN, then HALF*DT1*TFXTN.
        let work_rate = -(1. / velocity_dt) * dot(*velocity, wall_impulse);
        result.reported_work = 0.5 * previous_dt * work_rate;
        result.node_impulse = wall_impulse.map(|v| -v);
        for i in 0..3 {
            acceleration[i] -= da * self.normal[i];
            velocity[i] -= dv * self.normal[i];
        }
        let projected = std::array::from_fn(|i| velocity[i] + acceleration[i] * velocity_dt);
        result.kinetic_loss = 0.5 * mass * (dot(predictor, predictor) - dot(projected, projected));
        result
    }
}
