//! Original BOXBEAM physical input, deterministic perturbation, and native mesh state.
//!
//! Reads physical cards only. Captured source positions, masses, velocities,
//! matrix coefficients, and response histories are never initialization inputs.

// Rust guideline compliant 2026-10-09
use sha2::{Digest, Sha256};
use sonium_fem::{
    mesh::Point,
    physics::solid::{
        plasticity::law_metals::Law2State,
        shell::{
            QuadShellElement, ShellSection,
            crash::{LayerStates, Q4CrashGeom},
        },
    },
};
use sonium_qa::rad_parse::{CardKind, DeckCard, ElemType, LoadCard, RadDeck, TypedCard};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

type Vector = [f64; 3];

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) position: Vector,
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Quad {
    pub(crate) part: i64,
    pub(crate) nodes: [i64; 4],
    pub(crate) geometry: Q4CrashGeom,
}
#[derive(Debug, Clone)]
pub(crate) struct Interface {
    pub(crate) secondary: BTreeSet<i64>,
    pub(crate) masters: BTreeSet<i64>,
    pub(crate) card: DeckCard,
}
#[derive(Debug, Clone)]
pub(crate) struct Material {
    pub(crate) density: f64,
    pub(crate) young: f64,
    pub(crate) poisson: f64,
    pub(crate) hardening: [f64; 3],
}
#[derive(Debug, Clone)]
pub(crate) struct Model {
    pub(crate) nodes: BTreeMap<i64, Node>,
    pub(crate) quads: BTreeMap<i64, Quad>,
    pub(crate) fixed: BTreeSet<(i64, usize)>,
    pub(crate) driven: BTreeSet<i64>,
    pub(crate) imposed_velocity: f64,
    pub(crate) interfaces: BTreeMap<i64, Interface>,
    pub(crate) material: Material,
    pub(crate) end: f64,
    pub(crate) thickness_points: usize,
}

fn single(deck: &RadDeck, kind: CardKind, id: Option<i64>) -> Result<&DeckCard, String> {
    let mut cards = deck.cards.iter().filter(|c| c.kind == kind && c.id == id);
    let card = cards.next().ok_or("missing BOXBEAM card")?;
    if cards.next().is_some() {
        return Err("ambiguous BOXBEAM card".into());
    }
    Ok(card)
}
fn numbers(card: &DeckCard, row: usize) -> Result<Vec<f64>, String> {
    card.fields
        .get(row)
        .ok_or("missing BOXBEAM numeric row")?
        .iter()
        .map(|s| {
            s.parse::<f64>()
                .map_err(|_| "invalid BOXBEAM scalar".to_string())
        })
        .collect()
}
fn ids(card: &DeckCard) -> Result<Vec<i64>, String> {
    card.fields
        .iter()
        .flatten()
        .map(|s| s.parse().map_err(|_| "invalid BOXBEAM group member".into()))
        .collect()
}

/// Applies original zero-seed ALEAT noise in physical node-table order.
///
/// The pinned integer generator remains below signed 32-bit overflow. Its
/// dyadic output is exact in both source single precision and Rust f64.
/// Zero amplitude bypasses the generator, as HM_READ_RAND does.
///
/// # Errors
/// Rejects duplicate IDs, invalid coordinates/amplitude, or overflowing output.
pub(crate) fn perturb(
    ordered: &[(i64, Vector)],
    amplitude: f64,
) -> Result<BTreeMap<i64, Vector>, String> {
    if !amplitude.is_finite() || amplitude < 0. {
        return Err("invalid random amplitude".into());
    }
    let mut state = 0_u32;
    let mut nodes = BTreeMap::new();
    for &(id, mut position) in ordered {
        if position.iter().any(|v| !v.is_finite()) {
            return Err("invalid random input coordinate".into());
        }
        if amplitude > 0. {
            for x in &mut position {
                state = (25173 * state + 13849) % 65536;
                *x += amplitude * ((f64::from(state) - 32768.) / 32768.);
            }
        }
        if position.iter().any(|v| !v.is_finite()) || nodes.insert(id, position).is_some() {
            return Err("duplicate node or overflowing random coordinate".into());
        }
    }
    Ok(nodes)
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Constructs the original V4, ISHFRAM=2 shell frame and center operators.
///
/// # Errors
/// Rejects collapsed frames or invalid shell geometry.
pub(crate) fn geometry(corners: [Vector; 4], section: ShellSection) -> Result<Q4CrashGeom, String> {
    let normalize = |v: Vector| -> Result<Vector, String> {
        let length = dot(v, v).sqrt();
        if !length.is_finite() || length <= 0. {
            return Err("degenerate BOXBEAM V4 frame".into());
        }
        Ok(v.map(|x| x / length))
    };
    let a = std::array::from_fn(|i| corners[1][i] - corners[0][i] + corners[2][i] - corners[3][i]);
    let b = std::array::from_fn(|i| corners[2][i] - corners[1][i] + corners[3][i] - corners[0][i]);
    let normal = cross(a, b);
    let correction = cross(b, normal);
    let b2 = dot(b, b);
    let ex = normalize(std::array::from_fn(|i| a[i] * b2 + correction[i]))?;
    let ez = normalize(normal)?;
    let ey = normalize(cross(ez, ex))?;
    let p = corners.map(|p| Point::new_3d(p[0], p[1], p[2]));
    let mut quad = QuadShellElement::from_points_with_section(
        [0, 1, 2, 3],
        &p[0],
        &p[1],
        &p[2],
        &p[3],
        section,
    );
    quad.rotation = [
        ex[0], ey[0], ez[0], ex[1], ey[1], ez[1], ex[2], ey[2], ez[2],
    ];
    for (i, p) in corners.iter().enumerate() {
        let delta = std::array::from_fn(|d| p[d] - quad.origin[d]);
        quad.local_coords[i] = (dot(delta, ex), dot(delta, ey));
        quad.warp[i] = dot(delta, ez);
    }
    Q4CrashGeom::from_quad(&quad).map_err(|e| e.to_string())
}

fn shell_group(deck: &RadDeck, id: i64) -> Result<BTreeSet<i64>, String> {
    ids(single(deck, CardKind::GrshelShel, Some(id))?).map(|v| v.into_iter().collect())
}
fn node_group(
    deck: &RadDeck,
    id: i64,
    quads: &BTreeMap<i64, Quad>,
) -> Result<BTreeSet<i64>, String> {
    let cards: Vec<_> = deck
        .cards
        .iter()
        .filter(|c| {
            c.id == Some(id)
                && matches!(
                    c.kind,
                    CardKind::GrnodNode | CardKind::GrnodPart | CardKind::GrnodGrshel
                )
        })
        .collect();
    if cards.len() != 1 {
        return Err("missing or ambiguous BOXBEAM node group".into());
    }
    let card = cards[0];
    let members: BTreeSet<_> = ids(card)?.into_iter().collect();
    match card.kind {
        CardKind::GrnodNode => Ok(members),
        CardKind::GrnodPart => Ok(quads
            .values()
            .filter(|q| members.contains(&q.part))
            .flat_map(|q| q.nodes)
            .collect()),
        CardKind::GrnodGrshel => {
            let mut result = BTreeSet::new();
            for group in members {
                for shell in shell_group(deck, group)? {
                    result.extend(
                        quads
                            .get(&shell)
                            .ok_or("unknown BOXBEAM group shell")?
                            .nodes,
                    );
                }
            }
            Ok(result)
        }
        _ => Err("unsupported BOXBEAM node group".into()),
    }
}

impl Model {
    /// Initializes the original five surface-sampled material states for a shell.
    ///
    /// COQINI uses piecewise-linear membrane integration and legacy f32 moment
    /// coefficients. Its five-point rule is different from Gauss integration.
    ///
    /// # Errors
    /// Rejects unknown shells or invalid thickness/integration controls.
    pub(crate) fn layers(&self, id: i64) -> Result<LayerStates<Law2State>, String> {
        let thickness = self
            .quads
            .get(&id)
            .ok_or("unknown BOXBEAM layer shell")?
            .geometry
            .thickness;
        if self.thickness_points != 5 {
            return Err("unsupported BOXBEAM thickness rule".into());
        }
        let mut layers = LayerStates::new_piecewise_linear(Law2State::new(0.), 5, thickness)
            .map_err(|e| e.to_string())?;
        let coefficients = [
            -f64::from(0.052_083_3_f32),
            -0.0625,
            0.,
            0.0625,
            f64::from(0.052_083_3_f32),
        ];
        let coordinates = [-0.5, -0.25, 0., 0.25, 0.5];
        let weights = [0.125, 0.25, 0.25, 0.25, 0.125];
        for (i, point) in layers.points.iter_mut().enumerate() {
            // Use table-times-thickness arithmetic, without repeated dz sums.
            point.z = coordinates[i] * thickness;
            point.weight = weights[i] * thickness;
            point.moment_weight = coefficients[i] * thickness * thickness;
        }
        Ok(layers)
    }
    /// Initializes every original node and shell from hash-pinned physical cards.
    ///
    /// # Errors
    /// Rejects changed physical inputs or invalid/unsupported model controls.
    pub(crate) fn original() -> Result<Self, String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("decks/ams_original/boxbeam");
        for (name, expected) in [
            (
                "BOXBEAM_0000.rad",
                "57d9e040f0175d81fac6d80493ac8f2d53c09fd71854af3acae6654ef98e5d41",
            ),
            (
                "BOXBEAM_0001.rad",
                "4f0ef423a35af5e020069dda9ce379347806906488c97f25d510dba916c0b06f",
            ),
            (
                "qadiags.inc",
                "130b846f8a588888aa1839d18a7a147c1f8f9d5c2fcf93f92ff85dac96609a26",
            ),
        ] {
            if format!(
                "{:x}",
                Sha256::digest(std::fs::read(root.join(name)).map_err(|e| e.to_string())?)
            ) != expected
            {
                return Err("original BOXBEAM physical input checksum changed".into());
            }
        }
        let deck = RadDeck::parse_file(root.join("BOXBEAM_0000.rad")).map_err(|e| e.to_string())?;
        Self::from_deck(&deck)
    }

    /// Resolves the original geometry, groups, material, constraints and surfaces.
    ///
    /// # Errors
    /// Rejects incomplete meshes, invalid groups, or unsupported physical controls.
    pub(crate) fn from_deck(deck: &RadDeck) -> Result<Self, String> {
        single(deck, CardKind::ShfraV4, None)?;
        let amplitude = numbers(single(deck, CardKind::Random, None)?, 0)?;
        if amplitude.len() != 1 {
            return Err("unsupported BOXBEAM random controls".into());
        }
        let ordered: Vec<_> = deck
            .cards
            .iter()
            .filter_map(|c| match &c.typed {
                Some(TypedCard::Nodes(n)) => Some(n),
                _ => None,
            })
            .flatten()
            .map(|n| (n.id, [n.x, n.y, n.z]))
            .collect();
        let mut nodes: BTreeMap<_, _> = perturb(&ordered, amplitude[0])?
            .into_iter()
            .map(|(id, position)| {
                (
                    id,
                    Node {
                        position,
                        mass: 0.,
                        inertia: 0.,
                    },
                )
            })
            .collect();
        let material = single(deck, CardKind::MatPlasJohns, Some(2))?;
        let rho = numbers(material, 0)?;
        let elastic = numbers(material, 1)?;
        let plastic = numbers(material, 2)?;
        if rho.len() != 2
            || elastic.len() != 2
            || plastic.len() != 5
            || plastic[3] != 0.
            || plastic[4] != 0.
            || rho
                .iter()
                .chain(&elastic)
                .chain(&plastic)
                .any(|v| !v.is_finite())
        {
            return Err("unsupported BOXBEAM LAW2 controls".into());
        }
        if rho[0] <= 0.
            || rho[0] != rho[1]
            || elastic[0] <= 0.
            || elastic[1] <= -1.
            || elastic[1] >= 0.5
            || plastic[..3].iter().any(|v| *v < 0.)
        {
            return Err("invalid BOXBEAM LAW2 parameters".into());
        }
        for row in 3..material.fields.len() {
            if numbers(material, row)?.iter().any(|&v| v != 0.) {
                return Err("unsupported BOXBEAM thermal/rate controls".into());
            }
        }
        let material = Material {
            density: rho[0],
            young: elastic[0],
            poisson: elastic[1],
            hardening: [plastic[0], plastic[1], plastic[2]],
        };
        let prop = single(deck, CardKind::PropShell, Some(2))?;
        let dimensions = numbers(prop, 2)?;
        if dimensions.len() != 6 || dimensions[0] != 5. {
            return Err("unsupported BOXBEAM integration controls".into());
        }
        let section = ShellSection::new(
            material.young,
            material.poisson,
            dimensions[2],
            material.density,
        );
        let mut quads = BTreeMap::new();
        for card in &deck.cards {
            if let Some(TypedCard::Elems(block)) = &card.typed {
                if block.etype != ElemType::Shell {
                    return Err("unsupported BOXBEAM element family".into());
                }
                let part = card.id.ok_or("missing BOXBEAM part")?;
                let part_card = single(deck, CardKind::Part, Some(part))?;
                if !matches!(&part_card.typed,Some(TypedCard::Part(p)) if p.mat==2 && p.prop==2) {
                    return Err("unsupported BOXBEAM material/property association".into());
                }
                for e in &block.elems {
                    let connectivity: [i64; 4] = e
                        .nodes
                        .clone()
                        .try_into()
                        .map_err(|_| "invalid BOXBEAM quad")?;
                    let mut corners = [[0.; 3]; 4];
                    for (slot, id) in connectivity.iter().enumerate() {
                        corners[slot] = nodes.get(id).ok_or("unknown BOXBEAM corner")?.position;
                    }
                    let geometry = geometry(corners, section)?;
                    let masses = geometry.lumped_masses(material.density);
                    for (slot, id) in connectivity.iter().enumerate() {
                        let node = nodes.get_mut(id).ok_or("unknown BOXBEAM mass node")?;
                        node.mass += masses[6 * slot];
                        // Ordinary COQM inertia includes area/9 stabilization.
                        node.inertia +=
                            masses[6 * slot + 3] + masses[6 * slot] * geometry.area / 9.;
                    }
                    if quads
                        .insert(
                            e.id,
                            Quad {
                                part,
                                nodes: connectivity,
                                geometry,
                            },
                        )
                        .is_some()
                    {
                        return Err("duplicate BOXBEAM shell".into());
                    }
                }
            }
        }
        if nodes.len() != 979
            || quads.len() != 897
            || nodes.values().any(|n| {
                !n.mass.is_finite() || n.mass <= 0. || !n.inertia.is_finite() || n.inertia <= 0.
            })
        {
            return Err("incomplete original BOXBEAM mesh or mass".into());
        }
        let mut fixed = BTreeSet::new();
        for card in &deck.cards {
            if let Some(TypedCard::Bcs(b)) = &card.typed {
                if b.skew != Some(0) {
                    return Err("unsupported BOXBEAM boundary frame".into());
                }
                let group = node_group(deck, b.grnod.ok_or("missing boundary group")?, &quads)?;
                let code = b.tra.clone() + &b.rot;
                if code.len() != 6 || !code.bytes().all(|c| c == b'0' || c == b'1') {
                    return Err("invalid BOXBEAM boundary mask".into());
                }
                for n in group {
                    if !nodes.contains_key(&n) {
                        return Err("unknown constrained BOXBEAM node".into());
                    }
                    for (axis, b) in code.bytes().enumerate() {
                        if b == b'1' {
                            fixed.insert((n, axis));
                        }
                    }
                }
            }
        }
        let imposed = single(deck, CardKind::Impvel, Some(1))?;
        let Some(TypedCard::Load(LoadCard::Impvel(load))) = &imposed.typed else {
            return Err("invalid BOXBEAM imposed velocity".into());
        };
        if load.dir != "Z" || load.skew != 0 || load.sens != 0 || load.funct != 1 {
            return Err("unsupported BOXBEAM imposed velocity".into());
        }
        let function = single(deck, CardKind::Funct, Some(1))?;
        for row in 0..function.fields.len() {
            let values = numbers(function, row)?;
            if values.len() != 2 || values[1] != 1. {
                return Err("nonconstant BOXBEAM velocity function".into());
            }
        }
        let driven = node_group(deck, load.grnod, &quads)?;
        if driven.len() != 4 || driven.iter().any(|n| fixed.contains(&(*n, 2))) {
            return Err("invalid BOXBEAM impactor constraints".into());
        }
        let mut interfaces = BTreeMap::new();
        for card in &deck.cards {
            if let Some(TypedCard::Inter(inter)) = &card.typed {
                if inter.itype != 7 || inter.head.len() < 2 {
                    return Err("unsupported BOXBEAM interface".into());
                }
                let secondary = node_group(deck, inter.head[0], &quads)?;
                let surface = deck
                    .cards
                    .iter()
                    .find(|c| {
                        c.id == Some(inter.head[1])
                            && matches!(c.kind, CardKind::SurfPart | CardKind::SurfGrshel)
                    })
                    .ok_or("unknown BOXBEAM main surface")?;
                let members: BTreeSet<_> = ids(surface)?.into_iter().collect();
                let mut masters = BTreeSet::new();
                if surface.kind == CardKind::SurfPart {
                    masters.extend(
                        quads
                            .iter()
                            .filter(|(_, q)| members.contains(&q.part))
                            .map(|(&id, _)| id),
                    );
                } else {
                    for group in members {
                        masters.extend(shell_group(deck, group)?);
                    }
                }
                if secondary.is_empty()
                    || masters.is_empty()
                    || !secondary.iter().all(|n| nodes.contains_key(n))
                    || !masters.iter().all(|e| quads.contains_key(e))
                {
                    return Err("incomplete BOXBEAM contact surface".into());
                }
                interfaces.insert(
                    card.id.ok_or("missing interface ID")?,
                    Interface {
                        secondary,
                        masters,
                        card: card.clone(),
                    },
                );
            }
        }
        if interfaces.len() != 2 {
            return Err("incomplete original BOXBEAM contacts".into());
        }
        Ok(Self {
            nodes,
            quads,
            fixed,
            driven,
            imposed_velocity: load.fy.unwrap_or(1.),
            interfaces,
            material,
            end: 8.01,
            thickness_points: 5,
        })
    }
}
