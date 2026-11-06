//! Original LAW58 physical mesh, reference material state and reference-geometry mass.

// Rust guideline compliant 2026-10-09

use sonium_fem::physics::solid::{
    plasticity::fabric58::{ExplicitFabric58, Fabric58Card},
    shell::{
        fabric_mass::{FabricShellMass, QuadInertia},
        fabric58_geometry::{
            Fabric58QuadInput, Fabric58QuadReference, Fabric58TriInput, Fabric58TriReference,
        },
    },
};
use sonium_qa::rad_parse::{CardKind, DeckCard, ElemType, RadDeck, TypedCard};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
#[path = "leak_element_order.rs"]
mod ordering;

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) folded: [f64; 3],
    pub(crate) reference: [f64; 3],
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
    pub(crate) translation_fixed: bool,
}
#[derive(Debug, Clone, Copy)]
pub(crate) enum ReferenceGeometry {
    Quad(Fabric58QuadReference),
    Tr3(Fabric58TriReference),
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct NumericalParameters {
    pub(crate) density: f64,
    pub(crate) young: f64,
    pub(crate) a11: f64,
    pub(crate) damping: f64,
    pub(crate) membrane_hourglass: f64,
    pub(crate) flexural_hourglass: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Element {
    pub(crate) geometry: ReferenceGeometry,
    pub(crate) law: ExplicitFabric58,
    pub(crate) thickness: f64,
    pub(crate) numerical: NumericalParameters,
    pub(crate) nodes: Vec<i64>,
    pub(crate) mass: Vec<f64>,
    pub(crate) inertia: Vec<f64>,
    pub(crate) initial_energy: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct InitialState {
    pub(crate) nodes: BTreeMap<i64, Node>,
    pub(crate) elements: BTreeMap<i64, Element>,
    pub(crate) element_order: Vec<i64>,
    pub(crate) scatter_order: Vec<(i64, usize)>,
}
pub(crate) fn group(
    deck: &RadDeck,
    id: i64,
    active: &mut BTreeSet<i64>,
) -> Result<BTreeSet<i64>, String> {
    if !active.insert(id) {
        return Err(format!("cyclic node group {id}"));
    }
    let candidates: Vec<_> = deck
        .cards
        .iter()
        .filter(|c| {
            c.id == Some(id) && matches!(c.kind, CardKind::GrnodNode | CardKind::GrnodGrnod)
        })
        .collect();
    if candidates.len() != 1 {
        return Err(format!("missing or ambiguous node group {id}"));
    }
    let c = candidates[0];
    let ids: Vec<i64> = c
        .fields
        .iter()
        .flatten()
        .map(|v| {
            v.parse()
                .map_err(|_| format!("invalid node group entry {v}"))
        })
        .collect::<Result<_, _>>()?;
    let mut result = BTreeSet::new();
    for value in ids {
        if c.kind == CardKind::GrnodNode {
            result.insert(value);
        } else {
            result.extend(group(deck, value, active)?);
        }
    }
    active.remove(&id);
    Ok(result)
}

fn scalar(card: &DeckCard, row: usize, column: usize) -> Result<f64, String> {
    card.fields
        .get(row)
        .and_then(|r| r.get(column))
        .ok_or_else(|| "missing shell property field".to_owned())?
        .parse()
        .map_err(|_| "invalid shell property scalar".to_owned())
}

pub(crate) fn initialize(path: &Path) -> Result<InitialState, String> {
    let deck = RadDeck::parse_file(path).map_err(|e| e.to_string())?;
    let mut nodes = BTreeMap::new();
    for c in &deck.cards {
        if let Some(TypedCard::Nodes(values)) = &c.typed {
            for n in values {
                if nodes
                    .insert(
                        n.id,
                        Node {
                            folded: [n.x, n.y, n.z],
                            reference: [f64::NAN; 3],
                            mass: 0.,
                            inertia: 0.,
                            translation_fixed: false,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("duplicate node {}", n.id));
                }
            }
        }
    }
    let reference =
        std::fs::read_to_string(path.with_file_name("REFSTA_file")).map_err(|e| e.to_string())?;
    let mut seen = BTreeSet::new();
    for line in reference.lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 4 {
            return Err("invalid reference coordinate row".into());
        }
        let id: i64 = fields[0].parse().map_err(|_| "invalid reference node id")?;
        let mut coordinates = [0.; 3];
        for i in 0..3 {
            coordinates[i] = fields[i + 1]
                .parse()
                .map_err(|_| "invalid reference coordinate")?;
        }
        if !seen.insert(id) {
            return Err(format!("duplicate reference node {id}"));
        }
        nodes
            .get_mut(&id)
            .ok_or_else(|| format!("unknown reference node {id}"))?
            .reference = coordinates;
    }
    if seen.len() != nodes.len() || nodes.len() != 602 {
        return Err("incomplete original reference mesh".into());
    }
    for c in &deck.cards {
        if let Some(TypedCard::Bcs(bcs)) = &c.typed {
            if bcs.tra != "111" || bcs.rot != "000" || bcs.skew != Some(0) {
                return Err("unsupported original boundary condition".into());
            }
            let ids = group(
                &deck,
                bcs.grnod.ok_or("missing boundary node group")?,
                &mut BTreeSet::new(),
            )?;
            for id in ids {
                nodes
                    .get_mut(&id)
                    .ok_or("unknown fixed node")?
                    .translation_fixed = true;
            }
        }
    }
    let mut elements = BTreeMap::new();
    for c in &deck.cards {
        let Some(TypedCard::Elems(block)) = &c.typed else {
            continue;
        };
        if !matches!(block.etype, ElemType::Shell | ElemType::Tri) {
            return Err("unsupported LAW58 element family".into());
        }
        let part = deck
            .cards
            .iter()
            .find_map(|p| {
                if p.id == c.id {
                    if let Some(TypedCard::Part(p)) = &p.typed {
                        Some(p)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .ok_or("missing LAW58 shell part")?;
        if part.thick.is_some_and(|v| v != 0.) {
            return Err("unsupported LAW58 part thickness override".into());
        }
        let property = deck
            .cards
            .iter()
            .find(|p| p.id == Some(part.prop) && matches!(&p.typed, Some(TypedCard::Prop(_))))
            .ok_or("missing LAW58 shell property")?;
        if !matches!(&property.typed,Some(TypedCard::Prop(p)) if p.ptype=="SH_FABR")
            || scalar(property, 0, 0)? != 4.
            || scalar(property, 0, 1)? != 4.
            || scalar(property, 2, 0)? != 1.
            || scalar(property, 2, 3)? != 0.
            || scalar(property, 2, 4)? != 0.
        {
            return Err("unsupported LAW58 shell property".into());
        }
        let thickness = scalar(property, 2, 2)?;
        let material_card = deck
            .cards
            .iter()
            .find(|m| m.id == Some(part.mat) && matches!(&m.typed, Some(TypedCard::Mat(_))))
            .ok_or("missing LAW58 material")?;
        let Some(TypedCard::Mat(material)) = &material_card.typed else {
            unreachable!()
        };
        if material.law != "FABR_A" {
            return Err("expected original FABR_A material".into());
        }
        let density = material.rho_init.ok_or("missing LAW58 density")?;
        if scalar(material_card, 3, 1)? != 0. {
            return Err("unsupported LAW58 shear friction".into());
        }
        let count = |column| -> Result<u32, String> {
            let v = scalar(material_card, 4, column)?;
            if v < 1. || v.fract() != 0. || v > u32::MAX as f64 {
                return Err("invalid yarn count".into());
            }
            Ok(v as u32)
        };
        let card = Fabric58Card {
            young: [scalar(material_card, 1, 0)?, scalar(material_card, 1, 2)?],
            softening: [scalar(material_card, 1, 1)?, scalar(material_card, 1, 3)?],
            flex: scalar(material_card, 1, 4)?,
            shear: [scalar(material_card, 2, 0)?, scalar(material_card, 2, 1)?],
            locking_angle: scalar(material_card, 2, 2)?,
            damping: scalar(material_card, 3, 0)?,
            yarn_count: [count(0)?, count(1)?],
            crimp: [scalar(material_card, 4, 2)?, scalar(material_card, 4, 3)?],
            minimum_area: scalar(material_card, 3, 2)?,
            zero_stress: scalar(material_card, 3, 3)?,
        };
        let law = ExplicitFabric58::new(card)?;
        if scalar(property, 1, 3)? != 0.
            || scalar(property, 4, 0)? != 0.
            || scalar(property, 4, 1)? != 0.
        {
            return Err("unsupported original LAW58 damping/angles".into());
        }
        let hg = |column| -> Result<f64, String> {
            let v = scalar(property, 1, column)?;
            if !v.is_finite() || v < 0. {
                return Err("invalid LAW58 hourglass input".into());
            }
            Ok(if v == 0. { 0.01 } else { v })
        };
        // HM_READ_MAT58 supplies maximum yarn modulus, zero Poisson ratio and
        // defaults the shell membrane damping to .075 (observed original controls).
        let numerical = NumericalParameters {
            density,
            young: card.young[0].max(card.young[1]),
            a11: card.young[0].max(card.young[1]),
            damping: 0.07500000000000001,
            membrane_hourglass: hg(0)?,
            flexural_hourglass: hg(1)?,
        };
        let vector = [
            scalar(property, 3, 0)?,
            scalar(property, 3, 1)?,
            scalar(property, 3, 2)?,
        ];
        for e in &block.elems {
            if e.angle.is_some_and(|v| v != 0.) || e.thick.is_some_and(|v| v != 0.) {
                return Err("unsupported LAW58 element override".into());
            }
            let mut folded = Vec::new();
            let mut reference = Vec::new();
            for id in &e.nodes {
                let n = nodes.get(id).ok_or("unknown LAW58 shell node")?;
                folded.push(n.folded);
                reference.push(n.reference);
            }
            let (geometry, mass, inertia, initial_energy) = match block.etype {
                ElemType::Shell => {
                    let folded = folded.try_into().map_err(|_| "LAW58 quad arity")?;
                    let reference = reference.try_into().map_err(|_| "LAW58 quad arity")?;
                    let state = Fabric58QuadReference::initialize(
                        law,
                        Fabric58QuadInput {
                            folded,
                            reference,
                            vector,
                            angles: [0., std::f64::consts::FRAC_PI_2],
                            thickness,
                            characteristic_length: 0.,
                            iterations: 0,
                        },
                    )?;
                    let area = super::quad::kernel::Geometry::starter_area(reference)?;
                    let m = FabricShellMass::quadrilateral(
                        area,
                        density,
                        thickness,
                        QuadInertia::Ordinary,
                    )?;
                    (
                        ReferenceGeometry::Quad(state),
                        m.mass.to_vec(),
                        m.inertia.to_vec(),
                        state.reported_work,
                    )
                }
                ElemType::Tri => {
                    let folded = folded.try_into().map_err(|_| "LAW58 triangle arity")?;
                    let reference = reference.try_into().map_err(|_| "LAW58 triangle arity")?;
                    let state = Fabric58TriReference::initialize(
                        law,
                        Fabric58TriInput {
                            folded,
                            reference,
                            vector,
                            angles: [0., std::f64::consts::FRAC_PI_2],
                            thickness,
                            characteristic_length: 0.,
                            iterations: 0,
                        },
                    )?;
                    let m = FabricShellMass::triangle(reference, density, thickness)?;
                    (
                        ReferenceGeometry::Tr3(state),
                        m.mass.to_vec(),
                        m.inertia.to_vec(),
                        state.reported_work,
                    )
                }
                _ => unreachable!(),
            };
            if elements
                .insert(
                    e.id,
                    Element {
                        geometry,
                        law,
                        thickness,
                        numerical,
                        nodes: e.nodes.clone(),
                        mass,
                        inertia,
                        initial_energy,
                    },
                )
                .is_some()
            {
                return Err("duplicate LAW58 shell id".into());
            }
        }
    }
    // SPMD_MSIN assembles quads, then triangles, each sorted by external ID.
    // This mass traversal is independent of runtime element/scatter ordering.
    for arity in [4, 3] {
        for element in elements.values().filter(|e| e.nodes.len() == arity) {
            for ((id, mass), inertia) in element
                .nodes
                .iter()
                .zip(&element.mass)
                .zip(&element.inertia)
            {
                let node = nodes.get_mut(id).ok_or("missing LAW58 assembly node")?;
                node.mass += mass;
                node.inertia += inertia;
            }
        }
    }
    if elements.len() != 612
        || nodes.values().any(|n| {
            !n.mass.is_finite() || n.mass <= 0. || !n.inertia.is_finite() || n.inertia <= 0.
        })
    {
        return Err("incomplete LAW58 mass assembly".into());
    }
    let order = ordering::from_deck(&deck)?;
    Ok(InitialState {
        nodes,
        elements,
        element_order: order.elements,
        scatter_order: order.scatter,
    })
}
