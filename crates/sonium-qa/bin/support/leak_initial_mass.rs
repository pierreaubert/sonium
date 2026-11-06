//! Original LEAK LAW19 mesh geometry, reference preload, and lumped mass assembly.
//!
//! This state contains every original node and shell, with independently computed
//! reference preload energy. Triangles use selected TR3 (ISH3N=2), including
//! its legacy first-edge material frame and original initializer parameter mapping.
//! Gas, contact, and transient forces remain separate.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::plasticity::fabric19::ExplicitFabric19;
use sonium_fem::physics::solid::shell::{
    fabric_mass::{FabricShellMass, QuadInertia},
    fabric_reference::FabricQuadReference,
    fabric19_point::{Fabric19Frame, Fabric19Preload},
    tr3_reference::{Tr3Frame, Tr3Reference},
};
use sonium_qa::rad_parse::{CardKind, DeckCard, ElemType, RadDeck, TypedCard};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
#[path = "leak_element_order.rs"]
mod ordering;
#[path = "cforc_geometry.rs"]
mod ordinary;

type Vector = [f64; 3];

#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) folded: Vector,
    pub(crate) reference: Vector,
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
    pub(crate) translation_fixed: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ReferenceGeometry {
    Quad(FabricQuadReference),
    Tr3(Tr3Reference),
}

/// Processed runtime formulation, independently of the reference geometry helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShellFormulation {
    /// Original ISHELL=4 dispatches CFORC3 and MHVIS3, not QBAT.
    OrdinaryQuad4,
    Tr3,
}

#[derive(Debug)]
pub(crate) struct Element {
    pub(crate) formulation: ShellFormulation,
    pub(crate) geometry: ReferenceGeometry,
    pub(crate) law: ExplicitFabric19,
    pub(crate) thickness: f64,
    pub(crate) numerical: NumericalParameters,
    pub(crate) nodes: Vec<i64>,
    pub(crate) mass: Vec<f64>,
    pub(crate) inertia: Vec<f64>,
    pub(crate) direction: [f64; 2],
    pub(crate) preload: Fabric19Preload,
    pub(crate) initial_energy: f64,
}

/// Selected processed LAW19 coefficients needed by the ordinary shell callers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NumericalParameters {
    pub(crate) density: f64,
    pub(crate) young: f64,
    pub(crate) a11: f64,
    pub(crate) damping: f64,
    pub(crate) membrane_hourglass: f64,
    pub(crate) flexural_hourglass: f64,
}

#[derive(Debug)]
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
            return Err("unsupported original element".into());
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
            .ok_or("missing shell part")?;
        if part.thick.is_some_and(|v| v != 0.) {
            return Err("unsupported part thickness override".into());
        }
        let property = deck
            .cards
            .iter()
            .find(|p| p.id == Some(part.prop) && matches!(&p.typed, Some(TypedCard::Prop(_))))
            .ok_or("missing shell property")?;
        if !matches!(&property.typed,Some(TypedCard::Prop(p)) if p.ptype=="SH_ORTH")
            || scalar(property, 0, 0)? != 4.
            || scalar(property, 0, 1)? != 1.
        {
            return Err("unsupported original shell property".into());
        }
        let thickness = scalar(property, 2, 2)?;
        let material_card = deck
            .cards
            .iter()
            .find(|m| m.id == Some(part.mat) && matches!(&m.typed, Some(TypedCard::Mat(_))))
            .ok_or("missing shell material")?;
        let Some(TypedCard::Mat(material)) = &material_card.typed else {
            unreachable!()
        };
        if material.law != "FABRI" {
            return Err("only LAW19 admitted for original initialization".into());
        }
        let density = material.rho_init.ok_or("missing shell density")?;
        if scalar(material_card, 3, 1)? != 0. {
            return Err("unsupported LAW19 AREL".into());
        }
        let make_law = |zero_stress| {
            ExplicitFabric19::new(
                [scalar(material_card, 1, 0)?, scalar(material_card, 1, 1)?],
                scalar(material_card, 1, 2)?,
                [
                    scalar(material_card, 2, 0)?,
                    scalar(material_card, 2, 1)?,
                    scalar(material_card, 2, 2)?,
                ],
                density,
                scalar(material_card, 3, 0)?,
                zero_stress,
            )
        };
        let law = make_law(scalar(material_card, 3, 2)?)?;
        // HM_READ_PROP09 defaults the active IHBE4 HM/HF to EM02.
        // Only the observed original zero DM/DN input branch is admitted here;
        // HM_READ_MAT19 defaults PM17 to FOURTH, used by both material callers.
        if scalar(property, 1, 3)? != 0. || scalar(property, 1, 4)? != 0. {
            return Err("unsupported original shell damping override".into());
        }
        let hourglass = |column| -> Result<f64, String> {
            let value = scalar(property, 1, column)?;
            if !value.is_finite() || value < 0. {
                return Err("invalid original hourglass coefficient".into());
            }
            Ok(if value == 0. { 0.01 } else { value })
        };
        let e11 = scalar(material_card, 1, 0)?;
        let e22 = scalar(material_card, 1, 1)?;
        let nu12 = scalar(material_card, 1, 2)?;
        let nu21 = nu12 * e22 / e11;
        let determinant = 1. - nu12 * nu21;
        let numerical = NumericalParameters {
            density,
            young: e11.max(e22) / determinant,
            a11: e11 / determinant,
            damping: 0.25,
            membrane_hourglass: hourglass(0)?,
            flexural_hourglass: hourglass(1)?,
        };
        // HM_READ_MAT19 sets runtime UPARAM14 but does not assign legacy PM55.
        // CM19INI therefore initializes with zero saved offsets, as source startup confirms.
        let initializer_law = make_law(0.)?;
        let vector = [
            scalar(property, 3, 0)?,
            scalar(property, 3, 1)?,
            scalar(property, 3, 2)?,
        ];
        // Original properties all have zero Phi; other angle conventions are not admitted here.
        if scalar(property, 3, 3)? != 0. {
            return Err("unsupported original property Phi".into());
        }
        for e in &block.elems {
            if e.angle.is_some_and(|v| v != 0.) {
                return Err("unsupported original element angle".into());
            }
            if e.thick.is_some_and(|v| v != 0.) {
                return Err("unsupported element thickness override".into());
            }
            let points: Vec<_> = e
                .nodes
                .iter()
                .map(|id| nodes.get(id).ok_or_else(|| format!("unknown node {id}")))
                .collect::<Result<_, _>>()?;
            let folded: Vec<_> = points.iter().map(|n| n.folded).collect();
            let reference: Vec<_> = points.iter().map(|n| n.reference).collect();
            let (mass, inertia, frame, preload, area, geometry) = match block.etype {
                ElemType::Shell => {
                    let mut state = FabricQuadReference::from_corners(
                        folded.try_into().map_err(|_| "quad arity")?,
                        reference.try_into().map_err(|_| "quad arity")?,
                        0,
                    )?;
                    // CINIT3 stores the ordinary shell's reference coordinates.
                    // The QBAT preload frame is mathematically equivalent but
                    // rounds differently, seeding a spurious runtime SIGI offset.
                    let local = ordinary::Geometry::from_reference(std::array::from_fn(|i| {
                        points[i].reference
                    }))?
                    .local;
                    for corner in 1..4 {
                        state.local[corner].copy_from_slice(&local[2 * (corner - 1)..2 * corner]);
                    }
                    let mass_area = ordinary::Geometry::starter_area(std::array::from_fn(|i| {
                        points[i].reference
                    }))?;
                    let m = FabricShellMass::quadrilateral(
                        mass_area,
                        density,
                        thickness,
                        QuadInertia::Ordinary,
                    )?;
                    let axes = ordinary::Geometry::starter_frame(std::array::from_fn(|i| {
                        points[i].reference
                    }))?;
                    let frame = Fabric19Frame::from_global_vector(axes, vector, 0.)?;
                    let preload = Fabric19Preload::from_increment(
                        initializer_law,
                        frame,
                        state.increment,
                        0,
                    )?;
                    (
                        m.mass.to_vec(),
                        m.inertia.to_vec(),
                        frame,
                        preload,
                        state.area,
                        ReferenceGeometry::Quad(state),
                    )
                }
                ElemType::Tri => {
                    let reference = reference.try_into().map_err(|_| "triangle arity")?;
                    let state = Tr3Reference::from_corners(
                        folded.try_into().map_err(|_| "triangle arity")?,
                        reference,
                        0,
                        Tr3Frame::LegacyFirstEdge,
                    )?;
                    let m = FabricShellMass::triangle(reference, density, thickness)?;
                    let frame =
                        Fabric19Frame::from_global_vector(state.material_frame, vector, 0.)?;
                    let preload = state.preload(initializer_law, frame)?;
                    (
                        m.mass.to_vec(),
                        m.inertia.to_vec(),
                        frame,
                        preload,
                        state.area,
                        ReferenceGeometry::Tr3(state),
                    )
                }
                _ => unreachable!(),
            };
            let initial_energy = preload.work_density * thickness * area;
            if !initial_energy.is_finite() {
                return Err("nonfinite original initial energy".into());
            }
            if elements
                .insert(
                    e.id,
                    Element {
                        formulation: if e.nodes.len() == 4 {
                            ShellFormulation::OrdinaryQuad4
                        } else {
                            ShellFormulation::Tr3
                        },
                        geometry,
                        law,
                        thickness,
                        numerical,
                        nodes: e.nodes.clone(),
                        mass,
                        inertia,
                        direction: frame.direction(),
                        preload,
                        initial_energy,
                    },
                )
                .is_some()
            {
                return Err(format!("duplicate shell {}", e.id));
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
                let node = nodes.get_mut(id).ok_or("missing assembly node")?;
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
        return Err("incomplete original shell mass assembly".into());
    }
    let order = ordering::from_deck(&deck)?;
    Ok(InitialState {
        nodes,
        elements,
        element_order: order.elements,
        scatter_order: order.scatter,
    })
}
