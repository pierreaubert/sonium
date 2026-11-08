//! Physical-deck constant fabric permeability and current blocked flow area.

// Rust guideline compliant 2026-02-21
use super::surface::{Response, SixFloat, Surface};
use sonium_fem::physics::fluid::airbag::{FabricContact, FabricPorosity};
use sonium_qa::rad_parse::{CardKind, RadDeck, TypedCard};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(crate) struct Permeability {
    laws: BTreeMap<i64, FabricPorosity>,
    // Same ascending-ID sequence as `laws`, for map-free zipped iteration.
    ordered: Vec<(i64, FabricPorosity)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_contact_policy_rejects_unadmitted_interface_flags() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad");
        let mut deck = RadDeck::parse_file(&path).unwrap();
        let surface = Surface::from_part_surface(&deck, 4).unwrap();
        let index = deck
            .cards
            .iter()
            .position(|c| c.kind == CardKind::InterType7)
            .unwrap();
        for (flag, admitted) in [(0, true), (1000, true), (1, false), (5, false)] {
            let Some(TypedCard::Inter(interface)) = &mut deck.cards[index].typed else {
                panic!("missing typed TYPE7 interface");
            };
            interface.head[6] = flag;
            assert_eq!(Permeability::from_deck(&deck, &surface).is_ok(), admitted);
        }
        deck.cards.remove(index);
        assert!(Permeability::from_deck(&deck, &surface).is_err());
    }
}
impl Permeability {
    /// Resolves the selected isentropic porous surface and per-element LEAK/MAT laws.
    ///
    /// # Errors
    /// Rejects nonoriginal vent/gating controls, variable leakage laws, ambiguous
    /// material/part mappings or a porous surface different from the pressure surface.
    pub(crate) fn from_deck(deck: &RadDeck, surface: &Surface) -> Result<Self, String> {
        // DEFINTER maps explicit IBAG=0 and its 1000 default sentinel to zero.
        // LECTUR starts INTBAG at zero; TYPE11 does not change it. Other
        // interfaces/default overrides require their own processing evidence.
        let mut interface_types = Vec::new();
        for card in &deck.cards {
            if card.kind.as_str().starts_with("/DEFAULT/INTER") {
                return Err("unsupported interface default override for bag porosity".into());
            }
            if let Some(TypedCard::Inter(interface)) = &card.typed {
                match interface.itype {
                    7 if matches!(interface.head.get(6), Some(0 | 1000)) => {}
                    11 => {}
                    _ => return Err("unsupported interface bag-porosity control".into()),
                }
                interface_types.push(interface.itype);
            }
        }
        interface_types.sort_unstable();
        if interface_types != [7, 11] {
            return Err("expected original TYPE7 and TYPE11 bag interfaces".into());
        }
        let bags: Vec<_> = deck
            .cards
            .iter()
            .filter(|c| c.kind == CardKind::MonvolAirbag1 && c.id == Some(1))
            .collect();
        if bags.len() != 1 {
            return Err("missing or ambiguous AIRBAG1 porosity card".into());
        }
        let fields = &bags[0].fields;
        let number = |row: usize, col: usize| -> Result<i64, String> {
            fields
                .get(row)
                .and_then(|v| v.get(col))
                .ok_or("missing porosity field")?
                .parse()
                .map_err(|_| "invalid porosity identifier".into())
        };
        if number(5, 0)? != 0
            || number(5, 1)? != 1
            || number(6, 0)? != number(0, 0)?
            || number(6, 1)? != 1
            || fields
                .iter()
                .skip(7)
                .flatten()
                .any(|v| v.parse::<f64>() != Ok(0.))
        {
            return Err("unsupported original porous outlet controls".into());
        }
        let mut laws = BTreeMap::new();
        for c in &deck.cards {
            let Some(TypedCard::Elems(block)) = &c.typed else {
                continue;
            };
            let part = deck
                .cards
                .iter()
                .filter_map(|p| {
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
                .collect::<Vec<_>>();
            if part.len() != 1 {
                return Err("ambiguous porous shell part".into());
            }
            let material = part[0].mat;
            let cards: Vec<_> = deck
                .cards
                .iter()
                .filter(|p| p.kind == CardKind::LeakMat && p.id == Some(material))
                .collect();
            if cards.len() != 1 {
                return Err("missing or ambiguous fabric permeability".into());
            }
            let raw = &cards[0].fields;
            if raw.len() != 2 || raw[0].len() != 1 || raw[0][0] != "1" || raw[1].len() != 2 {
                return Err("unsupported original leakage law".into());
            }
            let leakage = raw[1][0].parse::<f64>().map_err(|_| "invalid LC")?;
            let area = raw[1][1].parse::<f64>().map_err(|_| "invalid AC")?;
            // Original AC' field is blank: HM_READ_LEAK processes its contact coefficient as zero.
            let law = FabricPorosity::new(leakage, area, 0.)?;
            for e in &block.elems {
                if surface.faces.contains_key(&e.id) && laws.insert(e.id, law).is_some() {
                    return Err("duplicate porous surface element".into());
                }
            }
        }
        if laws.keys().ne(surface.faces.keys()) {
            return Err("incomplete original porous surface".into());
        }
        let ordered = laws.iter().map(|(&id, &law)| (id, law)).collect();
        Ok(Self { laws, ordered })
    }
    /// Sums current open/covered flow areas with original six-bin accumulation.
    ///
    /// Contact-aware modes require coverage for every face. INTBAG=0 ignores
    /// nodal contact coverage, as in GET_VOLUME_AREA and AIRBAGB1.
    ///
    /// # Errors
    /// Rejects incomplete coverage/geometry, invalid fractions or overflowing areas.
    pub(crate) fn effective_areas(
        &self,
        geometry: &Response,
        coverage: &BTreeMap<i64, f64>,
        contact: FabricContact,
    ) -> Result<[f64; 2], String> {
        let ignores_contact = matches!(contact, FabricContact::None);
        if (!ignores_contact && coverage.keys().ne(self.laws.keys()))
            || geometry.faces.keys().ne(self.laws.keys())
        {
            return Err("incomplete porous contact coverage/geometry".into());
        }
        let mut open = SixFloat::default();
        let mut covered = SixFloat::default();
        // Both sequences ascend by element ID (key equality checked above),
        // so the six-bin accumulation order is unchanged.
        for (&(id, law), face) in self.ordered.iter().zip(geometry.faces.values()) {
            let fraction = if ignores_contact { 0. } else { coverage[&id] };
            let a = law.effective_areas(face.area, fraction, contact)?;
            open.push(a[0])?;
            covered.push(a[1])?;
        }
        Ok([open.total(), covered.total()])
    }
}
