//! TYPE7 segment and secondary shooting on main-element failure (`Idel`).
//!
//! Source-faithful port of the vendor shooting-node state checks:
//! `TAGOFF3N` (`chkstfn3.F`) decides which elements still support their
//! nodes from the element `OFF` value, `CHECK_SURFACE_STATE`
//! (`check_surface_state.F`) zeroes a master segment stiffness `STFM`
//! when its connected main elements fail, and `CHECK_NODAL_STATE`
//! (`check_nodal_state.F`) negates the nodal stiffness `STFNS` of
//! secondaries whose support has vanished. Geometry, failure criteria
//! and contact forces belong to the caller.
//!
//! The `Idel` modes follow the starter print "DELETION FLAG ON FAILURE
//! OF MAIN ELEMENT (1:YES-ALL/2:YES-ANY)": mode 1 keeps a segment while
//! one active connected element still contains every segment node
//! (`CHECK_ACTIVE_ELEM_EDGE`), mode 2 deactivates a segment as soon as
//! any connected main element has failed, and mode 0 never shoots.

// Rust guideline compliant 2026-02-21

/// `Idel` deletion mode of a TYPE7 interface (`IPARI(17)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdelMode {
    /// `Idel=0`: segments are never shot on element failure.
    Off,
    /// `Idel=1` (YES-ALL): shoot only when no active connected element
    /// contains every segment node.
    All,
    /// `Idel=2` (YES-ANY): shoot when any connected element failed.
    Any,
}

impl IdelMode {
    /// Map a deck `Idel` value to its mode.
    ///
    /// Mirrors the starter clamp (`hm_read_inter_type07.F`): values
    /// above 2 (and every value on a 2D interface, handled by the
    /// caller) resolve to [`IdelMode::Off`]; negative values carry the
    /// separate `IDELKEEP` meaning and also resolve to `Off` here.
    #[must_use]
    pub fn from_deck(idel: i32) -> Self {
        match idel {
            1 => Self::All,
            2 => Self::Any,
            _ => Self::Off,
        }
    }
}

/// Whether a solid element still supports its nodes (`TAGOFF3N`, ITY=1).
///
/// The vendor test is `ABS(OFF)==1 .OR. ABS(OFF)==2`, so a rigid-body
/// deactivated brick (`OFF=-1`, set by `rbypid.F` on `/RBODY/ON`)
/// keeps supporting its faces and nodes, while a failed (`OFF=0`) or
/// mid-transition (fractional) element does not.
#[must_use]
pub fn solid_off_supports(off: f64) -> bool {
    off.abs() == 1.0 || off.abs() == 2.0
}

/// Whether a shell element still supports its nodes (`TAGOFF3N`, ITY=3).
///
/// The vendor test is `ABS(OFF)>=1` (plus a trimming tag outside this
/// port), so `OFF=-1` supports and fractional values below one do not.
#[must_use]
pub fn shell_off_supports(off: f64) -> bool {
    off.abs() >= 1.0
}

/// Number of distinct corner nodes of a master segment.
///
/// `CHECK_SURFACE_STATE` treats a segment with `N3==N4` as a triangle
/// (`NUMBER_NODE=3`); every other segment has four corners.
#[must_use]
pub fn segment_node_count(segment: [usize; 4]) -> usize {
    if segment[2] == segment[3] { 3 } else { 4 }
}

/// Decide whether one master segment is shot under an `Idel` mode.
///
/// `connected` lists `(element_nodes, element_active)` for the main
/// elements connected to the segment. Mode [`IdelMode::Any`] shoots
/// when at least one connected element exists and any of them is
/// inactive, matching the vendor branch `IDEL==2 => DEACTIVATION=.TRUE.`
/// for segments flagged by a failed connected element. Mode
/// [`IdelMode::All`] ports `CHECK_ACTIVE_ELEM_EDGE`: the segment
/// survives while some active connected element contains every
/// segment corner node. A segment with no connected element at all is
/// shot under `All` (the vendor no-element branch) and kept under
/// `Any`, because no failure event ever flags it.
#[must_use]
pub fn segment_shot(mode: IdelMode, segment: [usize; 4], connected: &[(&[usize], bool)]) -> bool {
    match mode {
        IdelMode::Off => false,
        IdelMode::Any => connected.iter().any(|(_, active)| !active),
        IdelMode::All => {
            let corners = &segment[..segment_node_count(segment)];
            !connected.iter().any(|(nodes, active)| {
                *active && corners.iter().all(|corner| nodes.contains(corner))
            })
        }
    }
}

/// Apply segment shooting to master stiffnesses (`STFM=0` on shot segments).
///
/// Returns the number of segments newly zeroed. Segments already at
/// zero stiffness are left untouched and not counted, so repeated
/// application is idempotent.
pub fn apply_segment_shooting(
    mode: IdelMode,
    segments: &[[usize; 4]],
    connected: &[Vec<(&[usize], bool)>],
    segment_stiffness: &mut [f64],
) -> usize {
    let mut shot = 0;
    for ((segment, owners), stiffness) in segments
        .iter()
        .zip(connected.iter())
        .zip(segment_stiffness.iter_mut())
    {
        if *stiffness != 0.0 && segment_shot(mode, *segment, owners) {
            *stiffness = 0.0;
            shot += 1;
        }
    }
    shot
}

/// Apply secondary shooting to nodal stiffnesses (`CHECK_NODAL_STATE`).
///
/// `supported` is the `TAGOFF3N` nodal tag: a secondary is supported
/// while any element containing it still supports its nodes. Every
/// unsupported secondary with positive stiffness is shot by negation
/// (`STFNS=-STFNS`), exactly as the vendor stores it; already-shot
/// (negative) entries are unchanged. Returns the number of
/// secondaries newly shot; a nonzero count is the vendor `NEWFRONT=-1`
/// condition forcing a contact re-search next cycle.
pub fn apply_secondary_shooting(supported: &[bool], nodal_stiffness: &mut [f64]) -> usize {
    let mut shot = 0;
    for (is_supported, stiffness) in supported.iter().zip(nodal_stiffness.iter_mut()) {
        if !is_supported && *stiffness > 0.0 {
            *stiffness = -*stiffness;
            shot += 1;
        }
    }
    shot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deck_idel_clamps_like_the_starter() {
        assert_eq!(IdelMode::from_deck(0), IdelMode::Off);
        assert_eq!(IdelMode::from_deck(1), IdelMode::All);
        assert_eq!(IdelMode::from_deck(2), IdelMode::Any);
        assert_eq!(IdelMode::from_deck(3), IdelMode::Off);
        assert_eq!(IdelMode::from_deck(-2), IdelMode::Off);
    }

    #[test]
    fn rbody_deactivated_brick_still_supports() {
        // /RBODY/ON stores OFF=-1 on its bricks (rbypid.F) and TAGOFF3N
        // counts ABS(OFF)==1 active: the IDEL8 deck therefore never
        // shoots a segment or a secondary through its rigid plate.
        assert!(solid_off_supports(-1.0));
        assert!(solid_off_supports(1.0));
        assert!(solid_off_supports(-2.0));
        assert!(!solid_off_supports(0.0));
        assert!(!solid_off_supports(-0.5));
        assert!(shell_off_supports(-1.0));
        assert!(!shell_off_supports(0.999));
    }

    #[test]
    fn any_shoots_on_first_failure_all_waits_for_last_support() {
        let segment = [10, 11, 12, 13];
        let owner_a = [10, 11, 12, 13, 20, 21, 22, 23];
        let owner_b = [10, 11, 12, 13, 30, 31, 32, 33];
        let one_failed = [(owner_a.as_slice(), true), (owner_b.as_slice(), false)];
        assert!(segment_shot(IdelMode::Any, segment, &one_failed));
        assert!(!segment_shot(IdelMode::All, segment, &one_failed));
        assert!(!segment_shot(IdelMode::Off, segment, &one_failed));
        let both_failed = [(owner_a.as_slice(), false), (owner_b.as_slice(), false)];
        assert!(segment_shot(IdelMode::All, segment, &both_failed));
        let both_active = [(owner_a.as_slice(), true), (owner_b.as_slice(), true)];
        assert!(!segment_shot(IdelMode::Any, segment, &both_active));
    }

    #[test]
    fn all_requires_the_active_owner_to_contain_every_corner() {
        // CHECK_ACTIVE_ELEM_EDGE keeps the segment only when an active
        // element owns N1..N4 (N1..N3 for a degenerate triangle).
        let segment = [10, 11, 12, 13];
        let partial = [10, 11, 12, 99];
        assert!(segment_shot(
            IdelMode::All,
            segment,
            &[(partial.as_slice(), true)]
        ));
        let triangle = [10, 11, 12, 12];
        assert_eq!(segment_node_count(triangle), 3);
        assert!(!segment_shot(
            IdelMode::All,
            triangle,
            &[(partial.as_slice(), true)]
        ));
        assert!(segment_shot(IdelMode::All, segment, &[]));
        assert!(!segment_shot(IdelMode::Any, segment, &[]));
    }

    #[test]
    fn idel8_rbody_plate_never_shoots_but_a_failed_brick_would() {
        // One IDEL8 backplate face: nodes 1,2,3,4 of brick 1, whose
        // eight nodes are 1..8 in deck order. Under /RBODY/ON the
        // brick carries OFF=-1, so even Idel=2 keeps the segment; a
        // hypothetical failure OFF=0 shoots it under Idel=2, and under
        // Idel=1 only once the second connected brick also fails.
        let face = [1, 2, 3, 4];
        let brick = [1, 2, 3, 4, 5, 6, 7, 8];
        let neighbour = [1, 2, 3, 4, 9, 10, 11, 12];
        let rbody = [(brick.as_slice(), solid_off_supports(-1.0))];
        assert!(!segment_shot(IdelMode::Any, face, &rbody));
        let failed = [(brick.as_slice(), solid_off_supports(0.0))];
        assert!(segment_shot(IdelMode::Any, face, &failed));
        let failed_with_live_neighbour = [(brick.as_slice(), false), (neighbour.as_slice(), true)];
        assert!(segment_shot(
            IdelMode::Any,
            face,
            &failed_with_live_neighbour
        ));
        assert!(!segment_shot(
            IdelMode::All,
            face,
            &failed_with_live_neighbour
        ));
    }

    #[test]
    fn segment_shooting_zeroes_stfm_once() {
        let segments = [[1, 2, 3, 4], [5, 6, 7, 8]];
        let owner = [1, 2, 3, 4];
        let connected = vec![
            vec![(owner.as_slice(), false)],
            vec![(owner.as_slice(), true)],
        ];
        let mut stiffness = [2.5, 1.0];
        assert_eq!(
            apply_segment_shooting(IdelMode::Any, &segments, &connected, &mut stiffness),
            1
        );
        assert_eq!(stiffness, [0.0, 1.0]);
        assert_eq!(
            apply_segment_shooting(IdelMode::Any, &segments, &connected, &mut stiffness),
            0
        );
    }

    #[test]
    fn secondary_shooting_negates_only_unsupported_positive_stfns() {
        let supported = [true, false, false, true];
        let mut stiffness = [1.0, 2.0, -3.0, 0.0];
        assert_eq!(apply_secondary_shooting(&supported, &mut stiffness), 1);
        assert_eq!(stiffness, [1.0, -2.0, -3.0, 0.0]);
        assert_eq!(apply_secondary_shooting(&supported, &mut stiffness), 0);
    }
}
