//! Input-only geometric candidates and numerical grids for the original DTMIN case.

// Rust guideline compliant 2026-10-09
use super::{Case, Model};
use sonium_fem::physics::solid::contact::{
    gap_penalty::GapContactDamping, quad_gap::quad_gap_response,
};

/// Geometric contact entry under the original initial ballistic velocities.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Event {
    /// One-based original interface.
    pub interface: usize,
    /// Original secondary node ID.
    pub node: usize,
    /// Original master shell ID.
    pub master_element: usize,
    /// First geometric entry time, without coupled response feedback.
    pub ballistic_entry_time: f64,
}

/// Locate initial-geometry contact entry candidates without evolving the model.
///
/// # Errors
/// Rejects other fixtures, invalid contact geometry, or initial active pairs.
pub fn ballistic(model: &Model) -> Result<Vec<Event>, String> {
    if model.case != Case::Dtmin {
        return Err("original DTMIN geometry required".into());
    }
    let end = Case::Dtmin.end();
    let mut moving = vec![false; model.node_ids.len()];
    for shell in model.shells.iter().filter(|s| s.part == 0) {
        for &node in &shell.nodes {
            moving[node] = true;
        }
    }
    let velocity = |node: usize| {
        if moving[node] {
            [1000., 0., 0.]
        } else {
            [0.; 3]
        }
    };
    let position = |node: usize, time: f64| {
        let v = velocity(node);
        std::array::from_fn(|d| model.reference[node][d] + time * v[d])
    };
    let mut candidates = Vec::new();
    for (family, interface) in model.interfaces.iter().enumerate() {
        let masters = interface.master_shells.clone().unwrap_or_else(|| {
            model
                .shells
                .iter()
                .enumerate()
                .filter_map(|(i, s)| (s.part == interface.master_part).then_some(i))
                .collect()
        });
        let mut edge = f64::INFINITY;
        for shell in model
            .shells
            .iter()
            .filter(|s| s.part == interface.master_part)
        {
            for k in 0..4 {
                let a = model.reference[shell.nodes[k]];
                let b = model.reference[shell.nodes[(k + 1) % 4]];
                let length = (0..3).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt();
                if length > 0. {
                    edge = edge.min(length);
                }
            }
        }
        let gap = interface.minimum_gap.unwrap_or(1_f64.min(0.5 * edge));
        for &node in &interface.secondary {
            let mut earliest: Option<(f64, usize)> = None;
            for &element in &masters {
                let shell = &model.shells[element];
                if shell.nodes.contains(&node)
                    || shell.nodes.iter().all(|&n| velocity(n) == velocity(node))
                {
                    continue;
                }
                let active = |time| -> Result<bool, String> {
                    Ok(quad_gap_response(
                        shell.nodes.map(|n| position(n, time)),
                        shell.nodes.map(velocity),
                        position(node, time),
                        velocity(node),
                        1.,
                        1.,
                        gap,
                        // Damping does not change geometric entry eligibility.
                        GapContactDamping {
                            normal_ratio: 0.,
                            quadratic_ratio: 0.,
                            tangential_ratio: 0.,
                            friction: 0.,
                        },
                    )?
                    .is_some())
                };
                if active(0.)? {
                    return Err("ballistic diagnostic encountered an initial active pair".into());
                }
                // Scan at most 0.001 distance per bracket, much smaller than
                // the original 0.1 gap. Bisection then resolves its entry time.
                let brackets = 2500;
                for index in 1..=brackets {
                    let mut right = end * index as f64 / brackets as f64;
                    if !active(right)? {
                        continue;
                    }
                    let mut left = end * (index - 1) as f64 / brackets as f64;
                    for _ in 0..48 {
                        let middle = 0.5 * (left + right);
                        if active(middle)? {
                            right = middle;
                        } else {
                            left = middle;
                        }
                    }
                    if earliest.is_none_or(|(time, _)| right < time) {
                        earliest = Some((right, shell.id));
                    }
                    break;
                }
            }
            if let Some((time, element)) = earliest {
                candidates.push(Event {
                    interface: family + 1,
                    node: model.node_ids[node],
                    master_element: element,
                    ballistic_entry_time: time,
                });
            }
        }
    }
    Ok(candidates)
}

/// Build numerical epochs from geometry-only contact windows.
///
/// Refinement zero uses the source experiment's three caps; refinement one
/// halves them. Every phase ends at its declared physical time, and no
/// integration knot is discarded from subsequent observations.
///
/// # Errors
/// Rejects invalid candidates, overlapping approach phases, unsupported
/// refinement levels, and excessive or indistinguishable integration steps.
pub fn graded_epochs(events: &[Event], refinement: u8) -> Result<Vec<f64>, String> {
    if refinement > 1
        || events.is_empty()
        || events.iter().any(|e| {
            !e.ballistic_entry_time.is_finite()
                || e.ballistic_entry_time <= 1e-6
                || e.ballistic_entry_time + 1e-9 >= Case::Dtmin.end()
        })
    {
        return Err("invalid original DTMIN event-grid controls".into());
    }
    let factor = if refinement == 0 { 1. } else { 0.5 };
    let mut roots: Vec<_> = events.iter().map(|e| e.ballistic_entry_time).collect();
    roots.sort_by(f64::total_cmp);
    roots.dedup();
    let mut phases = Vec::new();
    for time in roots {
        // The medium approach makes overshoot much smaller than the fine
        // window; only the final window needs the very small event cap.
        phases.extend([
            (time - 1e-6, 1.25e-7 * factor),
            (time - 1e-9, 5e-11 * factor),
            (time + 1e-9, 1e-13 * factor),
        ]);
    }
    phases.push((Case::Dtmin.end(), 1.25e-7 * factor));
    let mut epochs = vec![0.];
    for (end, cap) in phases {
        let start = *epochs.last().ok_or("empty integration grid")?;
        if end <= start {
            return Err("overlapping DTMIN event windows".into());
        }
        let count = ((end - start) / cap).ceil() as usize;
        if count == 0 || count > 10_000_000 || epochs.len() + count > 10_000_001 {
            return Err("excessive DTMIN integration grid".into());
        }
        // Integer phase endpoints avoid a tiny extra terminal step caused
        // by repeated floating-point time addition.
        for index in 1..=count {
            let time = if index == count {
                end
            } else {
                start + (end - start) * (index as f64 / count as f64)
            };
            if time <= *epochs.last().ok_or("empty integration grid")? {
                return Err("indistinguishable DTMIN epochs".into());
            }
            epochs.push(time);
        }
    }
    Ok(epochs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_windows_keep_all_distinct_epochs_and_exact_end() {
        let model = Model::for_case(Case::Dtmin).unwrap();
        let events = ballistic(&model).unwrap();
        assert_eq!(events.len(), 5);
        assert_eq!(
            events.iter().map(|e| e.node).collect::<Vec<_>>(),
            [1009, 1016, 1017, 1018, 1025]
        );
        for refinement in [0, 1] {
            let grid = graded_epochs(&events, refinement).unwrap();
            assert_eq!(grid[0], 0.);
            assert_eq!(grid.last().copied(), Some(Case::Dtmin.end()));
            assert!(grid.windows(2).all(|t| t[1] > t[0]));
            for event in &events {
                let index = grid.partition_point(|t| *t < event.ballistic_entry_time);
                let dt = grid[index] - grid[index - 1];
                let cap = if refinement == 0 { 1e-13 } else { 5e-14 };
                assert!(dt <= cap * (1. + 1e-5));
            }
        }
    }

    #[test]
    fn impossible_or_overlapping_windows_are_rejected() {
        assert!(graded_epochs(&[], 0).is_err());
        let event = |time| Event {
            interface: 1,
            node: 1,
            master_element: 1,
            ballistic_entry_time: time,
        };
        assert!(graded_epochs(&[event(0.002)], 2).is_err());
        assert!(graded_epochs(&[event(f64::NAN)], 0).is_err());
        assert!(graded_epochs(&[event(0.002), event(0.0020001)], 0).is_err());
    }
}
