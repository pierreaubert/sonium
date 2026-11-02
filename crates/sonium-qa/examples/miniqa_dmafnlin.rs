//! Full-spatial DMAFNLIN diagnostic; no parity claim is made by this example.
// Rust guideline compliant 2026-02-21
#[path = "../bin/support/dmafnlin.rs"]
mod native;
use sonium_qa::rad::oc_golden::Golden;
use std::io::Read;
fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dt = args
        .next()
        .unwrap_or_else(|| "0.0000001".into())
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let output = args.next();
    let reference = args.next();
    let period = args
        .next()
        .unwrap_or_else(|| "0.000001".into())
        .parse::<f64>()
        .map_err(|e| e.to_string())?;
    let refine = match args.next().as_deref() {
        None => false,
        Some("--refine") => true,
        Some(_) => return Err("expected optional --refine".into()),
    };
    let run = if period == 0.0001 {
        native::solve(dt)?
    } else {
        native::solve_observed(dt, period)?
    };
    let refined = if refine {
        Some(native::solve_observed(dt / 2., period)?)
    } else {
        None
    };
    let reference_text = if let Some(path) = reference {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        if bytes.starts_with(&[0x1f, 0x8b]) {
            let mut text = String::new();
            flate2::read::GzDecoder::new(bytes.as_slice())
                .read_to_string(&mut text)
                .map_err(|e| e.to_string())?;
            text
        } else {
            String::from_utf8(bytes).map_err(|e| e.to_string())?
        }
    } else {
        include_str!("../goldens/miniqa/LOIS/LOI38/DMAFNLIN/input_44/isolid_1.json").to_string()
    };
    let g: Golden = serde_json::from_str(&reference_text).map_err(|e| e.to_string())?;
    validate_reference(&g)?;
    let grid = comparison_grid(&run, &g.time);
    let reference_plan = interpolation_plan(&g.time, &grid);
    let native_time: Vec<_> = run.iter().map(|s| s.time).collect();
    let native_plan = interpolation_plan(&native_time, &grid);
    if let Some(fine) = &refined
        && (fine.len() != run.len() || fine.iter().zip(&run).any(|(a, b)| a.time != b.time))
    {
        return Err("native refinement must use the same observation times".into());
    }
    let mut budgets = std::collections::BTreeMap::new();
    let mut unmapped = Vec::new();
    let mut temporal_budgets = std::collections::BTreeMap::new();
    for (name, c) in &g.channels {
        if name == "TIME STEP" {
            continue;
        }
        if run[0].channel(name).is_none() {
            unmapped.push(name);
            continue;
        }
        let (err, norm, temporal_error) = history_parts(
            &grid,
            &native_plan,
            &reference_plan,
            &run,
            refined.as_deref(),
            name,
            &c.values,
        )?;
        let floor = 1e-8 * (grid[grid.len() - 1] - grid[0]).sqrt();
        if refined.is_some() {
            temporal_budgets.insert(name, temporal_error.sqrt() / (0.001 * norm.sqrt() + floor));
        }
        budgets.insert(name, err.sqrt() / (0.01 * norm.sqrt() + floor));
    }
    let peak = run.iter().map(|s| s.external.abs()).fold(0., f64::max);
    let balance = run
        .iter()
        .map(|s| s.balance().abs() / peak)
        .fold(0., f64::max);
    if let Some(path) = output.filter(|p| p != "-") {
        std::fs::write(path, serde_json::to_vec(&run).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }
    println!(
        "{}",
        serde_json::json!({"verified":false,"comparison":"exact piecewise-linear L2 on union knots","comparison_end":grid.last(),"native_step":dt,"observation_period":period,"end_time":native::END,
        "compared_histories":budgets.len(),"unmapped":unmapped,"history_budgets":budgets,"temporal_budgets":temporal_budgets,"relative_work_balance":balance})
    );
    Ok(())
}

fn validate_reference(g: &Golden) -> Result<(), String> {
    if g.case != "LOIS/LOI38/DMAFNLIN/input_44/isolid_1"
        || g.time.len() < 2
        || g.time[0] != 0.
        || g.time.iter().any(|t| !t.is_finite())
        || g.time.windows(2).any(|t| t[0] >= t[1])
        || g.time[g.time.len() - 1] > native::END
        || g.channels
            .values()
            .any(|c| c.values.len() != g.time.len() || c.values.iter().any(|v| !v.is_finite()))
    {
        return Err("invalid DMAFNLIN reference trajectory".into());
    }
    Ok(())
}

fn comparison_grid(run: &[native::Sample], reference_time: &[f64]) -> Vec<f64> {
    let end = reference_time[reference_time.len() - 1].min(run[run.len() - 1].time);
    let mut grid: Vec<_> = reference_time
        .iter()
        .copied()
        .chain(run.iter().map(|s| s.time))
        .filter(|t| *t <= end)
        .collect();
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    grid
}

#[derive(Clone, Copy)]
struct Interpolation {
    left: usize,
    right: usize,
    weight: f64,
}

impl Interpolation {
    fn value(self, a: f64, b: f64) -> f64 {
        a + self.weight * (b - a)
    }
}

fn interpolation_plan(time: &[f64], grid: &[f64]) -> Vec<Interpolation> {
    let mut right = 0;
    grid.iter()
        .map(|&t| {
            while right + 1 < time.len() && time[right] < t {
                right += 1;
            }
            let left = right.saturating_sub(1);
            Interpolation {
                left,
                right,
                weight: if left == right {
                    0.
                } else {
                    (t - time[left]) / (time[right] - time[left])
                },
            }
        })
        .collect()
}

fn observe(run: &[native::Sample], name: &str, p: Interpolation) -> Result<f64, String> {
    let a = run[p.left]
        .channel(name)
        .ok_or_else(|| format!("unmapped history {name}"))?;
    let b = run[p.right]
        .channel(name)
        .ok_or_else(|| format!("unmapped history {name}"))?;
    let value = p.value(a, b);
    if !value.is_finite() {
        return Err(format!("nonfinite DMAFNLIN observation: {name}"));
    }
    Ok(value)
}

fn history_parts(
    grid: &[f64],
    native_plan: &[Interpolation],
    reference_plan: &[Interpolation],
    run: &[native::Sample],
    fine: Option<&[native::Sample]>,
    name: &str,
    reference: &[f64],
) -> Result<(f64, f64, f64), String> {
    let mut parts = [0.; 3];
    let mut previous = [0.; 3];
    for i in 0..grid.len() {
        let p = reference_plan[i];
        let expected = p.value(reference[p.left], reference[p.right]);
        let value = observe(run, name, native_plan[i])?;
        let temporal = if let Some(fine) = fine {
            value - observe(fine, name, native_plan[i])?
        } else {
            0.
        };
        let current = [value - expected, expected, temporal];
        if i > 0 {
            // The histories are linear between union knots. Integrate the square
            // exactly; a trapezoid of squared values depends on redundant knots.
            let weight = (grid[i] - grid[i - 1]) / 6.;
            for j in 0..3 {
                let (a, b) = (previous[j], current[j]);
                parts[j] += weight * ((a + b).powi(2) + a * a + b * b);
            }
        }
        previous = current;
    }
    Ok((parts[0], parts[1], parts[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(time: f64, value: f64) -> native::Sample {
        let mut s = native::Sample {
            time,
            displacement: [[0.; 24]; 15],
            velocity: [[0.; 24]; 15],
            stress: [[0.; 6]; 15],
            density: [0.; 15],
            internal: [0.; 15],
            external: 0.,
        };
        s.displacement[0][0] = value;
        s
    }

    fn compare(run: &[native::Sample], times: &[f64], values: &[f64]) -> (f64, f64, f64) {
        let grid = comparison_grid(run, times);
        let native_times: Vec<_> = run.iter().map(|s| s.time).collect();
        history_parts(
            &grid,
            &interpolation_plan(&native_times, &grid),
            &interpolation_plan(times, &grid),
            run,
            None,
            "th_nodes 1001 ~1",
            values,
        )
        .unwrap()
    }

    #[test]
    fn oscillation_between_reference_outputs_is_compared() {
        let run = [sample(0., 0.), sample(0.5, 2.), sample(1., 0.)];
        let (error, norm, _) = compare(&run, &[0., 1.], &[0., 0.]);
        assert!((error - 4. / 3.).abs() < 1e-14);
        assert_eq!(norm, 0.);
    }

    #[test]
    fn exact_l2_is_invariant_to_redundant_observations() {
        let run = [sample(0., 0.), sample(1., 2.)];
        let with_midpoint = [sample(0., 0.), sample(0.5, 1.), sample(1., 2.)];
        for history in [&run[..], &with_midpoint[..]] {
            for (time, values) in [
                (&[0., 1.][..], &[1., 1.][..]),
                (&[0., 0.25, 1.][..], &[1., 1., 1.][..]),
            ] {
                let (error, norm, _) = compare(history, time, values);
                assert!((error - 1. / 3.).abs() < 1e-14);
                assert!((norm - 1.).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn full_geometry_all_histories_and_work_balance() {
        let run = native::solve(1e-6).unwrap();
        assert_eq!(run.last().unwrap().time, native::END);
        let g: Golden = serde_json::from_str(include_str!(
            "../goldens/miniqa/LOIS/LOI38/DMAFNLIN/input_44/isolid_1.json"
        ))
        .unwrap();
        let peak = run.iter().map(|s| s.external.abs()).fold(0., f64::max);
        assert_eq!(g.channels.len() - 1, 1042);
        for s in &run {
            for name in g.channels.keys().filter(|s| s.as_str() != "TIME STEP") {
                assert!(
                    s.channel(name)
                        .unwrap_or_else(|| panic!("unmapped {name}"))
                        .is_finite()
                );
            }
            assert!(
                s.balance().abs() / peak < 1e-4,
                "work residual {}",
                s.balance() / peak
            );
        }
        assert!(run[0].channel("unknown").is_none());
        assert!(native::solve(f64::NAN).is_err());
    }
}
