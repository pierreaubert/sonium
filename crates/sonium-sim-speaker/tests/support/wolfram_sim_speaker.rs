use serde_json::{Value, json};
use sonium_sim_speaker::spline::CubicSpline;
pub fn speaker_case() -> Value {
    let points = [[0.0, 0.05], [0.2, 0.04], [0.6, 0.015], [1.0, 0.0]];
    let queries = [-0.1, 0.0, 0.15, 0.2, 0.55, 0.6, 1.0, 1.2];
    let spline = CubicSpline::from_control_points(&points);
    let affine_points = [[-0.5, -1.25], [0.1, 0.55], [0.8, 2.65], [1.4, 4.45]];
    let affine_queries = [-0.8, -0.5, -0.13, 0.4, 1.4, 1.8];
    let affine_spline = CubicSpline::from_control_points(&affine_points);

    json!({
        "control_points": points,
        "queries": queries,
        "actual_values": queries.map(|x| spline.evaluate(x)),
        "actual_derivatives": queries.map(|x| spline.derivative(x)),
        "affine_control_points": affine_points,
        "affine_queries": affine_queries,
        "actual_affine_values": affine_queries.map(|x| affine_spline.evaluate(x)),
        "actual_affine_derivatives": affine_queries.map(|x| affine_spline.derivative(x))
    })
}
