//! Conservative continuous axial excursion bounds for original P1/P2 triangle fields.
//!
//! RMS complex displacement is bounded over every affine triangular cell using
//! the convex hull of quadratic Bernstein coefficients. Adaptive subdivision
//! tightens that bound without substituting nodal maxima or a display mesh.
//! Primitive arithmetic is enclosed with outward f64 rounding; square-root
//! brackets are verified by outward-rounded squared products. These bounds
//! concern the supplied finite-element field, not discretization/solver error.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};
use std::{cmp::Ordering, collections::BinaryHeap};

/// Accuracy target and finite subdivision work budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Absolute target for the peak-bound interval width, in meters.
    pub absolute_tolerance_m: f64,
    /// Relative target multiplied by the conservative upper peak.
    pub relative_tolerance: f64,
    /// Maximum four-way subdivisions over the complete field.
    pub max_subdivisions: usize,
    /// Maximum subdivision depth within any original triangle.
    pub max_depth: usize,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            absolute_tolerance_m: 1e-12,
            relative_tolerance: 1e-6,
            // Bounded postprocessing, independent of the coupled solve budget.
            max_subdivisions: 16_384,
            max_depth: 24,
        }
    }
}
impl Policy {
    /// Validate accuracy and resource bounds before examining field arrays.
    ///
    /// # Errors
    /// Rejects non-finite or invalid tolerances and excessive depth/work limits.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.absolute_tolerance_m.is_finite()
            || self.absolute_tolerance_m <= 0.
            || !self.relative_tolerance.is_finite()
            || !(0. ..=0.1).contains(&self.relative_tolerance)
            || self.max_subdivisions > 100_000
            || !(1..=32).contains(&self.max_depth)
        {
            return Err(Error::Policy);
        }
        Ok(())
    }
}

/// Reason the continuous-field refinement stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stop {
    /// Requested bound width was reached.
    Tolerance,
    /// The finite subdivision budget was exhausted.
    Budget,
    /// The highest remaining upper bound reached the depth limit.
    Depth,
    /// An affine field needs no spatial refinement; numerical brackets remain.
    Roundoff,
}

/// A point in an original cell supporting the attained lower bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Witness {
    /// Original triangle index, never a display/subdivision cell index.
    pub cell: usize,
    /// Barycentric coordinates in that original triangle.
    pub barycentric: [f64; 3],
    /// Radius, axial position and zero, rounded for reporting only.
    pub coordinates_m: [f64; 3],
    /// Enclosing real and imaginary RMS phasor intervals, in meters.
    pub phasor_rms_m: [[f64; 2]; 2],
}

/// One leaf of the complete original-cell subdivision coverage certificate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leaf {
    /// Original triangle index.
    pub cell: usize,
    /// Child indices 0..3 through the documented four-way midpoint subdivision.
    /// Children are [v0,m01,m20], [m01,v1,m12], [m20,m12,v2], [m01,m12,m20].
    pub path: Vec<u8>,
}

/// Continuous maximum one-way peak excursion interval and its provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    /// Displacement degree in the original interpolation.
    pub degree: usize,
    /// Number of original moving cells included.
    pub original_cells: usize,
    /// Requested accuracy and work policy.
    pub policy: Policy,
    /// Lower bound attained by a witnessed original-field sample, in meters.
    pub lower_peak_m: f64,
    /// Conservative upper bound over all original cells, in meters.
    pub upper_peak_m: f64,
    /// Original-field point supporting the lower bound.
    pub witness: Witness,
    /// Number of actual four-way subdivisions performed.
    pub subdivisions: usize,
    /// Complete leaf partition, enabling independent exact-arithmetic bound checks.
    pub certificate: Vec<Leaf>,
    /// Recorded stopping condition, separate from operating-limit assessment.
    pub stop: Stop,
}

/// Three-way operating-limit result; uncertainty never becomes a pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// The complete upper bound meets the limit.
    Within,
    /// A witnessed lower bound exceeds the limit.
    Exceeded,
    /// The limit lies inside the remaining peak interval.
    Unresolved,
}
impl Bounds {
    /// Compare the continuous interval with a peak-excursion limit in meters.
    ///
    /// # Errors
    /// Rejects invalid limits or malformed serialized bound intervals. Full
    /// scientific binding still requires recomputation from the original field.
    pub fn assess_limit(&self, limit_m: f64) -> Result<Verdict, Error> {
        if !limit_m.is_finite()
            || limit_m < 0.
            || !self.lower_peak_m.is_finite()
            || !self.upper_peak_m.is_finite()
            || self.lower_peak_m < 0.
            || self.lower_peak_m > self.upper_peak_m
        {
            return Err(Error::Field);
        }
        Ok(if self.upper_peak_m <= limit_m {
            Verdict::Within
        } else if self.lower_peak_m > limit_m {
            Verdict::Exceeded
        } else {
            Verdict::Unresolved
        })
    }
}

/// Invalid policy, inconsistent field topology or unrepresentable arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Policy exceeds its supported accuracy/resource domain.
    Policy,
    /// Unsupported degree, dimensions, nonfinite data or invalid original cells.
    Field,
    /// An enclosing finite numerical interval could not be formed.
    Arithmetic,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Policy => "invalid continuous-excursion accuracy/work policy",
            Self::Field => "invalid original continuous-excursion field or topology",
            Self::Arithmetic => "continuous-excursion interval arithmetic is not representable",
        })
    }
}
impl std::error::Error for Error {}

#[derive(Debug, Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}
impl Interval {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn new(lo: f64, hi: f64) -> Result<Self, Error> {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Ok(Self { lo, hi })
        } else {
            Err(Error::Arithmetic)
        }
    }
    fn add(self, b: Self) -> Result<Self, Error> {
        Self::new((self.lo + b.lo).next_down(), (self.hi + b.hi).next_up())
    }
    fn sub(self, b: Self) -> Result<Self, Error> {
        self.add(Self {
            lo: -b.hi,
            hi: -b.lo,
        })
    }
    fn scale(self, w: f64) -> Result<Self, Error> {
        if w == 0. {
            return Ok(Self::point(0.));
        }
        if w == 1. {
            return Ok(self);
        }
        Self::new((self.lo * w).next_down(), (self.hi * w).next_up())
    }
    fn min_abs(self) -> f64 {
        if self.lo > 0. {
            self.lo
        } else if self.hi < 0. {
            -self.hi
        } else {
            0.
        }
    }
    fn max_abs(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}
#[derive(Debug, Clone, Copy)]
struct Complex {
    re: Interval,
    im: Interval,
}
impl Complex {
    fn point(x: [f64; 2]) -> Self {
        Self {
            re: Interval::point(x[0]),
            im: Interval::point(x[1]),
        }
    }
    fn add(self, b: Self) -> Result<Self, Error> {
        Ok(Self {
            re: self.re.add(b.re)?,
            im: self.im.add(b.im)?,
        })
    }
    fn sub(self, b: Self) -> Result<Self, Error> {
        Ok(Self {
            re: self.re.sub(b.re)?,
            im: self.im.sub(b.im)?,
        })
    }
    fn scale(self, w: f64) -> Result<Self, Error> {
        Ok(Self {
            re: self.re.scale(w)?,
            im: self.im.scale(w)?,
        })
    }
    fn norm(self, upper: bool) -> Result<f64, Error> {
        let (a, b) = if upper {
            (self.re.max_abs(), self.im.max_abs())
        } else {
            (self.re.min_abs(), self.im.min_abs())
        };
        let scale = a.max(b);
        if scale == 0. {
            return Ok(0.);
        }
        let round = |v: f64| {
            if upper {
                v.next_up()
            } else {
                v.next_down().max(0.)
            }
        };
        let a = round(a / scale);
        let b = round(b / scale);
        let squared = round(round(a * a) + round(b * b));
        let root = sqrt_bound(squared, upper)?;
        let result = round(root * scale);
        if result.is_finite() {
            Ok(result)
        } else {
            Err(Error::Arithmetic)
        }
    }
    fn ranges(self) -> [[f64; 2]; 2] {
        [[self.re.lo, self.re.hi], [self.im.lo, self.im.hi]]
    }
}
fn sqrt_bound(value: f64, upper: bool) -> Result<f64, Error> {
    if value == 0. {
        return Ok(0.);
    }
    let mut root = value.sqrt();
    // Verify the square bracket rather than assuming libm's last-bit rounding.
    for _ in 0..8 {
        let squared = root * root;
        let valid = if upper {
            squared.next_down() >= value
        } else {
            squared.next_up() <= value
        };
        if valid && root.is_finite() && root >= 0. {
            return Ok(root);
        }
        root = if upper {
            root.next_up()
        } else {
            root.next_down()
        };
    }
    Err(Error::Arithmetic)
}
fn peak(value: f64, upper: bool) -> Result<f64, Error> {
    if value == 0. {
        return Ok(0.);
    }
    let v = value * sqrt_bound(2., upper)?;
    let v = if upper {
        v.next_up()
    } else {
        v.next_down().max(0.)
    };
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::Arithmetic)
    }
}
const VERTICES: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
fn midpoint(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (a[i] + b[i]) * 0.5)
}
fn blossom(net: &[Complex; 6], a: [f64; 3], b: [f64; 3]) -> Result<Complex, Error> {
    let mut value = Complex::point([0., 0.]);
    for i in 0..3 {
        let w = a[i] * b[i];
        if w != 0. {
            value = value.add(net[i].scale(w)?)?;
        }
    }
    for (k, (i, j)) in EDGES.iter().copied().enumerate() {
        let w = a[i] * b[j] + a[j] * b[i];
        if w != 0. {
            value = value.add(net[3 + k].scale(w)?)?;
        }
    }
    Ok(value)
}
#[derive(Debug)]
struct Node {
    net: [Complex; 6],
    vertices: [[f64; 3]; 3],
    cell: usize,
    depth: usize,
    upper: f64,
    serial: usize,
    path: Vec<u8>,
}
impl PartialEq for Node {
    fn eq(&self, b: &Self) -> bool {
        self.cmp(b) == Ordering::Equal
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}
impl Ord for Node {
    fn cmp(&self, b: &Self) -> Ordering {
        self.upper
            .total_cmp(&b.upper)
            .then(self.serial.cmp(&b.serial))
    }
}
impl Node {
    fn upper(net: &[Complex; 6]) -> Result<f64, Error> {
        let mut upper = 0_f64;
        for c in net {
            upper = upper.max(c.norm(true)?);
        }
        Ok(upper)
    }
    fn refine(&self, serial: &mut usize) -> Result<[Node; 4], Error> {
        let m01 = midpoint(VERTICES[0], VERTICES[1]);
        let m12 = midpoint(VERTICES[1], VERTICES[2]);
        let m20 = midpoint(VERTICES[2], VERTICES[0]);
        let children = [
            [VERTICES[0], m01, m20],
            [m01, VERTICES[1], m12],
            [m20, m12, VERTICES[2]],
            [m01, m12, m20],
        ];
        let mut result = Vec::with_capacity(4);
        for (child_index, v) in children.into_iter().enumerate() {
            let mut net = [Complex::point([0., 0.]); 6];
            for i in 0..3 {
                net[i] = blossom(&self.net, v[i], v[i])?;
            }
            for (k, (i, j)) in EDGES.iter().copied().enumerate() {
                net[3 + k] = blossom(&self.net, v[i], v[j])?;
            }
            let vertices = std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| v[i][k] * self.vertices[k][j]).sum())
            });
            let upper = Self::upper(&net)?.min(self.upper);
            *serial += 1;
            let mut path = self.path.clone();
            path.push(child_index as u8);
            result.push(Node {
                path,
                net,
                vertices,
                upper,
                cell: self.cell,
                depth: self.depth + 1,
                serial: *serial,
            });
        }
        result.try_into().map_err(|_| Error::Arithmetic)
    }
}
#[derive(Debug)]
struct Best {
    lower: f64,
    witness: Witness,
}
fn candidate(
    value: Complex,
    barycentric: [f64; 3],
    cell: usize,
    cells: &[Vec<usize>],
    coordinates: &[[f64; 3]],
    best: &mut Best,
) -> Result<(), Error> {
    let lower = value.norm(false)?;
    if lower > best.lower {
        best.lower = lower;
        best.witness = Witness {
            cell,
            barycentric,
            coordinates_m: std::array::from_fn(|j| {
                (0..3)
                    .map(|i| barycentric[i] * coordinates[cells[cell][i]][j])
                    .sum()
            }),
            phasor_rms_m: value.ranges(),
        };
    }
    Ok(())
}
fn samples(
    node: &Node,
    cells: &[Vec<usize>],
    coordinates: &[[f64; 3]],
    best: &mut Best,
) -> Result<(), Error> {
    for i in 0..3 {
        candidate(
            node.net[i],
            node.vertices[i],
            node.cell,
            cells,
            coordinates,
            best,
        )?;
    }
    for (i, j) in EDGES {
        let p = midpoint(VERTICES[i], VERTICES[j]);
        candidate(
            blossom(&node.net, p, p)?,
            midpoint(node.vertices[i], node.vertices[j]),
            node.cell,
            cells,
            coordinates,
            best,
        )?;
    }
    Ok(())
}
fn validate(
    degree: usize,
    cells: &[Vec<usize>],
    coordinates: &[[f64; 3]],
    values: &[[f64; 2]],
) -> Result<(), Error> {
    // Bound imported-field validation and active heap memory independently of FEM budgets.
    const MAX_CELLS: usize = 100_000;
    const MAX_DOFS: usize = 250_000;
    if cells.len() > MAX_CELLS || coordinates.len() > MAX_DOFS {
        return Err(Error::Policy);
    }
    if ![1, 2].contains(&degree)
        || cells.is_empty()
        || coordinates.is_empty()
        || coordinates.len() != values.len()
        || coordinates
            .iter()
            .flatten()
            .chain(values.iter().flatten())
            .any(|v| !v.is_finite())
        || coordinates.iter().any(|p| p[0] < 0. || p[2] != 0.)
    {
        return Err(Error::Field);
    }
    let mut used = vec![false; coordinates.len()];
    for cell in cells {
        if cell.len() != (if degree == 1 { 3 } else { 6 })
            || cell.iter().any(|&i| i >= coordinates.len())
        {
            return Err(Error::Field);
        }
        for (k, &i) in cell.iter().enumerate() {
            if cell[..k].contains(&i) {
                return Err(Error::Field);
            }
            used[i] = true;
        }
        let [a, b, c] = [
            coordinates[cell[0]],
            coordinates[cell[1]],
            coordinates[cell[2]],
        ];
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if !area.is_finite() || area == 0. {
            return Err(Error::Field);
        }
        if degree == 2 {
            let scale = a
                .iter()
                .chain(&b)
                .chain(&c)
                .map(|x| x.abs())
                .fold(1e-6_f64, f64::max);
            for (k, (i, j)) in EDGES.iter().copied().enumerate() {
                for (&value, (&a, &b)) in coordinates[cell[k + 3]]
                    .iter()
                    .zip(coordinates[cell[i]].iter().zip(&coordinates[cell[j]]))
                {
                    if (value - (0.5 * a + 0.5 * b)).abs() > 128. * f64::EPSILON * scale {
                        return Err(Error::Field);
                    }
                }
            }
        }
    }
    if used.iter().any(|v| !*v) {
        return Err(Error::Field);
    }
    Ok(())
}

/// Bound global one-way axial excursion over the original continuous triangle field.
///
/// Cells reference original scalar interpolation IDs. P2 order is vertices
/// followed by edges (0,1), (1,2), (2,0); geometry is straight and meridional.
/// Phasors are RMS, so excursion is sqrt(2) times their continuous magnitude.
/// Every cell and interpolation DOF must be included. The returned interval
/// remains conservative on budget/depth exhaustion; a sampled maximum is never
/// substituted for an upper bound. This does not bound discretization error.
///
/// # Errors
/// Rejects invalid policies, missing/nonfinite/orphan field values, malformed
/// topology, curved/degenerate/non-meridional geometry or arithmetic overflow.
pub fn bound(
    degree: usize,
    cells: &[Vec<usize>],
    coordinates: &[[f64; 3]],
    axial_rms_m: &[[f64; 2]],
    policy: Policy,
) -> Result<Bounds, Error> {
    policy.validate()?;
    validate(degree, cells, coordinates, axial_rms_m)?;
    let mut best = Best {
        lower: 0.,
        witness: Witness {
            cell: 0,
            barycentric: VERTICES[0],
            coordinates_m: coordinates[cells[0][0]],
            phasor_rms_m: Complex::point(axial_rms_m[cells[0][0]]).ranges(),
        },
    };
    let zero = axial_rms_m.iter().flatten().all(|&v| v == 0.);
    let mut heap = BinaryHeap::new();
    let mut serial = cells.len();
    for (index, cell) in cells.iter().enumerate() {
        let mut net = [Complex::point([0., 0.]); 6];
        for i in 0..3 {
            net[i] = Complex::point(axial_rms_m[cell[i]]);
            candidate(net[i], VERTICES[i], index, cells, coordinates, &mut best)?;
        }
        for (k, (i, j)) in EDGES.iter().copied().enumerate() {
            net[3 + k] = if degree == 1 {
                net[i].scale(0.5)?.add(net[j].scale(0.5)?)?
            } else {
                let value = Complex::point(axial_rms_m[cell[3 + k]]);
                candidate(
                    value,
                    midpoint(VERTICES[i], VERTICES[j]),
                    index,
                    cells,
                    coordinates,
                    &mut best,
                )?;
                value
                    .scale(2.)?
                    .sub(net[i].scale(0.5)?.add(net[j].scale(0.5)?)?)?
            };
        }
        let upper = if zero {
            0.
        } else if degree == 1 {
            net[..3]
                .iter()
                .try_fold(0_f64, |a, c| -> Result<f64, Error> {
                    Ok(a.max(c.norm(true)?))
                })?
        } else {
            Node::upper(&net)?
        };
        heap.push(Node {
            net,
            vertices: VERTICES,
            cell: index,
            depth: 0,
            upper,
            serial: index,
            path: Vec::new(),
        });
    }
    let mut subdivisions = 0;
    let mut certificate = Vec::new();
    let (upper, stop) = loop {
        let upper = heap.peek().map_or(best.lower, |n| n.upper.max(best.lower));
        let lo = peak(best.lower, false)?;
        let hi = peak(upper, true)?;
        if hi - lo <= policy.absolute_tolerance_m + policy.relative_tolerance * hi {
            break (upper, Stop::Tolerance);
        }
        if degree == 1 {
            break (upper, Stop::Roundoff);
        }
        if subdivisions >= policy.max_subdivisions {
            break (upper, Stop::Budget);
        }
        let parent = heap.pop().ok_or(Error::Arithmetic)?;
        if parent.upper <= best.lower {
            certificate.push(Leaf {
                cell: parent.cell,
                path: parent.path,
            });
            continue;
        }
        if parent.depth >= policy.max_depth {
            certificate.push(Leaf {
                cell: parent.cell,
                path: parent.path,
            });
            break (upper, Stop::Depth);
        }
        for child in parent.refine(&mut serial)? {
            samples(&child, cells, coordinates, &mut best)?;
            heap.push(child);
        }
        subdivisions += 1;
    };
    certificate.extend(heap.into_iter().map(|node| Leaf {
        cell: node.cell,
        path: node.path,
    }));
    certificate.sort_by(|a, b| a.cell.cmp(&b.cell).then(a.path.cmp(&b.path)));
    let lower_peak_m = peak(best.lower, false)?;
    let upper_peak_m = peak(upper, true)?;
    if lower_peak_m > upper_peak_m {
        return Err(Error::Arithmetic);
    }
    Ok(Bounds {
        degree,
        original_cells: cells.len(),
        policy,
        lower_peak_m,
        upper_peak_m,
        witness: best.witness,
        subdivisions,
        certificate,
        stop,
    })
}
