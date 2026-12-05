//! Local HA8 assumed-strain operator with adaptive plastic Poisson coupling.
//!
//! Coordinates and velocities must use the same element-local frame. This is
//! the ICP=0/2 branch: normal terms retain all four corrected trilinear
//! modes; xy, xz, and yz shear retain modes (1,2), (1,3), and (2,3).
//! The modal construction corresponds to S8ZDERIC3/S8ZDERIM3, while force
//! projection is the transpose used by S8ZFINT3. The corotational increment
//! includes S8ZDEFO3's quadratic correction. Frame evolution, material updates,
//! and failure remain separate operations.

// Rust guideline compliant 2026-10-09
use sonium_fem::physics::solid::nonlinear_solid::{HEX_NODES, hex_jacobian, hex_shape_derivatives};

/// S8ZFORC3 visits t fastest, although point storage indexes r fastest.
pub const VISIT_ORDER: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];

/// Original S8ZFORC3 A_GAUSS table value for the two-point rule.
pub const GAUSS_POINT: f64 = 0.577350269189625;

/// Positive source Gauss volume and packed inverse-Jacobian entries.
#[derive(Debug, Clone, Copy)]
pub struct GaussGeometry {
    pub volume: f64,
    /// Physical component, then natural direction; one eighth of the inverse.
    pub scaled_inverse: [[f64; 3]; 3],
}

fn centroid_columns(coordinates: &[[f64; 3]; 8]) -> [[f64; 3]; 3] {
    std::array::from_fn(|d| {
        let x17 = coordinates[6][d] - coordinates[0][d];
        let x28 = coordinates[7][d] - coordinates[1][d];
        let x35 = coordinates[4][d] - coordinates[2][d];
        let x46 = coordinates[5][d] - coordinates[3][d];
        let a = x17 + x46;
        let b = x28 + x35;
        [a - b, x17 + x28 - x35 - x46, a + b]
    })
}

fn coordinate_modes(coordinates: &[[f64; 3]; 8]) -> [[f64; 3]; 4] {
    let modes = HEX_NODES.map(|[r, s, t]| [s * t, r * t, r * s, r * s * t]);
    std::array::from_fn(|m| {
        std::array::from_fn(|d| {
            coordinates
                .iter()
                .zip(modes)
                .map(|(x, h)| x[d] * h[m])
                .sum()
        })
    })
}

fn packed_geometry(columns: [[f64; 3]; 3], scale: f64) -> Result<GaussGeometry, &'static str> {
    let [j1, j4, j7] = columns[0];
    let [j2, j5, j8] = columns[1];
    let [j3, j6, j9] = columns[2];
    let c1 = j5 * j9 - j6 * j8;
    let c4 = j6 * j7 - j4 * j9;
    let c7 = j4 * j8 - j5 * j7;
    let volume = scale * (j1 * c1 + j2 * c4 + j3 * c7);
    if !volume.is_finite() || volume <= 0. {
        return Err("nonpositive HA8 source Jacobian");
    }
    let factor = scale / volume;
    let scaled_inverse = [
        [c1, -j2 * j9 + j3 * j8, j2 * j6 - j3 * j5],
        [c4, j1 * j9 - j3 * j7, -j1 * j6 + j3 * j4],
        [c7, -j1 * j8 + j2 * j7, j1 * j5 - j2 * j4],
    ]
    .map(|row| row.map(|v| factor * v));
    if scaled_inverse.iter().flatten().any(|v| !v.is_finite()) {
        return Err("HA8 source inverse overflow");
    }
    Ok(GaussGeometry {
        volume,
        scaled_inverse,
    })
}

fn gauss_from_modes(
    center: [[f64; 3]; 3],
    modes: [[f64; 3]; 4],
    [r, s, t]: [f64; 3],
) -> Result<GaussGeometry, &'static str> {
    let columns = std::array::from_fn(|d| {
        [
            center[d][0] + modes[2][d] * s + (modes[1][d] + modes[3][d] * s) * t,
            center[d][1] + modes[0][d] * t + (modes[2][d] + modes[3][d] * t) * r,
            center[d][2] + modes[1][d] * r + (modes[0][d] + modes[3][d] * r) * s,
        ]
    });
    // Original S8ZDERIPR3 ONE_OVER_512, unit Gauss weight for integration222.
    packed_geometry(columns, 0.001953125)
}

/// Evaluates the original positive-Jacobian, unit-weight Gauss geometry.
///
/// # Errors
/// Rejects nonfinite inputs, nonpositive Gauss volume and arithmetic overflow.
pub fn gauss_geometry(
    coordinates: &[[f64; 3]; 8],
    natural: [f64; 3],
) -> Result<GaussGeometry, &'static str> {
    if coordinates
        .iter()
        .flatten()
        .chain(&natural)
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite HA8 source Gauss coordinates");
    }
    gauss_from_modes(
        centroid_columns(coordinates),
        coordinate_modes(coordinates),
        natural,
    )
}

/// Computes source-ordered centroid gradients and physical volume.
///
/// S8ZDERIC3 forms opposite-node differences before its packed Jacobian and
/// cofactors. Its first four gradients determine the four opposite gradients.
/// Preserve this arithmetic rather than summing absolute-coordinate derivatives.
///
/// # Errors
/// Rejects nonfinite coordinates, nonpositive volume and arithmetic overflow.
pub fn centroid_geometry(
    coordinates: &[[f64; 3]; 8],
) -> Result<([[f64; 3]; 8], f64), &'static str> {
    if coordinates.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite HA8 centroid coordinates");
    }
    // Original ONE_OVER_64, with DET representing physical cube volume.
    let GaussGeometry {
        volume,
        scaled_inverse: inverse,
    } = packed_geometry(centroid_columns(coordinates), 0.015625)?;
    let mut gradients = [[0.; 3]; 8];
    for d in 0..3 {
        let [a, b, c] = inverse[d];
        let difference = a - b;
        gradients[1][d] = difference - c;
        gradients[3][d] = -difference - c;
        let sum = a + b;
        gradients[0][d] = -sum - c;
        gradients[2][d] = sum - c;
        gradients[4][d] = -gradients[2][d];
        gradients[5][d] = -gradients[3][d];
        gradients[6][d] = -gradients[0][d];
        gradients[7][d] = -gradients[1][d];
    }
    if gradients.iter().flatten().any(|v| !v.is_finite()) {
        return Err("HA8 centroid gradient overflow");
    }
    Ok((gradients, volume))
}

/// One integration point's work-conjugate strain operator.
#[derive(Debug, Clone)]
pub struct Point {
    /// Current differential volume including the quadrature weight.
    pub volume: f64,
    /// Engineering-strain order xx, yy, zz, xy, yz, zx; then node and component.
    pub strain: [[[f64; 3]; 8]; 6],
}

/// Separate material-strain and assumed-volume updates for one HA8 point.
#[derive(Debug, Clone, Copy)]
pub struct Kinematics {
    /// Original corrected engineering rates before timestep multiplication.
    pub strain_rate: [f64; 6],
    pub strain_increment: [f64; 6],
    /// DSV before the source's large-volume-change safeguard.
    pub assumed_volume_increment: f64,
    /// Multiplier for stored volume; specific energy uses its reciprocal.
    pub volume_scale: f64,
}

/// Persistent reference-volume and energy state before the HA8 density stage.
#[derive(Debug, Clone, Copy)]
pub struct VolumeState {
    pub reference_volume: f64,
    pub density: f64,
    /// Energy per stored reference volume, not energy per unit mass.
    pub specific_energy: f64,
}

/// Active Lagrangian density-stage inputs to the material update.
#[derive(Debug, Clone, Copy)]
pub struct VolumeUpdate {
    pub reference_volume: f64,
    pub density: f64,
    pub volume_increment: f64,
    /// SRHO3's response-1 ratio; the response-0 material caller uses density.
    pub compression: f64,
    /// Integrated energy before the material law adds this cycle's work.
    pub total_energy: f64,
}

impl VolumeState {
    /// Applies assumed-volume correction followed by the active SRHO3 density update.
    ///
    /// This covers ISMSTR=2, JLAG=1, OFF in (0,1], with equal stored and
    /// response reference volumes. The current volume is the geometric Gauss
    /// volume. The material law must add work and divide total energy by the
    /// returned reference volume before storing the next specific energy.
    /// Deleted elements and switches to small strain use separate source paths.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite volumes or densities, nonfinite energy,
    /// invalid assumed-volume scales, and overflow.
    pub fn advance(
        &self,
        initial_density: f64,
        current_volume: f64,
        kinematics: &Kinematics,
    ) -> Result<VolumeUpdate, &'static str> {
        if [
            self.reference_volume,
            self.density,
            initial_density,
            current_volume,
            kinematics.volume_scale,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || !self.specific_energy.is_finite()
        {
            return Err("invalid HA8 density input");
        }
        let reference_volume = self.reference_volume * kinematics.volume_scale;
        let ratio = reference_volume / current_volume;
        let update = VolumeUpdate {
            reference_volume,
            density: initial_density * ratio,
            volume_increment: current_volume - (initial_density / self.density) * reference_volume,
            compression: ratio - 1.,
            total_energy: (self.specific_energy / kinematics.volume_scale) * reference_volume,
        };
        if [update.reference_volume, update.density]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || [
                update.volume_increment,
                update.compression,
                update.total_energy,
            ]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("HA8 density update overflow");
        }
        Ok(update)
    }
}

impl Point {
    /// Computes the original active large-displacement HA8 point kinematics.
    ///
    /// S8ZDEFO3 forms DSV from the normal assumed-strain cross terms before
    /// its quadratic correction. Its volume update and inverse specific-energy
    /// update preserve their product; DSV remains separately available to SRHO3.
    ///
    /// # Errors
    /// Rejects invalid increments/activity or a singular volume correction.
    pub fn kinematics(
        &self,
        velocity: &[[f64; 3]; 8],
        dt: f64,
        activity: f64,
    ) -> Result<Kinematics, &'static str> {
        if !activity.is_finite() || !(0. ..=1.).contains(&activity) {
            return Err("invalid HA8 activity");
        }
        if !dt.is_finite() || dt <= 0. || velocity.iter().flatten().any(|v| !v.is_finite()) {
            return Err("invalid HA8 increment input");
        }
        let (gradient, primary_trace) = self.source_gradient(velocity);
        let strain_rate = source_corotated_rate(gradient, dt)?;
        let strain_increment = strain_rate.map(|rate| rate * dt);
        if strain_increment.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite HA8 increment");
        }
        // S8ZDEFO3 subtracts the two complete volume increments. Summing
        // only cross terms loses the original cancellation and rounding.
        let primary_volume_increment = primary_trace * dt;
        let corrected_volume_increment = (gradient[0][0] + gradient[1][1] + gradient[2][2]) * dt;
        let assumed_volume_increment =
            (corrected_volume_increment - primary_volume_increment) * activity;
        // Source TOL=ONE-EM20 rounds to one in double precision. Excessive
        // corrections are skipped for volume, but the original DSV is retained.
        let volume_scale = if assumed_volume_increment.abs() > 1. {
            1.
        } else {
            1. - assumed_volume_increment
        };
        if !assumed_volume_increment.is_finite() || volume_scale <= 0. {
            return Err("singular HA8 assumed-volume correction");
        }
        Ok(Kinematics {
            strain_rate,
            strain_increment,
            assumed_volume_increment,
            volume_scale,
        })
    }

    /// Evaluates the unsymmetric assumed local velocity gradient.
    pub fn velocity_gradient(&self, velocity: &[[f64; 3]; 8]) -> [[f64; 3]; 3] {
        self.source_gradient(velocity).0
    }

    fn source_gradient(&self, velocity: &[[f64; 3]; 8]) -> ([[f64; 3]; 3], f64) {
        let mut gradient = [[0.; 3]; 3];
        for (i, row) in gradient.iter_mut().enumerate() {
            row[i] = self.strain[i]
                .iter()
                .zip(velocity)
                .map(|(b, v)| b[i] * v[i])
                .sum();
        }
        let primary_trace = gradient[0][0] + gradient[1][1] + gradient[2][2];
        for (row, i, j) in [(3, 0, 1), (4, 1, 2), (5, 2, 0)] {
            for (b, v) in self.strain[row].iter().zip(velocity) {
                gradient[i][j] += b[i] * v[i];
                gradient[j][i] += b[j] * v[j];
            }
        }
        // Source updates each normal rate with eight B products in order:
        // BXY, BXZ, BYX, BYZ, BZX, BZY. Add onto the existing rate directly.
        for (normal, component) in [(1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2)] {
            for (b, v) in self.strain[normal].iter().zip(velocity) {
                gradient[normal][normal] += b[component] * v[component];
            }
        }
        (gradient, primary_trace)
    }

    /// Computes the large-displacement corotational engineering strain increment.
    ///
    /// S8ZDEFO3's JCVT!=0, ISCAU=0 branch subtracts half the quadratic
    /// displacement-gradient product from the symmetric increment. The caller
    /// supplies velocities and geometry in the current element-local frame;
    /// this operation does not transport stresses or update that frame.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite timesteps or nonfinite velocities/results.
    pub fn corotated_increment(
        &self,
        velocity: &[[f64; 3]; 8],
        dt: f64,
    ) -> Result<[f64; 6], &'static str> {
        if !dt.is_finite() || dt <= 0. || velocity.iter().flatten().any(|v| !v.is_finite()) {
            return Err("invalid HA8 increment input");
        }
        let increment =
            source_corotated_rate(self.velocity_gradient(velocity), dt)?.map(|rate| rate * dt);
        if increment.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite HA8 increment");
        }
        Ok(increment)
    }

    /// Evaluates the local engineering strain rate.
    pub fn rate(&self, velocity: &[[f64; 3]; 8]) -> [f64; 6] {
        self.strain.map(|row| {
            row.iter()
                .zip(velocity)
                .map(|(b, v)| b.iter().zip(v).map(|(x, y)| x * y).sum::<f64>())
                .sum()
        })
    }

    /// Adds internal resisting force using Cauchy stress in matching Voigt order.
    pub fn add_force(&self, stress: &[f64; 6], force: &mut [[f64; 3]; 8]) {
        let s = stress.map(|sigma| sigma * self.volume);
        // S8ZFINT3 adds each three-product primary contraction, then a
        // separate two-product cross-normal contraction onto the old force.
        for (n, nodal) in force.iter_mut().enumerate() {
            nodal[0] += s[0] * self.strain[0][n][0]
                + s[3] * self.strain[3][n][0]
                + s[5] * self.strain[5][n][0];
            nodal[1] += s[1] * self.strain[1][n][1]
                + s[3] * self.strain[3][n][1]
                + s[4] * self.strain[4][n][1];
            nodal[2] += s[2] * self.strain[2][n][2]
                + s[5] * self.strain[5][n][2]
                + s[4] * self.strain[4][n][2];
            nodal[0] += s[1] * self.strain[1][n][0] + s[2] * self.strain[2][n][0];
            nodal[1] += s[0] * self.strain[0][n][1] + s[2] * self.strain[2][n][1];
            nodal[2] += s[0] * self.strain[0][n][2] + s[1] * self.strain[1][n][2];
        }
    }
}

fn source_corotated_rate(
    [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]]: [[f64; 3]; 3],
    dt: f64,
) -> Result<[f64; 6], &'static str> {
    // Original S8ZDEFO3 computes rates first; the material law multiplies
    // those rates by DT1. Preserve the individual source product orders.
    let half_dt = 0.5 * dt;
    let twice_half_dt = 2. * half_dt;
    let rates = [
        xx - half_dt * (xx * xx + yx * yx + zx * zx),
        yy - half_dt * (yy * yy + zy * zy + xy * xy),
        zz - half_dt * (zz * zz + xz * xz + yz * yz),
        xy + yx - twice_half_dt * (xx * xy + yx * yy + zx * zy),
        yz + zy - twice_half_dt * (yy * yz + zy * zz + xy * xz),
        xz + zx - twice_half_dt * (zz * zx + xz * xx + yz * yx),
    ];
    if rates.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite HA8 rate");
    }
    Ok(rates)
}

/// Builds eight HA8 integration operators from current element-local coordinates.
///
/// # Errors
/// Rejects nonfinite coordinates or nonpositive centroid/Gauss Jacobians.
pub fn points(coordinates: &[[f64; 3]; 8]) -> Result<[Point; 8], &'static str> {
    points_with_poisson(coordinates, 0.).map(|operators| *operators)
}

/// Computes the original HA8 timestep stability length at each point visit.
///
/// S8ZDERIC3 supplies the reciprocal maximum centroid cofactor norm, with its
/// source scale factor. S8ZDERIM3 then takes a running minimum in Gauss order.
/// Earlier points therefore need not use the final element minimum. This
/// covers the original nondegenerate ISOLID14, IDTS6=0, elastic Poisson=0 path.
///
/// # Errors
/// Rejects invalid coordinates, centroid geometry, point volumes and overflow.
pub fn timestep_lengths(
    coordinates: &[[f64; 3]; 8],
    point_volumes: [f64; 8],
) -> Result<[f64; 8], &'static str> {
    if !coordinates.iter().flatten().all(|v| v.is_finite())
        || point_volumes.iter().any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err("invalid HA8 timestep geometry input");
    }
    let (j, det, _) = hex_jacobian(coordinates, &hex_shape_derivatives(&[0.; 3]));
    if !det.is_finite() || det <= 0. {
        return Err("invalid HA8 timestep centroid");
    }
    let column = |c| [j[c], j[3 + c], j[6 + c]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let maximum = (0..3)
        .map(|i| {
            cross(column((i + 1) % 3), column((i + 2) % 3))
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt()
        })
        .fold(0_f64, f64::max);
    if !maximum.is_finite() || maximum <= 0. {
        return Err("invalid HA8 timestep surface metric");
    }
    // Source JAC=8*J_center, so 128*V*SMAX=2*V/max|cofactor(J_center)|.
    let mut running = 1e30_f64;
    let mut result = [0.; 8];
    for i in VISIT_ORDER {
        let v = point_volumes[i];
        let length = 2. * v / maximum;
        if !length.is_finite() || length <= 0. {
            return Err("HA8 timestep length overflow");
        }
        running = running.min(length);
        result[i] = running;
    }
    Ok(result)
}

/// Evaluates the source's plastic-strain-dependent assumed Poisson coefficient.
///
/// # Errors
/// Rejects nonfinite values, negative plastic strain, or invalid elastic constants.
pub fn effective_poisson(
    stress: [f64; 6],
    plastic_strain: f64,
    young: f64,
    poisson: f64,
) -> Result<f64, &'static str> {
    if stress.iter().any(|v| !v.is_finite())
        || !plastic_strain.is_finite()
        || plastic_strain < 0.
        || !young.is_finite()
        || young <= 0.
        || !poisson.is_finite()
        || !(-1. ..0.5).contains(&poisson)
    {
        return Err("invalid HA8 effective Poisson input");
    }
    if plastic_strain == 0. {
        return Ok(poisson);
    }
    let q_squared = 0.5
        * ((stress[0] - stress[1]).powi(2)
            + (stress[1] - stress[2]).powi(2)
            + (stress[0] - stress[2]).powi(2))
        + 3. * stress[3..].iter().map(|v| v * v).sum::<f64>();
    if !q_squared.is_finite() {
        return Err("nonfinite HA8 equivalent stress");
    }
    let fraction = plastic_strain / (q_squared.sqrt() / young + plastic_strain);
    Ok(poisson + (0.5 - poisson) * fraction)
}

/// Builds HA8 operators including the assumed normal-strain cross terms.
///
/// `poisson` is the effective coefficient supplied by S8ZSIGP3 for ICP=2,
/// rather than the elastic material constant once plastic flow begins.
/// Fixed-size heap storage avoids copying the large operator array through
/// each caller's stack; all point values and their construction order are retained.
///
/// # Errors
/// Rejects invalid geometry or coefficients outside (-1, .5].
pub fn points_with_poisson(
    coordinates: &[[f64; 3]; 8],
    poisson: f64,
) -> Result<Box<[Point; 8]>, &'static str> {
    if !poisson.is_finite() || poisson <= -1. || poisson > 0.5 {
        return Err("invalid HA8 assumed Poisson coefficient");
    }
    if coordinates.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite HA8 geometry");
    }
    let (center, _) = centroid_geometry(coordinates)?;
    // Modes eta*zeta, xi*zeta, xi*eta, xi*eta*zeta. Removing
    // their linear-coordinate content makes the operator affine-complete.
    let modes: [[f64; 4]; 8] = HEX_NODES.map(|[r, s, t]| [s * t, r * t, r * s, r * s * t]);
    let coordinates_by_mode = coordinate_modes(coordinates);
    let columns = centroid_columns(coordinates);
    let projections: [[f64; 4]; 4] = std::array::from_fn(|a| {
        std::array::from_fn(|m| {
            center[a][0] * coordinates_by_mode[m][0]
                + center[a][1] * coordinates_by_mode[m][1]
                + center[a][2] * coordinates_by_mode[m][2]
        })
    });
    let mut result = Vec::with_capacity(8);
    // Source IP = IR + ((IS-1) + (IT-1)*NPTS)*NPTR: r varies fastest.
    for index in 0..8 {
        // Retain the original caller's decimal constant, rather than 1/sqrt(3).
        let [r, s, t] = std::array::from_fn(|d| {
            if index & (1 << d) == 0 {
                -GAUSS_POINT
            } else {
                GAUSS_POINT
            }
        });
        let natural = [r, s, t];
        let geometry = gauss_from_modes(columns, coordinates_by_mode, natural)?;
        let modal: [[f64; 3]; 4] = std::array::from_fn(|m| {
            std::array::from_fn(|d| {
                let [a, b, c] = geometry.scaled_inverse[d];
                match m {
                    0 => c * s + b * t,
                    1 => a * t + c * r,
                    2 => b * r + a * s,
                    _ => a * (s * t) + b * (r * t) + c * (r * s),
                }
            })
        });
        let mut strain = [[[0.; 3]; 8]; 6];
        let nu1 = poisson / (1. - poisson);
        // S8ZDERIM3 evaluates paired nodes as symmetric +/- antisymmetric
        // parts, then adds the six Poisson cross terms in a separate pass.
        for (a, b) in [(0, 6), (1, 7), (2, 4), (3, 5)] {
            let g: [[f64; 4]; 3] =
                std::array::from_fn(|d| std::array::from_fn(|m| projections[a][m] * modal[m][d]));
            let fourth = -modes[a][3];
            for d in 0..3 {
                let symmetric = modes[a][0] * modal[0][d]
                    + modes[a][1] * modal[1][d]
                    + modes[a][2] * modal[2][d];
                let antisymmetric =
                    fourth * modal[3][d] + g[d][0] + g[d][1] + g[d][2] + g[d][3] - center[a][d];
                strain[d][a][d] = symmetric - antisymmetric;
                strain[d][b][d] = symmetric + antisymmetric;
            }
            for (row, i, j, m1, m2) in [(3, 0, 1, 0, 1), (4, 1, 2, 1, 2), (5, 2, 0, 0, 2)] {
                for (component, d) in [(i, j), (j, i)] {
                    let symmetric = modes[a][m1] * modal[m1][d] + modes[a][m2] * modal[m2][d];
                    let antisymmetric = g[d][m1] + g[d][m2] - center[a][d];
                    strain[row][a][component] = symmetric - antisymmetric;
                    strain[row][b][component] = symmetric + antisymmetric;
                }
            }
            for (normal, d, main, coupled) in [
                (1, 0, 0, 2),
                (2, 0, 0, 1),
                (0, 1, 1, 2),
                (2, 1, 1, 0),
                (0, 2, 2, 1),
                (1, 2, 2, 0),
            ] {
                let common = -poisson * (fourth * modal[3][d] + g[d][main] + g[d][3]);
                let antisymmetric = -nu1 * g[d][coupled] + common;
                let correction = -poisson * modal[main][d];
                let coupled_correction = -nu1 * modal[coupled][d];
                strain[normal][a][d] = -antisymmetric
                    + modes[a][main] * correction
                    + modes[a][coupled] * coupled_correction;
                strain[normal][b][d] = antisymmetric
                    + modes[a][main] * correction
                    + modes[a][coupled] * coupled_correction;
            }
        }
        if strain
            .as_flattened()
            .as_flattened()
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite HA8 assumed-strain operator");
        }
        result.push(Point {
            volume: geometry.volume,
            strain,
        });
    }
    result
        .into_boxed_slice()
        .try_into()
        .map_err(|_| "HA8 requires eight points")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_forces_match_compiled_source_with_nonzero_accumulators_exactly() {
        use std::{collections::BTreeMap, io::Read};
        let decode = |bytes: &[u8]| {
            let mut text = String::new();
            flate2::read::GzDecoder::new(bytes)
                .read_to_string(&mut text)
                .unwrap();
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        };
        let operators = decode(include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_prepared_strain_reference.json.gz"
        ));
        let fixture = decode(include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_prepared_force_reference.json.gz"
        ));
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 24960);
        let mut cache = BTreeMap::new();
        for record in records {
            let index = record["operator_record"].as_u64().unwrap() as usize;
            let operator = &operators["records"][index];
            let case = operator["case"].as_str().unwrap();
            let nu = operator["poisson"].as_f64().unwrap();
            let points = cache
                .entry((case.to_owned(), nu.to_bits()))
                .or_insert_with(|| {
                    let coordinates =
                        serde_json::from_value(operator["coordinates"].clone()).unwrap();
                    points_with_poisson(&coordinates, nu).unwrap()
                });
            let point = &points[operator["point"].as_u64().unwrap() as usize];
            let mut stress: [f64; 6] = serde_json::from_value(record["stress"].clone()).unwrap();
            for normal in &mut stress[..3] {
                *normal -= record["bulk_viscosity"].as_f64().unwrap();
            }
            let source_seed: [[f64; 3]; 8] =
                serde_json::from_value(record["force_seed"].clone()).unwrap();
            // This API accumulates resistance; source F stores its negative.
            let mut resistance = source_seed.map(|row| row.map(|v| -v));
            point.add_force(&stress, &mut resistance);
            let expected: [[f64; 3]; 8] = serde_json::from_value(record["forces"].clone()).unwrap();
            for (actual, expected) in resistance.iter().flatten().zip(expected.iter().flatten()) {
                assert_eq!(-actual, *expected, "operator {index} force");
            }
        }
    }

    #[test]
    fn source_prepared_assumed_strain_coefficients_match_exactly() {
        use std::{collections::BTreeMap, io::Read};
        let compressed = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_prepared_strain_reference.json.gz"
        );
        let mut text = String::new();
        flate2::read::GzDecoder::new(&compressed[..])
            .read_to_string(&mut text)
            .unwrap();
        let fixture: serde_json::Value = serde_json::from_str(&text).unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 6240);
        let mut operators = BTreeMap::new();
        for row in records {
            let case = row["case"].as_str().unwrap();
            let nu = row["poisson"].as_f64().unwrap();
            let points = operators
                .entry((case.to_owned(), nu.to_bits()))
                .or_insert_with(|| {
                    let coordinates = serde_json::from_value(row["coordinates"].clone()).unwrap();
                    points_with_poisson(&coordinates, nu).unwrap()
                });
            let point = &points[row["point"].as_u64().unwrap() as usize];
            assert_eq!(point.volume, row["volume"].as_f64().unwrap());
            for (component, d, prefix) in [
                (0, 0, "PX"),
                (1, 1, "PY"),
                (2, 2, "PZ"),
                (3, 0, "PXY"),
                (3, 1, "PYX"),
                (4, 1, "PYZ"),
                (4, 2, "PZY"),
                (5, 0, "PXZ"),
                (5, 2, "PZX"),
                (1, 0, "BXY"),
                (2, 0, "BXZ"),
                (0, 1, "BYX"),
                (2, 1, "BYZ"),
                (0, 2, "BZX"),
                (1, 2, "BZY"),
            ] {
                for node in 0..8 {
                    let field = format!("{prefix}{}", node + 1);
                    let expected = row["derivatives"][&field].as_f64().unwrap();
                    assert_eq!(
                        point.strain[component][node][d], expected,
                        "{case} point{} nu{nu} {field}",
                        row["point"]
                    );
                }
            }
        }
    }

    #[test]
    fn original_gauss_volume_and_inverse_match_compiled_source_exactly() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_gauss_geometry_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 1560);
        for row in records {
            let coordinates = serde_json::from_value(row["coordinates"].clone()).unwrap();
            let natural = serde_json::from_value(row["natural"].clone()).unwrap();
            let actual = gauss_geometry(&coordinates, natural).unwrap();
            assert_eq!(
                actual.volume,
                row["volume"].as_f64().unwrap(),
                "{} {}",
                row["case"],
                row["point"]
            );
            let expected: [[f64; 3]; 3] =
                serde_json::from_value(row["scaled_inverse"].clone()).unwrap();
            assert_eq!(
                actual.scaled_inverse, expected,
                "{} {}",
                row["case"], row["point"]
            );
        }
        assert!(gauss_geometry(&[[0.; 3]; 8], [0.; 3]).is_err());
        assert!(gauss_geometry(&HEX_NODES, [f64::NAN; 3]).is_err());
    }

    #[test]
    fn centroid_volume_and_gradients_match_compiled_source_exactly() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_centroid_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 195);
        for row in records {
            let coords = serde_json::from_value(row["coordinates"].clone()).unwrap();
            let (gradients, volume) = centroid_geometry(&coords).unwrap();
            assert_eq!(volume, row["volume"].as_f64().unwrap(), "{}", row["case"]);
            let first: [[f64; 3]; 4] =
                serde_json::from_value(row["gradients_first_four"].clone()).unwrap();
            assert_eq!(&gradients[..4], &first, "{}", row["case"]);
            for (a, b) in [(4, 2), (5, 3), (6, 0), (7, 1)] {
                assert_eq!(gradients[a], gradients[b].map(|x| -x));
            }
        }
    }

    #[test]
    fn original_timestep_lengths_match_compiled_source_geometry_and_visit_order() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_lengths_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 125);
        let mut nonconstant = false;
        for record in records {
            let coords: [[f64; 3]; 8] =
                serde_json::from_value(record["coordinates"].clone()).unwrap();
            let volumes = points(&coords).unwrap().map(|p| p.volume);
            let actual = timestep_lengths(&coords, volumes).unwrap();
            let expected: [f64; 8] =
                serde_json::from_value(record["viscosity_lengths"].clone()).unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-13 * (1. + b.abs()), "{}", record["case"]);
            }
            assert!(VISIT_ORDER.windows(2).all(|w| actual[w[1]] <= actual[w[0]]));
            nonconstant |= expected[0] - expected[7] > 1e-5;
        }
        assert!(
            nonconstant,
            "controls must distinguish running minimum from a final element minimum"
        );
        assert!(timestep_lengths(&HEX_NODES, [0.; 8]).is_err());
        assert!(timestep_lengths(&[[0.; 3]; 8], [1.; 8]).is_err());
    }

    #[test]
    fn density_stage_matches_compiled_source() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_density_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 108);
        for record in records {
            let value = |name: &str| record[name].as_f64().unwrap();
            let state = VolumeState {
                reference_volume: value("reference"),
                density: value("old_density"),
                specific_energy: value("old_specific_energy"),
            };
            let kinematics = Kinematics {
                strain_rate: [0.; 6],
                strain_increment: [0.; 6],
                assumed_volume_increment: 1. - value("scale"),
                volume_scale: value("scale"),
            };
            let update = state
                .advance(
                    value("initial_density"),
                    value("current_volume"),
                    &kinematics,
                )
                .unwrap();
            for (name, actual) in [
                ("density", update.density),
                ("volume_increment", update.volume_increment),
                ("total_energy", update.total_energy),
                ("reference_volume", update.reference_volume),
                ("response_reference_volume", update.reference_volume),
            ] {
                assert!(
                    (actual - value(name)).abs() < 1e-13,
                    "{name}: {actual} != {}",
                    value(name)
                );
            }
            if record["response"].as_u64().unwrap() == 1 {
                assert!((update.compression - value("compression")).abs() < 1e-14);
            }
            assert!(
                (update.total_energy - state.specific_energy * state.reference_volume).abs()
                    < 1e-13
            );
        }
    }

    #[test]
    fn prepared_kinematics_match_compiled_source_exactly() {
        use std::{collections::BTreeMap, io::Read};
        let decode = |bytes: &[u8]| {
            let mut text = String::new();
            flate2::read::GzDecoder::new(bytes)
                .read_to_string(&mut text)
                .unwrap();
            serde_json::from_str::<serde_json::Value>(&text).unwrap()
        };
        let operators = decode(include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_prepared_strain_reference.json.gz"
        ));
        let fixture = decode(include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_prepared_kinematics_reference.json.gz"
        ));
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 12480);
        let mut cache = BTreeMap::new();
        for record in records {
            let index = record["operator_index"].as_u64().unwrap() as usize;
            let operator = &operators["records"][index];
            let case = operator["case"].as_str().unwrap();
            let nu = operator["poisson"].as_f64().unwrap();
            let points = cache
                .entry((case.to_owned(), nu.to_bits()))
                .or_insert_with(|| {
                    let coordinates =
                        serde_json::from_value(operator["coordinates"].clone()).unwrap();
                    points_with_poisson(&coordinates, nu).unwrap()
                });
            let point = &points[operator["point"].as_u64().unwrap() as usize];
            let actual = point
                .kinematics(
                    &serde_json::from_value(record["velocity"].clone()).unwrap(),
                    record["dt"].as_f64().unwrap(),
                    record["activity"].as_f64().unwrap(),
                )
                .unwrap();
            for (i, value) in actual.strain_increment.iter().enumerate() {
                assert_eq!(
                    *value,
                    record["strain_increment"][i].as_f64().unwrap(),
                    "operator {index} strain {i}"
                );
            }
            for (name, value) in [
                ("assumed_volume_increment", actual.assumed_volume_increment),
                ("updated_volume", point.volume * actual.volume_scale),
                (
                    "updated_response_volume",
                    point.volume * actual.volume_scale,
                ),
                ("updated_specific_energy", 2. / actual.volume_scale),
            ] {
                assert_eq!(
                    value,
                    record[name].as_f64().unwrap(),
                    "operator {index} {name}"
                );
            }
        }
    }

    #[test]
    fn kinematics_match_compiled_source_and_preserve_volume_energy_product() {
        let operators: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_operator_reference.json"
        ))
        .unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_kinematics_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 128);
        for record in records {
            let index = record["operator_index"].as_u64().unwrap() as usize;
            let operator = &operators["records"][index];
            let coordinates = serde_json::from_value(operator["coordinates"].clone()).unwrap();
            let point = &points_with_poisson(&coordinates, operator["poisson"].as_f64().unwrap())
                .unwrap()[index % 8];
            let velocity = serde_json::from_value(record["velocity"].clone()).unwrap();
            let actual = point
                .kinematics(
                    &velocity,
                    record["dt"].as_f64().unwrap(),
                    record["activity"].as_f64().unwrap(),
                )
                .unwrap();
            for (i, value) in actual.strain_increment.iter().enumerate() {
                let expected = record["strain_increment"][i].as_f64().unwrap();
                assert!(
                    (value - expected).abs() < 1e-14,
                    "operator {index} strain {i}: {value} != {expected}"
                );
            }
            for (name, value) in [
                ("assumed_volume_increment", actual.assumed_volume_increment),
                ("updated_volume", point.volume * actual.volume_scale),
                (
                    "updated_response_volume",
                    point.volume * actual.volume_scale,
                ),
                ("updated_specific_energy", 2. / actual.volume_scale),
            ] {
                let expected = record[name].as_f64().unwrap();
                assert!(
                    (value - expected).abs() < 1e-13,
                    "operator {index} {name}: {value} != {expected}"
                );
            }
            let product = point.volume * actual.volume_scale * (2. / actual.volume_scale);
            assert!((product - 2. * point.volume).abs() < 1e-13);
        }
    }

    #[test]
    fn volume_correction_rejects_invalid_activity_and_vanishes_for_affine_motion() {
        let coordinates = warped();
        let velocity = coordinates.map(|[x, y, z]| [x + y, y - z, 2. * z]);
        for point in points_with_poisson(&coordinates, 0.49).unwrap().iter() {
            for activity in [-1., 1.1, f64::NAN] {
                assert!(point.kinematics(&velocity, 0.01, activity).is_err());
            }
            let update = point.kinematics(&velocity, 0.01, 1.).unwrap();
            assert!(update.assumed_volume_increment.abs() < 1e-14);
            assert!((update.volume_scale - 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn plastic_poisson_has_elastic_and_incompressible_limits() {
        assert_eq!(effective_poisson([0.; 6], 0., 70., 0.).unwrap(), 0.);
        assert_eq!(effective_poisson([0.; 6], 0.1, 70., 0.).unwrap(), 0.5);
        let stress = [7., 0., 0., 0., 0., 0.];
        assert!((effective_poisson(stress, 0.1, 70., 0.).unwrap() - 0.25).abs() < 1e-15);
        let shifted = [107., 100., 100., 0., 0., 0.];
        assert_eq!(
            effective_poisson(stress, 0.1, 70., 0.),
            effective_poisson(shifted, 0.1, 70., 0.)
        );
        assert!(effective_poisson(stress, -0.1, 70., 0.).is_err());
        assert!(effective_poisson(stress, 0.1, 0., 0.).is_err());
        assert!(points_with_poisson(&HEX_NODES, f64::NAN).is_err());
        assert!(points_with_poisson(&HEX_NODES, 0.51).is_err());
    }

    #[test]
    fn adaptive_cross_terms_preserve_affine_motion() {
        let x = warped();
        let velocity = x.map(|[x, y, z]| {
            [
                2. * x + 3. * y - z,
                -x + 4. * y + 2. * z,
                3. * x - y + 5. * z,
            ]
        });
        for nu in [0.15, 0.49, 0.5] {
            for point in points_with_poisson(&x, nu).unwrap().iter() {
                for (actual, expected) in point.rate(&velocity).iter().zip([2., 4., 5., 2., 1., 2.])
                {
                    assert!((actual - expected).abs() < 1e-13);
                }
                let g = point.velocity_gradient(&velocity);
                for (row, expected) in g.iter().zip([[2., 3., -1.], [-1., 4., 2.], [3., -1., 5.]]) {
                    assert!(row.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-13));
                }
            }
        }
    }

    #[test]
    fn finite_affine_increment_matches_current_configuration_strain() {
        let stretch = [0.8, 1.2, 1.05];
        let dt = 0.03;
        let old = warped();
        let current = old.map(|x| std::array::from_fn(|i| stretch[i] * x[i]));
        let velocity =
            std::array::from_fn(|n| std::array::from_fn(|i| (current[n][i] - old[n][i]) / dt));
        for point in points(&current).unwrap() {
            let actual = point.corotated_increment(&velocity, dt).unwrap();
            for i in 0..3 {
                let expected = 0.5 * (1. - 1. / stretch[i].powi(2));
                assert!((actual[i] - expected).abs() < 1e-13);
            }
            assert!(actual[3..].iter().all(|v| v.abs() < 1e-13));
        }
    }

    #[test]
    fn finite_rigid_rotation_has_zero_strain_increment() {
        let dt = 0.02;
        let (s, c) = 0.6_f64.sin_cos();
        let old = warped();
        let current = old.map(|[x, y, z]| [c * x - s * y, s * x + c * y, z]);
        let velocity =
            std::array::from_fn(|n| std::array::from_fn(|i| (current[n][i] - old[n][i]) / dt));
        for point in points(&current).unwrap() {
            assert!(point.rate(&velocity)[0].abs() > 1.);
            assert!(
                point
                    .corotated_increment(&velocity, dt)
                    .unwrap()
                    .iter()
                    .all(|v| v.abs() < 1e-13)
            );
        }
    }

    #[test]
    fn nonfinite_increment_input_is_rejected() {
        let point = &points(&HEX_NODES).unwrap()[0];
        for dt in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(point.corotated_increment(&[[0.; 3]; 8], dt).is_err());
        }
        assert!(point.corotated_increment(&[[f64::NAN; 3]; 8], 0.1).is_err());
    }

    #[test]
    fn derivative_coefficients_match_compiled_pinned_source() {
        for text in [
            include_str!(
                "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_operator_reference.json"
            ),
            include_str!(
                "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_original_gauss_reference.json"
            ),
        ] {
            let fixture: serde_json::Value = serde_json::from_str(text).unwrap();
            if let Some(caller) = fixture.get("original_caller") {
                assert_eq!(GAUSS_POINT, caller["gauss_point"].as_f64().unwrap());
            }
            let records = fixture["records"].as_array().unwrap();
            assert_eq!(records.len(), 64);
            for (index, record) in records.iter().enumerate() {
                let coordinates: [[f64; 3]; 8] =
                    serde_json::from_value(record["coordinates"].clone()).unwrap();
                let point = &points_with_poisson(&coordinates, record["poisson"].as_f64().unwrap())
                    .unwrap()[index % 8];
                assert!((point.volume - record["volume"].as_f64().unwrap()).abs() < 1e-13);
                for (row, component, prefix) in [
                    (0, 0, "PX"),
                    (1, 1, "PY"),
                    (2, 2, "PZ"),
                    (3, 0, "PXY"),
                    (3, 1, "PYX"),
                    (4, 1, "PYZ"),
                    (4, 2, "PZY"),
                    (5, 0, "PXZ"),
                    (5, 2, "PZX"),
                    (1, 0, "BXY"),
                    (2, 0, "BXZ"),
                    (0, 1, "BYX"),
                    (2, 1, "BYZ"),
                    (0, 2, "BZX"),
                    (1, 2, "BZY"),
                ] {
                    for node in 0..8 {
                        let name = format!("{prefix}{}", node + 1);
                        let expected = record["derivatives"][&name].as_f64().unwrap();
                        let actual = point.strain[row][node][component];
                        assert!(
                            (actual - expected).abs() < 1e-14,
                            "record {index} {name}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
    }

    fn warped() -> [[f64; 3]; 8] {
        HEX_NODES.map(|[r, s, t]| {
            [
                2. * r + 0.1 * s * t,
                3. * s + 0.2 * r * t,
                4. * t + 0.3 * r * s,
            ]
        })
    }

    #[test]
    fn warped_affine_field_and_rigid_rotation() {
        let x = warped();
        let v = x.map(|[x, y, z]| {
            [
                2. * x + 3. * y - z + 7.,
                -x + 4. * y + 2. * z - 5.,
                3. * x - y + 5. * z + 2.,
            ]
        });
        let rigid = x.map(|[x, y, z]| [2. * z - 3. * y + 4., 3. * x - z - 8., y - 2. * x + 1.]);
        for point in points(&x).unwrap() {
            for (actual, expected) in point.rate(&v).iter().zip([2., 4., 5., 2., 1., 2.]) {
                assert!((actual - expected).abs() < 1e-13);
            }
            assert!(point.rate(&rigid).iter().all(|v| v.abs() < 1e-13));
        }
    }

    #[test]
    fn assumed_shear_removes_parasitic_bending_shear() {
        let x = HEX_NODES;
        // v_x=x*y, v_y=-x^2/2 sampled at nodes: xx varies with y;
        // standard trilinear interpolation has parasitic gamma_xy=x.
        let v = x.map(|[x, y, _]| [x * y, -0.5 * x * x, 0.]);
        let result = points(&x).unwrap();
        for point in &result {
            let rate = point.rate(&v);
            assert!(rate[0].abs() > 0.5);
            assert!(rate[3].abs() < 1e-14);
        }
        assert!((result.iter().map(|p| p.volume).sum::<f64>() - 8.).abs() < 1e-13);
    }

    #[test]
    fn forces_preserve_virtual_work_and_momentum() {
        let x = warped();
        let v: [[f64; 3]; 8] =
            std::array::from_fn(|a| std::array::from_fn(|i| ((a * 3 + i) as f64).sin()));
        let stress = [0.3, -0.2, 0.1, 0.17, -0.07, 0.09];
        let mut force = [[0.; 3]; 8];
        let mut power = 0.;
        for point in points_with_poisson(&x, 0.49).unwrap().iter() {
            power += point.volume
                * point
                    .rate(&v)
                    .iter()
                    .zip(stress)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            point.add_force(&stress, &mut force);
        }
        let nodal_power: f64 = force
            .iter()
            .flatten()
            .zip(v.iter().flatten())
            .map(|(a, b)| a * b)
            .sum();
        assert!((power - nodal_power).abs() < 1e-12);
        for i in 0..3 {
            assert!(force.iter().map(|f| f[i]).sum::<f64>().abs() < 1e-12);
        }
    }

    #[test]
    fn extreme_aspect_ratio_preserves_affine_extension_and_overflow_checks() {
        // Finite operators span450 orders of geometric scale. Extending only
        // the thin axis gives a unit strain rate without overflowing the field.
        let x = HEX_NODES.map(|[r, s, t]| [r * 1e-300, s * 1e150, t * 1e150]);
        let velocity = x.map(|p| [p[0], 0., 0.]);
        for point in points_with_poisson(&x, 0.3).unwrap().iter() {
            for (value, expected) in point
                .rate(&velocity)
                .into_iter()
                .zip([1., 0., 0., 0., 0., 0.])
            {
                assert!((value - expected).abs() < 1e-13);
            }
        }
        let thinner = HEX_NODES.map(|[r, s, t]| [r * 1e-310, s * 1e150, t * 1e150]);
        assert_eq!(
            points_with_poisson(&thinner, 0.3).unwrap_err(),
            "HA8 source inverse overflow"
        );
    }

    #[test]
    fn invalid_geometry_is_rejected() {
        assert!(points(&[[0.; 3]; 8]).is_err());
        let mut x = HEX_NODES;
        x[0][0] = f64::NAN;
        assert!(points(&x).is_err());
        assert!(points(&HEX_NODES.map(|[r, s, t]| [-r, s, t])).is_err());
    }
}
