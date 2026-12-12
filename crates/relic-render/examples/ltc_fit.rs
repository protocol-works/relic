//! Fits the Linearly Transformed Cosine (LTC) lookup table that `relic-render` embeds for
//! [`relic_core::RectAreaLight`] shading, following Heitz, Dupuy, Hill & Neubelt, *Real-Time
//! Polygonal-Light Shading with Linearly Transformed Cosines* (SIGGRAPH 2016).
//!
//! For every (roughness, view angle) cell the fit finds the `3 × 3` matrix that warps a clamped
//! cosine lobe into the GGX specular lobe, so that integrating GGX over a polygon becomes the
//! closed-form integral of a cosine over the transformed polygon.
//!
//! The table is parameterized by `u = roughness` and `v = sqrt(1 - cos θ)`. The output is a
//! `128 × 64` `Rgba16Float` atlas, little-endian, row-major:
//!
//! * left half: the four non-trivial terms of the inverse matrix, normalized by its centre term,
//! * right half: `r` = directional albedo of the lobe, `g` = its Schlick Fresnel-weighted part.
//!
//! The fit is deterministic. Regenerate the embedded table with:
//!
//! ```text
//! cargo run -p relic-render --example ltc_fit --release
//! ```
//!
//! Pass `--out <path>` to write somewhere else.

use std::f64::consts::{PI, TAU};
use std::path::PathBuf;
use std::process::ExitCode;

use glam::{DMat3, DVec3};

/// Table resolution along both the roughness and the view-angle axis.
const SIZE: usize = 64;
/// Stratified samples per axis used to measure a lobe and to score a fit.
const SAMPLES: usize = 32;
/// Smallest GGX `α` fitted; keeps the inverse matrix of the sharpest lobe within `f16` range.
const MIN_ALPHA: f64 = 1e-4;
/// Largest view angle fitted, just short of grazing where the lobe degenerates.
const MAX_THETA: f64 = 1.57;

/// Smith `Λ` for GGX with roughness `alpha` at `cos_theta` from the normal.
fn smith_lambda(alpha: f64, cos_theta: f64) -> f64 {
    if cos_theta >= 1.0 {
        return 0.0;
    }
    let tan2 = (1.0 - cos_theta * cos_theta) / (cos_theta * cos_theta).max(1e-300);
    0.5 * (-1.0 + (1.0 + alpha * alpha * tan2).sqrt())
}

/// Evaluates the Fresnel-free GGX lobe times `cos θ_l` for view `v` and light `l` in tangent
/// space (`+Z` normal), returning `(value, pdf)` where `pdf` is that of [`ggx_sample`].
fn ggx_eval(v: DVec3, l: DVec3, alpha: f64) -> (f64, f64) {
    if v.z <= 0.0 {
        return (0.0, 0.0);
    }
    let g2 = if l.z <= 0.0 {
        0.0
    } else {
        1.0 / (1.0 + smith_lambda(alpha, v.z) + smith_lambda(alpha, l.z))
    };
    let h = (v + l).normalize();
    let slope_x = h.x / h.z;
    let slope_y = h.y / h.z;
    let base = 1.0 / (1.0 + (slope_x * slope_x + slope_y * slope_y) / (alpha * alpha));
    let d = base * base / (PI * alpha * alpha * h.z * h.z * h.z * h.z);
    let pdf = (d * h.z / (4.0 * v.dot(h))).abs();
    (d * g2 / (4.0 * v.z), pdf)
}

/// Importance-samples the GGX half-vector distribution and reflects `v` about it.
fn ggx_sample(v: DVec3, alpha: f64, u1: f64, u2: f64) -> DVec3 {
    let phi = TAU * u1;
    let r = alpha * (u2 / (1.0 - u2)).sqrt();
    let n = DVec3::new(r * phi.cos(), r * phi.sin(), 1.0).normalize();
    -v + 2.0 * n * n.dot(v)
}

/// A clamped cosine warped by the matrix `basis * [[m11, 0, m13], [0, m22, 0], [0, 0, 1]]`.
#[derive(Clone, Copy)]
struct Ltc {
    m11: f64,
    m22: f64,
    m13: f64,
    basis: DMat3,
    magnitude: f64,
    fresnel: f64,
    m: DMat3,
    inv_m: DMat3,
    det: f64,
}

impl Ltc {
    fn new(basis: DMat3, m11: f64, m22: f64, m13: f64, magnitude: f64, fresnel: f64) -> Self {
        let mut ltc = Self {
            m11,
            m22,
            m13,
            basis,
            magnitude,
            fresnel,
            m: DMat3::IDENTITY,
            inv_m: DMat3::IDENTITY,
            det: 1.0,
        };
        ltc.update();
        ltc
    }

    fn update(&mut self) {
        let local = DMat3::from_cols(
            DVec3::new(self.m11, 0.0, 0.0),
            DVec3::new(0.0, self.m22, 0.0),
            DVec3::new(self.m13, 0.0, 1.0),
        );
        self.m = self.basis * local;
        self.inv_m = self.m.inverse();
        self.det = self.m.determinant().abs();
    }

    /// Applies fit parameters `[m11, m22, m13]`; an isotropic lobe has one free parameter.
    fn set_params(&mut self, params: [f64; 3], isotropic: bool) {
        let m11 = params[0].max(1e-7);
        let m22 = params[1].max(1e-7);
        if isotropic {
            self.m11 = m11;
            self.m22 = m11;
            self.m13 = 0.0;
        } else {
            self.m11 = m11;
            self.m22 = m22;
            self.m13 = params[2];
        }
        self.update();
    }

    fn eval(&self, l: DVec3) -> f64 {
        let original = (self.inv_m * l).normalize();
        let warped = self.m * original;
        let len = warped.length();
        let jacobian = self.det / (len * len * len);
        self.magnitude * (original.z.max(0.0) / PI) / jacobian
    }

    fn sample(&self, u1: f64, u2: f64) -> DVec3 {
        let theta = u1.sqrt().acos();
        let phi = TAU * u2;
        let cosine = DVec3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        );
        (self.m * cosine).normalize()
    }
}

/// Directional albedo, Fresnel-weighted albedo, and mean direction of the GGX lobe.
fn lobe_averages(v: DVec3, alpha: f64) -> (f64, f64, DVec3) {
    let mut norm = 0.0;
    let mut fresnel = 0.0;
    let mut mean = DVec3::ZERO;
    for j in 0..SAMPLES {
        for i in 0..SAMPLES {
            let u1 = (i as f64 + 0.5) / SAMPLES as f64;
            let u2 = (j as f64 + 0.5) / SAMPLES as f64;
            let l = ggx_sample(v, alpha, u1, u2);
            let (value, pdf) = ggx_eval(v, l, alpha);
            if pdf > 0.0 {
                let weight = value / pdf;
                let h = (v + l).normalize();
                norm += weight;
                fresnel += weight * (1.0 - v.dot(h).max(0.0)).powi(5);
                mean += weight * l;
            }
        }
    }
    let count = (SAMPLES * SAMPLES) as f64;
    // The lobe is symmetric about the plane of incidence.
    mean.y = 0.0;
    (norm / count, fresnel / count, mean.normalize())
}

/// Cubed absolute difference between the warped cosine and GGX, sampled from both with
/// multiple importance sampling.
fn fit_error(ltc: &Ltc, v: DVec3, alpha: f64) -> f64 {
    let mut error = 0.0;
    let mut accumulate = |l: DVec3| {
        let (brdf, pdf_brdf) = ggx_eval(v, l, alpha);
        let warped = ltc.eval(l);
        let pdf_ltc = warped / ltc.magnitude;
        let difference = (brdf - warped).abs();
        let term = difference * difference * difference / (pdf_ltc + pdf_brdf);
        if term.is_finite() {
            error += term;
        }
    };
    for j in 0..SAMPLES {
        for i in 0..SAMPLES {
            let u1 = (i as f64 + 0.5) / SAMPLES as f64;
            let u2 = (j as f64 + 0.5) / SAMPLES as f64;
            accumulate(ltc.sample(u1, u2));
            accumulate(ggx_sample(v, alpha, u1, u2));
        }
    }
    error / (SAMPLES * SAMPLES) as f64
}

/// Downhill simplex minimization of `objective` from `start`, returning the best point found.
fn nelder_mead(
    start: [f64; 3],
    delta: f64,
    tolerance: f64,
    max_iterations: usize,
    mut objective: impl FnMut([f64; 3]) -> f64,
) -> [f64; 3] {
    const DIM: usize = 3;
    let mut objective = move |point: [f64; 3]| {
        let value = objective(point);
        if value.is_finite() { value } else { f64::MAX }
    };
    let mut simplex = [start; DIM + 1];
    for (axis, point) in simplex.iter_mut().skip(1).enumerate() {
        point[axis] += delta;
    }
    let mut values = simplex.map(&mut objective);
    let mut lowest = 0;

    for _ in 0..max_iterations {
        lowest = 0;
        let mut highest = 0;
        let mut next_highest = 0;
        for i in 1..=DIM {
            if values[i] < values[lowest] {
                lowest = i;
            }
            if values[i] > values[highest] {
                next_highest = highest;
                highest = i;
            } else if values[i] > values[next_highest] {
                next_highest = i;
            }
        }
        let (low, high) = (values[lowest].abs(), values[highest].abs());
        if 2.0 * (low - high).abs() < (low + high) * tolerance {
            break;
        }

        let mut centroid = [0.0; DIM];
        for (i, point) in simplex.iter().enumerate() {
            if i != highest {
                for axis in 0..DIM {
                    centroid[axis] += point[axis] / DIM as f64;
                }
            }
        }
        let worst = simplex[highest];
        let along = |scale: f64| {
            let mut point = [0.0; DIM];
            for axis in 0..DIM {
                point[axis] = centroid[axis] + scale * (centroid[axis] - worst[axis]);
            }
            point
        };

        let reflected = along(1.0);
        let reflected_value = objective(reflected);
        if reflected_value < values[next_highest] {
            if reflected_value < values[lowest] {
                let expanded = along(2.0);
                let expanded_value = objective(expanded);
                if expanded_value < reflected_value {
                    simplex[highest] = expanded;
                    values[highest] = expanded_value;
                    continue;
                }
            }
            simplex[highest] = reflected;
            values[highest] = reflected_value;
            continue;
        }

        let contracted = along(-0.5);
        let contracted_value = objective(contracted);
        if contracted_value < values[highest] {
            simplex[highest] = contracted;
            values[highest] = contracted_value;
            continue;
        }

        let best = simplex[lowest];
        for i in 0..=DIM {
            if i != lowest {
                for axis in 0..DIM {
                    simplex[i][axis] = best[axis] + 0.5 * (simplex[i][axis] - best[axis]);
                }
                values[i] = objective(simplex[i]);
            }
        }
    }
    simplex[lowest]
}

/// One fitted table cell.
#[derive(Clone, Copy)]
struct Cell {
    ltc: Ltc,
}

/// GGX `α` of roughness column `column`.
fn column_alpha(column: usize) -> f64 {
    let roughness = column as f64 / (SIZE - 1) as f64;
    (roughness * roughness).max(MIN_ALPHA)
}

/// View direction of angle row `row` (`v = sqrt(1 - cos θ)`).
fn row_view(row: usize) -> DVec3 {
    let x = row as f64 / (SIZE - 1) as f64;
    let theta = (1.0 - x * x).acos().min(MAX_THETA);
    DVec3::new(theta.sin(), 0.0, theta.cos())
}

/// Fits one cell starting from `guess` (`[m11, m22, m13]`).
fn fit_cell(column: usize, row: usize, guess: [f64; 3]) -> Cell {
    let alpha = column_alpha(column);
    let v = row_view(row);
    let (magnitude, fresnel, mean) = lobe_averages(v, alpha);
    let isotropic = row == 0;
    let basis = if isotropic {
        DMat3::IDENTITY
    } else {
        DMat3::from_cols(DVec3::new(mean.z, 0.0, -mean.x), DVec3::Y, mean)
    };
    let mut ltc = Ltc::new(basis, guess[0], guess[1], guess[2], magnitude, fresnel);
    let best = nelder_mead(guess, 0.05, 1e-5, 100, |params| {
        ltc.set_params(params, isotropic);
        fit_error(&ltc, v, alpha)
    });
    ltc.set_params(best, isotropic);
    Cell { ltc }
}

/// Fits roughness column `column` from head-on to grazing, each row seeded by the previous one.
fn fit_column(column: usize, head_on: Cell) -> Vec<Cell> {
    let mut cells = Vec::with_capacity(SIZE);
    cells.push(head_on);
    for row in 1..SIZE {
        let previous = cells[row - 1].ltc;
        cells.push(fit_cell(
            column,
            row,
            [previous.m11, previous.m22, previous.m13],
        ));
    }
    cells
}

/// Fits the whole table, indexed `[column][row]`.
fn fit_table() -> Vec<Vec<Cell>> {
    // Head-on lobes are isotropic and seed each other from rough to smooth.
    let mut head_on: Vec<Option<Cell>> = vec![None; SIZE];
    let mut guess = [1.0, 1.0, 0.0];
    for column in (0..SIZE).rev() {
        let cell = fit_cell(column, 0, guess);
        guess = [cell.ltc.m11, cell.ltc.m22, 0.0];
        head_on[column] = Some(cell);
    }

    // Columns are independent from here on.
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let columns: Vec<(usize, Cell)> = head_on
        .into_iter()
        .enumerate()
        .filter_map(|(column, cell)| cell.map(|cell| (column, cell)))
        .collect();
    let mut table: Vec<Vec<Cell>> = vec![Vec::new(); SIZE];
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|worker| {
                let columns = &columns;
                scope.spawn(move || {
                    columns
                        .iter()
                        .skip(worker)
                        .step_by(workers)
                        .map(|&(column, cell)| (column, fit_column(column, cell)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for handle in handles {
            if let Ok(fitted) = handle.join() {
                for (column, cells) in fitted {
                    table[column] = cells;
                }
            }
        }
    });
    table
}

/// Converts `value` to IEEE-754 binary16 bits, rounding to nearest and saturating at the largest
/// finite half.
fn f32_to_f16(value: f32) -> u16 {
    let clamped = if value.is_nan() {
        0.0
    } else {
        value.clamp(-65504.0, 65504.0)
    };
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let subnormal = (mantissa | 0x0080_0000) >> (1 - exponent);
        return sign | ((subnormal + 0x0000_1000) >> 13) as u16;
    }
    let rounded = ((exponent as u32) << 10) + ((mantissa + 0x0000_1000) >> 13);
    sign | rounded.min(0x7bff) as u16
}

/// Packs the fitted table into the `128 × 64` `Rgba16Float` atlas.
fn pack(table: &[Vec<Cell>]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(SIZE * SIZE * 2 * 4 * 2);
    for row in 0..SIZE {
        for half in 0..2 {
            for column in table {
                let ltc = &column[row].ltc;
                let texel = if half == 0 {
                    // Only the plane-of-incidence terms carry information; drop the rest and
                    // normalize by the centre term so the shader can assume it is one.
                    let mut m = ltc.m;
                    m.x_axis.y = 0.0;
                    m.y_axis.x = 0.0;
                    m.z_axis.y = 0.0;
                    m.y_axis.z = 0.0;
                    let inverse = m.inverse();
                    let scale = 1.0 / inverse.y_axis.y;
                    [
                        inverse.x_axis.x * scale,
                        inverse.x_axis.z * scale,
                        inverse.z_axis.x * scale,
                        inverse.z_axis.z * scale,
                    ]
                } else {
                    [ltc.magnitude, ltc.fresnel, 0.0, 0.0]
                };
                for channel in texel {
                    bytes.extend_from_slice(&f32_to_f16(channel as f32).to_le_bytes());
                }
            }
        }
    }
    bytes
}

fn main() -> ExitCode {
    let mut out = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/area_light/ltc_lut.bin"
    ));
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match (arg.as_str(), args.next()) {
            ("--out", Some(path)) => out = PathBuf::from(path),
            _ => {
                eprintln!("usage: ltc_fit [--out <path>]");
                return ExitCode::FAILURE;
            }
        }
    }

    let started = std::time::Instant::now();
    let table = fit_table();
    if table.iter().any(|column| column.len() != SIZE) {
        eprintln!("ltc_fit: a worker thread failed before finishing its columns");
        return ExitCode::FAILURE;
    }
    let bytes = pack(&table);
    if let Err(error) = std::fs::write(&out, &bytes) {
        eprintln!("ltc_fit: cannot write {}: {error}", out.display());
        return ExitCode::FAILURE;
    }
    println!(
        "wrote {} bytes ({SIZE}x{SIZE} cells) to {} in {:.1}s",
        bytes.len(),
        out.display(),
        started.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}
