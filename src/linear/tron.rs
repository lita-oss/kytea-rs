use super::blas::{axpy, dot, norm, scale};
use super::{
    Error, Example, add_sparse, allocate_weights, c_max, c_min, format_to_buffer, sparse_dot,
};

use std::fmt;

pub(super) fn train<const LOGISTIC: bool>(
    examples: &[Example<'_>],
    weights: &mut [f64],
    positive: f64,
    negative: f64,
    tolerance: f64,
    report: &mut impl FnMut(fmt::Arguments<'_>),
) -> Result<(), Error> {
    if weights.is_empty() {
        return Ok(());
    }
    let mut objective = Objective::<LOGISTIC> {
        examples,
        positive,
        negative,
        rows: vec![Sample::default(); examples.len()],
    };
    let count = weights.len().checked_mul(6).ok_or(Error::TooManyElements)?;
    let mut work = allocate_weights(count)?;
    let mut parts = work.chunks_exact_mut(weights.len());
    let (
        Some(step),
        Some(residual),
        Some(next),
        Some(gradient),
        Some(direction),
        Some(hessian_direction),
    ) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    )
    else {
        return Err(Error::TooManyElements);
    };
    let mut search = Search {
        step,
        residual,
        direction,
        hessian_direction,
    };

    let mut value = objective.value(weights);
    objective.gradient(weights, gradient);
    let mut radius = norm(gradient);
    let initial_norm = radius;
    let mut gradient_norm = initial_norm;
    if gradient_norm <= tolerance * initial_norm {
        return Ok(());
    }

    let mut iteration = 1u32;
    while iteration <= 1000 {
        let cg_iterations = search.solve(&objective, radius, gradient, report);
        // next was allocated with exactly the weight count.
        next.copy_from_slice(weights);
        axpy(1.0, search.step, next);

        let gradient_step = dot(gradient, search.step);
        let predicted = -0.5 * (gradient_step - dot(search.step, search.residual));
        let next_value = objective.value(next);
        let actual = value - next_value;
        let step_norm = norm(search.step);
        if iteration == 1 {
            radius = c_min(radius, step_norm);
        }

        let alpha = if next_value - value - gradient_step <= 0.0 {
            4.0
        } else {
            c_max(
                0.25,
                -0.5 * (gradient_step / (next_value - value - gradient_step)),
            )
        };
        radius = if actual < 1.0e-4 * predicted {
            c_min(c_max(alpha, 0.25) * step_norm, 0.5 * radius)
        } else if actual < 0.25 * predicted {
            c_max(0.25 * radius, c_min(alpha * step_norm, 0.5 * radius))
        } else if actual < 0.75 * predicted {
            c_max(0.25 * radius, c_min(alpha * step_norm, 4.0 * radius))
        } else {
            c_max(radius, c_min(alpha * step_norm, 4.0 * radius))
        };

        report(format_args!(
            "iter {iteration:2} act {} pre {} delta {} f {} |g| {} CG {cg_iterations:3}\n",
            Scientific(actual),
            Scientific(predicted),
            Scientific(radius),
            Scientific(value),
            Scientific(gradient_norm),
        ));

        if actual > 1.0e-4 * predicted {
            iteration += 1;
            weights.copy_from_slice(next);
            value = next_value;
            objective.gradient(weights, gradient);
            gradient_norm = norm(gradient);
            if gradient_norm <= tolerance * initial_norm {
                break;
            }
        }
        if value < -1.0e32 {
            report(format_args!("warning: f < -1.0e+32\n"));
            break;
        }
        if actual.abs() <= 0.0 && predicted <= 0.0 {
            report(format_args!("warning: actred and prered <= 0\n"));
            break;
        }
        if actual.abs() <= 1.0e-12 * value.abs() && predicted.abs() <= 1.0e-12 * value.abs() {
            report(format_args!("warning: actred and prered too small\n"));
            break;
        }
    }
    Ok(())
}

struct Scientific(f64);

impl fmt::Display for Scientific {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.0.is_finite() {
            let value = if self.0.is_nan() { "nan" } else { "inf" };
            if self.0.is_sign_negative() {
                return write!(f, " -{value}");
            }
            return write!(f, "  {value}");
        }
        let mut buf = [0; 32];
        let value = format_to_buffer(&mut buf, format_args!("{:.3e}", self.0))?;
        let (mantissa, exponent) = value.split_once('e').ok_or(fmt::Error)?;
        let exponent: i32 = exponent.parse().map_err(|_| fmt::Error)?;
        write!(f, "{mantissa}e{exponent:+03}")
    }
}

struct Search<'a> {
    step: &'a mut [f64],
    residual: &'a mut [f64],
    direction: &'a mut [f64],
    hessian_direction: &'a mut [f64],
}

impl Search<'_> {
    fn solve<const LOGISTIC: bool>(
        &mut self,
        objective: &Objective<'_, LOGISTIC>,
        radius: f64,
        gradient: &[f64],
        report: &mut impl FnMut(fmt::Arguments<'_>),
    ) -> u32 {
        let Self {
            step,
            residual,
            direction,
            hessian_direction,
        } = self;
        step.fill(0.0);
        for ((r, d), g) in residual.iter_mut().zip(direction.iter_mut()).zip(gradient) {
            *r = -g;
            *d = *r;
        }
        let tolerance = 0.1 * norm(gradient);
        let mut iterations: u32 = 0;
        let mut squared_residual = dot(residual, residual);

        while norm(residual) > tolerance {
            iterations = iterations.saturating_add(1);
            objective.hessian(direction, hessian_direction);

            let alpha = squared_residual / dot(direction, hessian_direction);
            axpy(alpha, direction, step);
            if norm(step) > radius {
                report(format_args!("cg reaches trust region boundary\n"));
                axpy(-alpha, direction, step);
                let product = dot(step, direction);
                let squared_step = dot(step, step);
                let squared_direction = dot(direction, direction);
                let remaining = radius * radius - squared_step;
                let root = (product * product + squared_direction * remaining).sqrt();
                let alpha = if product >= 0.0 {
                    remaining / (product + root)
                } else {
                    (root - product) / squared_direction
                };
                axpy(alpha, direction, step);
                axpy(-alpha, hessian_direction, residual);
                break;
            }

            axpy(-alpha, hessian_direction, residual);
            let next_squared_residual = dot(residual, residual);
            scale(next_squared_residual / squared_residual, direction);
            axpy(1.0, residual, direction);
            squared_residual = next_squared_residual;
        }
        iterations
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    margin: f64,
    curvature: f64,
}

struct Objective<'a, const LOGISTIC: bool> {
    examples: &'a [Example<'a>],
    positive: f64,
    negative: f64,
    rows: Vec<Sample>,
}

impl<const LOGISTIC: bool> Objective<'_, LOGISTIC> {
    fn value(&mut self, weights: &[f64]) -> f64 {
        let mut value = 0.0;
        for (example, row) in self.examples.iter().zip(&mut self.rows) {
            let cost = example.cost(self.positive, self.negative);
            let product = sparse_dot(example.features, weights);
            let signed = f64::from(example.label.get()) * product;
            row.margin = if LOGISTIC { product } else { signed };
            if LOGISTIC {
                if signed >= 0.0 {
                    value += cost * (1.0 + (-signed).exp()).ln();
                } else {
                    value += cost * (-signed + (1.0 + signed.exp()).ln());
                }
            } else {
                let error = 1.0 - signed;
                if error > 0.0 {
                    value += cost * error * error;
                }
            }
        }
        value *= 2.0;
        for weight in weights {
            value += weight * weight;
        }
        value / 2.0
    }

    fn gradient(&mut self, weights: &[f64], gradient: &mut [f64]) {
        gradient.fill(0.0);
        let factor = if LOGISTIC { 1.0 } else { 2.0 };
        for (example, row) in self.examples.iter().zip(&mut self.rows) {
            let cost = example.cost(self.positive, self.negative);
            let label = f64::from(example.label.get());
            if LOGISTIC {
                let probability = 1.0 / (1.0 + (-label * row.margin).exp());
                row.curvature = cost * (probability * (1.0 - probability));
                add_sparse(
                    gradient,
                    cost * (probability - 1.0) * label,
                    example.features,
                );
            } else if row.margin < 1.0 {
                row.curvature = cost;
                add_sparse(
                    gradient,
                    cost * label * (row.margin - 1.0),
                    example.features,
                );
            } else {
                row.curvature = 0.0;
            }
        }
        for (gradient, weight) in gradient.iter_mut().zip(weights) {
            *gradient = weight + factor * *gradient;
        }
    }

    fn hessian(&self, direction: &[f64], output: &mut [f64]) {
        output.fill(0.0);
        let factor = if LOGISTIC { 1.0 } else { 2.0 };
        for (example, row) in self.examples.iter().zip(&self.rows) {
            if LOGISTIC || row.curvature != 0.0 {
                let value = row.curvature * sparse_dot(example.features, direction);
                add_sparse(output, value, example.features);
            }
        }
        for (output, direction) in output.iter_mut().zip(direction) {
            *output = direction + factor * *output;
        }
    }
}
