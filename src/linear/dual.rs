use super::{Error, Example, Random, add_sparse, allocate_weights, c_max, c_min, sparse_dot};

use std::cmp::Ordering;

pub(super) fn support_vector(
    examples: &[Example<'_>],
    weights: &mut [f64],
    positive: f64,
    negative: f64,
    tolerance: f64,
    hinge: bool,
    random: &mut Random,
) {
    let mut coordinates: Vec<_> = examples
        .iter()
        .map(|&example| {
            let cost = example.cost(positive, negative);
            let (diagonal, upper_bound) = if hinge {
                (0.0, cost)
            } else {
                (0.5 / cost, f64::INFINITY)
            };
            let norm = example.features.iter().fold(diagonal, |sum, feature| {
                sum + feature.value.get() * feature.value.get()
            });
            (0.0, diagonal, upper_bound, norm)
        })
        .collect();
    let mut order: Vec<_> = (0..examples.len()).collect();
    let mut active = order.len();
    let mut old_max = f64::INFINITY;
    let mut old_min = f64::NEG_INFINITY;

    // Order permutes the common indices of examples and coordinates. The active
    // length only shrinks within the current prefix or resets to order.len().
    for _ in 0..1000 {
        let mut new_max = f64::NEG_INFINITY;
        let mut new_min = f64::INFINITY;
        random.shuffle(&mut order[..active]);

        let mut at = 0;
        while at < active {
            let idx = order[at];
            let example = examples[idx];
            let label = if example.label.get() > 0 { 1.0 } else { -1.0 };
            let (alpha, diagonal, upper_bound, norm) = &mut coordinates[idx];

            let mut gradient = sparse_dot(example.features, weights) * label - 1.0;
            gradient += *alpha * *diagonal;

            let projected = if *alpha == 0.0 {
                if gradient > old_max {
                    active -= 1;
                    order.swap(at, active);
                    continue;
                }
                if gradient < 0.0 { gradient } else { 0.0 }
            } else if *alpha == *upper_bound {
                if gradient < old_min {
                    active -= 1;
                    order.swap(at, active);
                    continue;
                }
                if gradient > 0.0 { gradient } else { 0.0 }
            } else {
                gradient
            };

            new_max = c_max(new_max, projected);
            new_min = c_min(new_min, projected);
            if projected.abs() > 1.0e-12 {
                let old_alpha = *alpha;
                *alpha = c_min(c_max(old_alpha - gradient / *norm, 0.0), *upper_bound);
                add_sparse(weights, (*alpha - old_alpha) * label, example.features);
            }
            at += 1;
        }

        if new_max - new_min <= tolerance {
            if active == order.len() {
                break;
            }
            active = order.len();
            old_max = f64::INFINITY;
            old_min = f64::NEG_INFINITY;
            continue;
        }
        old_max = if new_max <= 0.0 {
            f64::INFINITY
        } else {
            new_max
        };
        old_min = if new_min >= 0.0 {
            f64::NEG_INFINITY
        } else {
            new_min
        };
    }
}

pub(super) fn logistic(
    examples: &[Example<'_>],
    weights: &mut [f64],
    positive: f64,
    negative: f64,
    tolerance: f64,
    random: &mut Random,
) {
    let mut coordinates: Vec<_> = examples
        .iter()
        .map(|&example| {
            let cost = example.cost(positive, negative);
            let label = if example.label.get() > 0 { 1.0 } else { -1.0 };
            let alpha = c_min(0.001 * cost, 1.0e-8);
            let mut norm = 0.0;
            for feature in example.features {
                norm += feature.value.get() * feature.value.get();
                // Training validates every one-based feature index against weights.len().
                weights[feature.slot()] += label * alpha * feature.value.get();
            }
            (label, norm, cost, [alpha, cost - alpha])
        })
        .collect();
    let mut order: Vec<_> = (0..examples.len()).collect();
    let mut inner_tolerance = 1.0e-2;
    let minimum_tolerance = c_min(1.0e-8, tolerance);

    for _ in 0..1000 {
        random.shuffle(&mut order);
        let mut iterations = 0usize;
        let mut largest_gradient = 0.0;
        for &i in &order {
            // Order permutes the common indices of examples and coordinates.
            let example = examples[i];
            let (label, norm, cost, alpha) = &mut coordinates[i];
            let (label, norm, cost) = (*label, *norm, *cost);
            let linear = sparse_dot(example.features, weights) * label;
            let [first, second] = *alpha;
            let (old_alpha, sign) = if 0.5 * norm * (second - first) + linear < 0.0 {
                (second, -1.0)
            } else {
                (first, 1.0)
            };
            let mut value = old_alpha;
            if cost - value < 0.5 * cost {
                value *= 0.1;
            }
            let derivative = |value: f64| {
                norm * (value - old_alpha) + sign * linear + (value / (cost - value)).ln()
            };
            let mut gradient = derivative(value);
            largest_gradient = c_max(largest_gradient, gradient.abs());

            let mut inner_iterations = 0;
            while inner_iterations <= 100 {
                if gradient.abs() < inner_tolerance {
                    break;
                }
                let hessian = norm + cost / (cost - value) / value;
                let next_value = value - gradient / hessian;
                if next_value <= 0.0 {
                    value *= 0.1;
                } else {
                    value = next_value;
                }
                gradient = derivative(value);
                inner_iterations += 1;
            }
            iterations = iterations.saturating_add(inner_iterations);

            if inner_iterations > 0 {
                *alpha = if sign < 0.0 {
                    [cost - value, value]
                } else {
                    [value, cost - value]
                };
                add_sparse(
                    weights,
                    sign * (value - old_alpha) * label,
                    example.features,
                );
            }
        }
        if largest_gradient < tolerance {
            break;
        }
        if iterations < examples.len() / 10 {
            inner_tolerance = c_max(minimum_tolerance, 0.1 * inner_tolerance);
        }
    }
}

struct ClassState {
    active: usize,
    label: usize,
    norm: f64,
}

pub(super) fn crammer_singer(
    examples: &[Example<'_>],
    weights: &mut [f64],
    costs: &[f64],
    tolerance: f64,
    random: &mut Random,
) -> Result<(), Error> {
    let classes = costs.len();
    let len = examples.len();
    let coordinate_count = len.checked_mul(classes).ok_or(Error::TooManyElements)?;
    let mut alpha = allocate_weights(coordinate_count)?;
    let mut order: Vec<_> = (0..len).collect();
    let mut class_order = Vec::new();
    class_order
        .try_reserve_exact(coordinate_count)
        .map_err(|_| Error::TooManyElements)?;
    let mut states = Vec::with_capacity(len);
    for example in examples {
        class_order.extend(0..classes);
        states.push(ClassState {
            active: classes,
            label: example.label.get() as usize,
            norm: example
                .features
                .iter()
                .map(|f| f.value.get() * f.value.get())
                .sum(),
        });
    }
    let mut gradients = vec![0.0; classes];
    let mut offsets = vec![0.0; classes];
    let mut ordered = vec![0.0; classes];
    let mut differences = Vec::with_capacity(classes);
    let mut active = len;
    let mut threshold = c_max(10.0 * tolerance, 1.0);
    let mut started_full = true;

    // The sample permutation and active prefix retain indices below len.
    // Each sample has classes entries in alpha and class_order. Every label
    // was assigned by enumerating the classes, whose count matches costs.len().
    for _ in 0..100_000 {
        let mut stopping = f64::NEG_INFINITY;
        random.shuffle(&mut order[..active]);
        let mut at = 0;
        while at < active {
            let i = order[at];
            let state = &mut states[i];
            let example = examples[i];
            if state.norm <= 0.0 || state.norm.is_nan() {
                at += 1;
                continue;
            }
            let alpha = &mut alpha[i * classes..(i + 1) * classes];
            let class_order = &mut class_order[i * classes..(i + 1) * classes];
            let cost = costs[example.label.get() as usize];

            let active_classes = &mut gradients[..state.active];
            active_classes.fill(1.0);
            if let Some(value) = active_classes.get_mut(state.label) {
                *value = 0.0;
            }
            for feature in example.features {
                // The validated feature slots address complete rows of the weight matrix.
                let start = feature.slot() * classes;
                let row = &weights[start..start + classes];
                for (gradient, &class) in active_classes.iter_mut().zip(class_order.iter()) {
                    *gradient += row[class] * feature.value.get();
                }
            }

            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for (&gradient, &class) in active_classes.iter().zip(class_order.iter()) {
                if alpha[class] < 0.0 && gradient < min {
                    min = gradient;
                }
                if gradient > max {
                    max = gradient;
                }
            }
            if let Some(&gradient) = active_classes.get(state.label)
                && alpha[example.label.get() as usize] < cost
                && gradient < min
            {
                min = gradient;
            }

            // Shrinking only removes entries from the active prefix. Class indices in
            // class_order are permuted alongside gradients, so they remain below classes.
            let mut m = 0;
            while m < state.active {
                let shrinks = |m: usize| {
                    let upper = if m == state.label { cost } else { 0.0 };
                    alpha[class_order[m]] == upper && gradients[m] < min
                };
                if shrinks(m) {
                    state.active -= 1;
                    while state.active > m {
                        if !shrinks(state.active) {
                            class_order.swap(m, state.active);
                            gradients.swap(m, state.active);
                            if state.label == state.active {
                                state.label = m;
                            } else if state.label == m {
                                state.label = state.active;
                            }
                            break;
                        }
                        state.active -= 1;
                    }
                }
                m += 1;
            }
            if state.active <= 1 {
                active -= 1;
                order.swap(at, active);
                continue;
            }
            at += 1;
            if max - min <= 1.0e-12 {
                continue;
            }
            stopping = c_max(max - min, stopping);

            let offsets = &mut offsets[..state.active];
            for ((offset, &gradient), &class) in
                offsets.iter_mut().zip(&gradients).zip(class_order.iter())
            {
                *offset = gradient - state.norm * alpha[class];
            }
            let ordered = &mut ordered[..state.active];
            ordered.copy_from_slice(offsets);
            if let Some(value) = ordered.get_mut(state.label) {
                *value += state.norm * cost;
            }
            ordered.sort_unstable_by(|lhs, rhs| {
                rhs.partial_cmp(lhs)
                    .unwrap_or_else(|| lhs.is_nan().cmp(&rhs.is_nan()))
            });

            // state.active is above one, so there is a first sorted value.
            let mut beta = ordered[0] - state.norm * cost;
            let mut count = 1;
            for (m, &value) in ordered.iter().enumerate().skip(1) {
                if beta.partial_cmp(&(m as f64 * value)) != Some(Ordering::Less) {
                    break;
                }
                beta += value;
                count += 1;
            }
            beta /= f64::from(count);

            differences.clear();
            for (m, (&offset, &class)) in offsets.iter().zip(class_order.iter()).enumerate() {
                let upper = if m == state.label { cost } else { 0.0 };
                let next = c_min(upper, (beta - offset) / state.norm);
                let difference = next - alpha[class];
                alpha[class] = next;
                if difference.abs() >= 1.0e-12 {
                    differences.push((class, difference));
                }
            }
            for feature in example.features {
                let start = feature.slot() * classes;
                let row = &mut weights[start..start + classes];
                for &(class, difference) in &differences {
                    row[class] += difference * feature.value.get();
                }
            }
        }

        if stopping < threshold {
            if stopping < tolerance && started_full {
                break;
            }
            active = len;
            for state in &mut states {
                state.active = classes;
            }
            threshold = c_max(threshold / 2.0, tolerance);
            started_full = true;
        } else {
            started_full = false;
        }
    }
    Ok(())
}
