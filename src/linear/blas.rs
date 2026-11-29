pub(super) fn axpy(scale: f64, src: &[f64], dst: &mut [f64]) {
    if scale != 0.0 {
        for (dst, src) in dst.iter_mut().zip(src) {
            *dst += scale * src;
        }
    }
}

pub(super) fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    let mut sum = 0.0;
    // Match the grouping of additions in the bundled unit-stride DDOT.
    let (lhs, lhs_tail) = lhs.as_chunks::<5>();
    let (rhs, rhs_tail) = rhs.as_chunks::<5>();
    for ([a, b, c, d, e], [f, g, h, i, j]) in lhs.iter().zip(rhs) {
        sum += a * f + b * g + c * h + d * i + e * j;
    }
    for (lhs, rhs) in lhs_tail.iter().zip(rhs_tail) {
        sum += lhs * rhs;
    }
    sum
}

pub(super) fn norm(values: &[f64]) -> f64 {
    match values {
        [] => 0.0,
        [value] => value.abs(),
        values => {
            let mut scale = 0.0;
            let mut sum = 1.0;
            for &value in values.iter().rev() {
                if value == 0.0 {
                    continue;
                }
                let magnitude = value.abs();
                if scale < magnitude {
                    let ratio = scale / magnitude;
                    sum = sum * (ratio * ratio) + 1.0;
                    scale = magnitude;
                } else {
                    let ratio = magnitude / scale;
                    sum += ratio * ratio;
                }
            }
            scale * sum.sqrt()
        }
    }
}

#[allow(clippy::assign_op_pattern)] // Retain DSCAL's operand order.
pub(super) fn scale(factor: f64, values: &mut [f64]) {
    for value in values {
        *value = factor * *value;
    }
}
