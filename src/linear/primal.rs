use super::{Error, Example, Random, c_max, c_min};

type Column = [(usize, f64)];

struct Columns {
    offsets: Vec<usize>,
    values: Vec<(usize, f64)>,
}

impl Columns {
    fn new(examples: &[Example<'_>], count: usize) -> Result<Self, Error> {
        let len = count.checked_add(1).ok_or(Error::TooManyElements)?;
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(len)
            .map_err(|_| Error::TooManyElements)?;
        offsets.resize(len, 0usize);
        for example in examples {
            for feature in example.features {
                // The one-based input index is in 1..=count after validation.
                let len = &mut offsets[feature.slot() + 1];
                *len = len.checked_add(1).ok_or(Error::TooManyElements)?;
            }
        }
        let mut total = 0usize;
        for len in &mut offsets {
            total = total.checked_add(*len).ok_or(Error::TooManyElements)?;
            *len = total;
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(total)
            .map_err(|_| Error::TooManyElements)?;
        values.resize(total, (0, 0.0));

        // Fill backward from each column's end to retain the original row order.
        // Each offset is decremented once per counted entry in its column.
        for (row, example) in examples.iter().enumerate().rev() {
            for feature in example.features.iter().rev() {
                let offset = &mut offsets[feature.slot() + 1];
                *offset -= 1;
                values[*offset] = (row, feature.value.get());
            }
        }
        offsets.copy_within(1.., 0);
        if let Some(last) = offsets.last_mut() {
            *last = total;
        }
        Ok(Self { offsets, values })
    }

    fn get(&self, index: usize) -> &Column {
        // The solver only uses indices within the number of columns, and
        // offsets have one extra entry marking the end of the last column.
        &self.values[self.offsets[index]..self.offsets[index + 1]]
    }

    fn iter(&self) -> impl Iterator<Item = &Column> {
        self.offsets
            .iter()
            .zip(self.offsets.iter().skip(1))
            .map(|(&start, &end)| {
                // Consecutive offsets bound a column in the transposed values.
                &self.values[start..end]
            })
    }
}

pub(super) fn train(
    examples: &[Example<'_>],
    weights: &mut [f64],
    positive: f64,
    negative: f64,
    tolerance: f64,
    logistic: bool,
    random: &mut Random,
) -> Result<(), Error> {
    let costs: Vec<_> = examples
        .iter()
        .map(|example| example.cost(positive, negative))
        .collect();
    let mut columns = Columns::new(examples, weights.len())?;
    if logistic {
        let loss = Logistic::new(&columns, &costs, examples);
        optimize(loss, &columns, weights, &costs, tolerance, random);
    } else {
        let loss = SquaredHinge::new(&mut columns, &costs, examples);
        optimize(loss, &columns, weights, &costs, tolerance, random);
    }
    Ok(())
}

fn optimize(
    mut loss: impl Loss,
    columns: &Columns,
    weights: &mut [f64],
    costs: &[f64],
    tolerance: f64,
    random: &mut Random,
) {
    let mut order: Vec<_> = (0..weights.len()).collect();
    let mut active = order.len();
    let mut old_max = f64::INFINITY;
    let mut initial_max = 0.0;

    // The permutation covers exactly the common indices of columns, weights,
    // and both variants' per-column metadata. The active prefix only shrinks
    // within the current permutation and resets to its full length.
    for iteration in 0..1000 {
        let mut new_max = 0.0;
        random.shuffle(&mut order[..active]);
        let mut at = 0;
        while at < active {
            let j = order[at];
            let column = columns.get(j);
            let weight = weights[j];
            let coordinate = loss.coordinate(j, column, costs);
            let gradient = coordinate.gradient;
            let positive = gradient + 1.0;
            let negative = gradient - 1.0;

            let violation = if weight == 0.0 {
                if positive < 0.0 {
                    -positive
                } else if negative > 0.0 {
                    negative
                } else if positive > old_max / costs.len() as f64
                    && negative < -old_max / costs.len() as f64
                {
                    active -= 1;
                    order.swap(at, active);
                    continue;
                } else {
                    0.0
                }
            } else if weight > 0.0 {
                positive.abs()
            } else {
                negative.abs()
            };
            at += 1;
            new_max = c_max(new_max, violation);

            let hessian = coordinate.hessian;
            let direction = if positive <= hessian * weight {
                -positive / hessian
            } else if negative >= hessian * weight {
                -negative / hessian
            } else {
                -weight
            };
            if direction.abs() < 1.0e-12 {
                continue;
            }

            let (direction, rebuild) =
                loss.line_search(j, column, costs, weight, coordinate, direction);
            weights[j] += direction;
            if rebuild {
                loss.rebuild(columns, weights);
            }
        }
        if iteration == 0 {
            initial_max = new_max;
        }
        if new_max <= tolerance * initial_max {
            if active == order.len() {
                break;
            }
            active = order.len();
            old_max = f64::INFINITY;
            continue;
        }
        old_max = new_max;
    }
}

struct Coordinate {
    gradient: f64,
    hessian: f64,
    logistic_sums: (f64, f64),
}

trait Loss {
    fn coordinate(&self, col: usize, column: &Column, costs: &[f64]) -> Coordinate;

    fn line_search(
        &mut self,
        col: usize,
        column: &Column,
        costs: &[f64],
        weight: f64,
        coordinate: Coordinate,
        direction: f64,
    ) -> (f64, bool);

    fn rebuild(&mut self, columns: &Columns, weights: &[f64]);
}

struct SquaredHinge {
    norms: Vec<f64>,
    margins: Vec<f64>,
}

impl SquaredHinge {
    fn new(columns: &mut Columns, costs: &[f64], examples: &[Example<'_>]) -> Self {
        let norms = columns
            .iter()
            .map(|column| {
                let mut norm = 0.0;
                for &(row, value) in column {
                    // Each row came from enumerating examples, which also determines costs.
                    norm += costs[row] * value * value;
                }
                norm
            })
            .collect();
        for (row, value) in &mut columns.values {
            // Each row came from enumerating examples.
            *value *= if examples[*row].label.get() > 0 {
                1.0
            } else {
                -1.0
            };
        }
        Self {
            norms,
            margins: vec![1.0; examples.len()],
        }
    }
}

impl Loss for SquaredHinge {
    fn coordinate(&self, _col: usize, column: &Column, costs: &[f64]) -> Coordinate {
        let mut gradient = 0.0;
        let mut hessian = 0.0;
        for &(row, value) in column {
            // The costs and margins have one slot per input example.
            if self.margins[row] > 0.0 {
                let weighted = costs[row] * value;
                gradient -= weighted * self.margins[row];
                hessian += weighted * value;
            }
        }
        Coordinate {
            gradient: gradient * 2.0,
            hessian: c_max(hessian * 2.0, 1.0e-12),
            logistic_sums: (0.0, 0.0),
        }
    }

    fn line_search(
        &mut self,
        col: usize,
        column: &Column,
        costs: &[f64],
        weight: f64,
        coordinate: Coordinate,
        mut direction: f64,
    ) -> (f64, bool) {
        let gradient = coordinate.gradient;
        let mut delta = (weight + direction).abs() - weight.abs() + gradient * direction;
        let mut old_direction = 0.0;
        let mut old_loss = 0.0;

        // col is a valid column index, and each entry's row is a valid index
        // in the per-example costs and margins.
        for step in 0..20 {
            let difference = old_direction - direction;
            let condition = (weight + direction).abs() - weight.abs() - 0.01 * delta;
            let approximate =
                self.norms[col] * direction * direction + gradient * direction + condition;
            if approximate <= 0.0 {
                for &(row, value) in column {
                    self.margins[row] += difference * value;
                }
                return (direction, false);
            }

            let mut new_loss = 0.0;
            for &(row, value) in column {
                let margin = &mut self.margins[row];
                if step == 0 && *margin > 0.0 {
                    old_loss += costs[row] * *margin * *margin;
                }
                *margin += difference * value;
                if *margin > 0.0 {
                    new_loss += costs[row] * *margin * *margin;
                }
            }
            if condition + new_loss - old_loss <= 0.0 {
                return (direction, false);
            }
            old_direction = direction;
            direction *= 0.5;
            delta *= 0.5;
        }
        (direction, true)
    }

    fn rebuild(&mut self, columns: &Columns, weights: &[f64]) {
        self.margins.fill(1.0);
        for (&weight, column) in weights.iter().zip(columns.iter()) {
            if weight != 0.0 {
                for &(row, value) in column {
                    // Each row is an index in the per-example margins.
                    self.margins[row] -= weight * value;
                }
            }
        }
    }
}

struct LogisticStats {
    negative_sum: f64,
    positive_sum: f64,
    cost_sum: f64,
    max_value: f64,
}

struct Logistic {
    min_value: f64,
    stats: Vec<LogisticStats>,
    exp_products: Vec<f64>,
    next_exp_products: Vec<f64>,
}

impl Logistic {
    fn new(columns: &Columns, costs: &[f64], examples: &[Example<'_>]) -> Self {
        let mut min_value = 0.0;
        let stats = columns
            .iter()
            .map(|column| {
                let mut ret = LogisticStats {
                    negative_sum: 0.0,
                    positive_sum: 0.0,
                    cost_sum: 0.0,
                    max_value: 0.0,
                };
                for &(row, value) in column {
                    // Each row came from enumerating examples, which also determines costs.
                    min_value = c_min(min_value, value);
                    ret.max_value = c_max(ret.max_value, value);
                    ret.cost_sum += costs[row];
                    if examples[row].label.get() > 0 {
                        ret.positive_sum += costs[row] * value;
                    } else {
                        ret.negative_sum += costs[row] * value;
                    }
                }
                ret
            })
            .collect();
        let max_column = columns.iter().map(|column| column.len()).max().unwrap_or(0);
        Self {
            min_value,
            stats,
            exp_products: vec![1.0; examples.len()],
            next_exp_products: Vec::with_capacity(max_column),
        }
    }
}

impl Loss for Logistic {
    fn coordinate(&self, col: usize, column: &Column, costs: &[f64]) -> Coordinate {
        let mut sum_positive = 0.0;
        let mut sum_negative = 0.0;
        let mut hessian = 0.0;
        for &(row, value) in column {
            // The products and costs have one slot per input example.
            let exp = self.exp_products[row];
            let probability = value / (1.0 + exp);
            let negative = costs[row] * probability;
            let positive = negative * exp;
            sum_negative += negative;
            sum_positive += positive;
            hessian += probability * positive;
        }
        // col addresses one entry in the per-column statistics.
        Coordinate {
            gradient: -sum_negative + self.stats[col].negative_sum,
            hessian,
            logistic_sums: (sum_positive, sum_negative),
        }
    }

    fn line_search(
        &mut self,
        col: usize,
        column: &Column,
        costs: &[f64],
        weight: f64,
        coordinate: Coordinate,
        direction: f64,
    ) -> (f64, bool) {
        // col is valid for column statistics; each entry's row is valid for
        // example costs and exponentiated products.
        let stats = &self.stats[col];
        let (sum_positive, sum_negative) = coordinate.logistic_sums;
        let mut direction = c_min(c_max(direction, -10.0), 10.0);
        let mut delta = (weight + direction).abs() - weight.abs() + coordinate.gradient * direction;
        for _ in 0..20 {
            let mut condition = (weight + direction).abs() - weight.abs() - 0.01 * delta;
            if self.min_value >= 0.0 {
                let exp_product = (direction * stats.max_value).exp();
                let positive = (1.0
                    + sum_positive * (exp_product - 1.0) / stats.max_value / stats.cost_sum)
                    .ln()
                    * stats.cost_sum
                    + condition
                    - direction * stats.positive_sum;
                let negative = (1.0
                    + sum_negative * (1.0 / exp_product - 1.0) / stats.max_value / stats.cost_sum)
                    .ln()
                    * stats.cost_sum
                    + condition
                    + direction * stats.negative_sum;
                if c_min(positive, negative) <= 0.0 {
                    for &(row, value) in column {
                        self.exp_products[row] *= (direction * value).exp();
                    }
                    return (direction, false);
                }
            }

            condition += direction * stats.negative_sum;
            self.next_exp_products.clear();
            for &(row, value) in column {
                let exp_step = (direction * value).exp();
                let exp_product = self.exp_products[row] * exp_step;
                self.next_exp_products.push(exp_product);
                condition += costs[row] * ((1.0 + exp_product) / (exp_step + exp_product)).ln();
            }
            if condition <= 0.0 {
                for (&(row, _), &value) in column.iter().zip(&self.next_exp_products) {
                    self.exp_products[row] = value;
                }
                return (direction, false);
            }
            direction *= 0.5;
            delta *= 0.5;
        }
        (direction, true)
    }

    fn rebuild(&mut self, columns: &Columns, weights: &[f64]) {
        self.exp_products.fill(0.0);
        for (&weight, column) in weights.iter().zip(columns.iter()) {
            if weight != 0.0 {
                for &(row, value) in column {
                    // Each row is an index in the per-example products.
                    self.exp_products[row] += weight * value;
                }
            }
        }
        for value in &mut self.exp_products {
            *value = value.exp();
        }
    }
}
