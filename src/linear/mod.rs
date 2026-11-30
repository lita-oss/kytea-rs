//! Sparse linear models using KyTea's bundled LIBLINEAR algorithms.

#[cfg(feature = "train")]
mod blas;
#[cfg(feature = "train")]
mod dual;
mod model_io;
#[cfg(feature = "train")]
mod primal;
#[cfg(feature = "train")]
mod tron;

mod types;
pub use types::{
    Bias, ClassWeight, Coefficient, Cost, DecisionValue, FeatureCount, FeatureIndex, FeatureValue,
    FoldCount, Probability, RandomSeed, RandomValue, Solver, Tolerance,
};

use crate::ClassLabel;

use std::fmt;
#[cfg(feature = "train")]
use std::io;
use std::io::{Cursor, Write as _};
use std::num::NonZeroUsize;
use std::str;

pub const L2_LOGISTIC: Solver = Solver::new(0);
pub const DUAL_L2_SQUARED_HINGE: Solver = Solver::new(1);
pub const L2_SQUARED_HINGE: Solver = Solver::new(2);
pub const DUAL_L2_HINGE: Solver = Solver::new(3);
pub const CRAMMER_SINGER: Solver = Solver::new(4);
pub const L1_SQUARED_HINGE: Solver = Solver::new(5);
pub const L1_LOGISTIC: Solver = Solver::new(6);
pub const DUAL_L2_LOGISTIC: Solver = Solver::new(7);

#[derive(Clone, Copy, Debug)]
pub struct Feature {
    /// One-based feature index.
    pub index: FeatureIndex,
    pub value: FeatureValue,
}

#[cfg(any(feature = "train", feature = "predict"))]
impl Feature {
    fn slot(self) -> usize {
        (self.index.get() as usize).wrapping_sub(1)
    }
}

#[cfg(feature = "train")]
#[derive(Debug)]
pub struct Problem<'a, Row = Vec<Feature>> {
    /// Includes the last, appended bias feature when the bias is nonnegative.
    pub feature_count: FeatureCount,
    pub labels: &'a [ClassLabel],
    pub examples: &'a [Row],
    pub bias: Bias,
}

#[cfg(feature = "train")]
impl<Row> Copy for Problem<'_, Row> {}

#[cfg(feature = "train")]
impl<Row> Clone for Problem<'_, Row> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "train")]
#[derive(Clone, Copy, Debug)]
pub struct Parameters<'a> {
    pub solver: Solver,
    pub tolerance: Tolerance,
    pub cost: Cost,
    pub class_weights: &'a [(ClassLabel, ClassWeight)],
}

#[derive(Clone, Debug)]
pub struct Model {
    pub labels: Vec<ClassLabel>,
    pub weights: Vec<Coefficient>,
    pub feature_count: FeatureCount,
    pub bias: Bias,
    pub solver: Solver,
}

#[cfg(feature = "train")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidTolerance,
    InvalidCost,
    InvalidSolver,
    EmptyProblem,
    MismatchedProblem,
    InvalidFeatureCount,
    InvalidFeature(FeatureIndex),
    TooManyElements,
    InvalidFoldCount,
}

#[cfg(feature = "train")]
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidTolerance => f.write_str("solver tolerance must be finite and positive"),
            Self::InvalidCost => f.write_str("solver cost must be finite and positive"),
            Self::InvalidSolver => f.write_str("unknown solver type"),
            Self::EmptyProblem => f.write_str("training problem is empty"),
            Self::MismatchedProblem => f.write_str("examples and labels have different lengths"),
            Self::InvalidFeatureCount => f.write_str("invalid feature count"),
            Self::InvalidFeature(index) => {
                write!(f, "invalid one-based feature index {}", index.get())
            }
            Self::TooManyElements => f.write_str("linear problem exceeds its element limit"),
            Self::InvalidFoldCount => f.write_str("cross-validation requires at least two folds"),
        }
    }
}

#[cfg(feature = "train")]
impl std::error::Error for Error {}

/// Supplies the GNU C Library's additive random sequence for upstream training.
#[cfg(feature = "train")]
#[derive(Clone, Debug)]
pub struct Random {
    state: [u32; 31],
    next: usize,
}

#[cfg(feature = "train")]
impl Default for Random {
    fn default() -> Self {
        Self::new(RandomSeed::new(1))
    }
}

#[cfg(feature = "train")]
impl Random {
    pub fn new(seed: RandomSeed) -> Self {
        let seed = seed.get();
        let seed = if seed == 0 { 1 } else { seed };
        let mut word = i64::from(seed as i32);
        let mut state = [seed; 31];

        // The initial word fits i32. Each step reduces it modulo 127773
        // before multiplying, and both products and their difference fit i64.
        for slot in state.iter_mut().skip(1) {
            word = 16_807 * (word % 127_773) - 2_836 * (word / 127_773);
            if word < 0 {
                word += 2_147_483_647;
            }
            *slot = word as u32;
        }

        let mut ret = Self { state, next: 3 };
        for _ in 0..310 {
            ret.generate();
        }
        ret
    }

    pub fn generate(&mut self) -> RandomValue {
        // next is initialized to 3 and always reduced modulo the array length.
        let addend = (self.next + self.state.len() - 3) % self.state.len();
        let value = self.state[self.next].wrapping_add(self.state[addend]);
        self.state[self.next] = value;
        self.next = (self.next + 1) % self.state.len();
        RandomValue::new(value >> 1)
    }

    fn shuffle(&mut self, values: &mut [usize]) {
        for i in 0..values.len() {
            // i is below the length, and the remainder is below the remaining length.
            let j = i + self.generate().get() as usize % (values.len() - i);
            values.swap(i, j);
        }
    }
}

#[cfg(feature = "train")]
fn print_training_output(args: fmt::Arguments<'_>) {
    let mut stdout = io::stdout().lock();
    let _ = stdout.write_fmt(args).and_then(|()| stdout.flush());
}

fn format_to_buffer<'a>(
    buf: &'a mut [u8],
    args: fmt::Arguments<'_>,
) -> Result<&'a str, fmt::Error> {
    let len = {
        let mut cursor = Cursor::new(&mut *buf);
        cursor.write_fmt(args).map_err(|_| fmt::Error)?;
        cursor.position() as usize
    };
    let written = buf.get(..len).ok_or(fmt::Error)?;
    str::from_utf8(written).map_err(|_| fmt::Error)
}

#[cfg(feature = "train")]
#[derive(Clone, Copy)]
struct Example<'a> {
    label: ClassLabel,
    features: &'a [Feature],
}

#[cfg(feature = "train")]
impl Example<'_> {
    fn cost(self, positive: f64, negative: f64) -> f64 {
        if self.label.get() > 0 {
            positive
        } else {
            negative
        }
    }
}

#[cfg(feature = "train")]
fn c_min(lhs: f64, rhs: f64) -> f64 {
    if lhs < rhs { lhs } else { rhs }
}

#[cfg(feature = "train")]
fn c_max(lhs: f64, rhs: f64) -> f64 {
    if lhs > rhs { lhs } else { rhs }
}

#[cfg(feature = "train")]
fn sparse_dot(features: &[Feature], weights: &[f64]) -> f64 {
    features.iter().fold(0.0, |sum, feature| {
        // Training validates every one-based feature index against the weight count.
        sum + weights[feature.slot()] * feature.value.get()
    })
}

#[cfg(feature = "train")]
fn add_sparse(weights: &mut [f64], scale: f64, features: &[Feature]) {
    for feature in features {
        // Training validates every one-based feature index against the weight count.
        weights[feature.slot()] += scale * feature.value.get();
    }
}

#[cfg(feature = "train")]
pub fn check_parameters(parameters: &Parameters<'_>) -> Result<(), Error> {
    let tolerance = parameters.tolerance.get();
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(Error::InvalidTolerance);
    }
    let cost = parameters.cost.get();
    if !cost.is_finite() || cost <= 0.0 {
        return Err(Error::InvalidCost);
    }
    if !(L2_LOGISTIC..=DUAL_L2_LOGISTIC).contains(&parameters.solver) {
        return Err(Error::InvalidSolver);
    }
    Ok(())
}

#[cfg(feature = "train")]
fn validate_problem(problem: &Problem<'_, impl AsRef<[Feature]>>) -> Result<usize, Error> {
    if problem.examples.len() != problem.labels.len() {
        return Err(Error::MismatchedProblem);
    }
    if problem.labels.is_empty() {
        return Err(Error::EmptyProblem);
    }
    u32::try_from(problem.labels.len()).map_err(|_| Error::TooManyElements)?;
    let feature_count =
        usize::try_from(problem.feature_count.get()).map_err(|_| Error::InvalidFeatureCount)?;
    if problem.bias.get() >= 0.0 && feature_count == 0 {
        return Err(Error::InvalidFeatureCount);
    }
    for feature in problem.examples.iter().flat_map(AsRef::as_ref) {
        if feature.index.get() == 0 || feature.index.get() > problem.feature_count.get() {
            return Err(Error::InvalidFeature(feature.index));
        }
    }
    Ok(feature_count)
}

#[cfg(feature = "train")]
pub fn train(
    problem: &Problem<'_, impl AsRef<[Feature]>>,
    parameters: &Parameters<'_>,
    random: &mut Random,
) -> Result<Model, Error> {
    train_with_diagnostics(problem, parameters, random, print_training_output)
}

/// Trains a model and delivers solver messages as borrowed formatting arguments.
#[cfg(feature = "train")]
pub fn train_with_diagnostics(
    problem: &Problem<'_, impl AsRef<[Feature]>>,
    parameters: &Parameters<'_>,
    random: &mut Random,
    mut report: impl FnMut(fmt::Arguments<'_>),
) -> Result<Model, Error> {
    check_parameters(parameters)?;
    let feature_count = validate_problem(problem)?;
    let examples = problem
        .labels
        .iter()
        .copied()
        .zip(problem.examples)
        .map(|(label, features)| Example {
            label,
            features: features.as_ref(),
        });

    train_examples(
        examples,
        feature_count,
        problem.bias,
        parameters,
        random,
        &mut report,
    )
}

#[cfg(feature = "train")]
fn train_examples<'a>(
    examples: impl Iterator<Item = Example<'a>> + Clone,
    feature_count: usize,
    bias: Bias,
    parameters: &Parameters<'_>,
    random: &mut Random,
    report: &mut impl FnMut(fmt::Arguments<'_>),
) -> Result<Model, Error> {
    let mut labels = Vec::new();
    let mut groups = Vec::<(usize, usize)>::new();
    for example in examples.clone() {
        if let Some(group) = labels.iter().position(|label| *label == example.label) {
            // Both vectors grow together, and each group counts a subset of
            // the input rows whose total count fits u32.
            groups[group].0 += 1;
        } else {
            labels.push(example.label);
            groups.push((1, 0));
        }
    }
    let class_count = NonZeroUsize::new(labels.len()).ok_or(Error::EmptyProblem)?;

    let mut costs = vec![parameters.cost.get(); labels.len()];
    for &(label, weight) in parameters.class_weights {
        if let Some(cost) = labels
            .iter()
            .zip(&mut costs)
            .find_map(|(candidate, cost)| (*candidate == label).then_some(cost))
        {
            *cost *= weight.get();
        } else {
            let _ = writeln!(
                io::stderr().lock(),
                "WARNING: class label {label} specified in weight is not found"
            );
        }
    }

    let solver = parameters.solver;
    let weight_count = feature_count
        .checked_mul(weight_columns(class_count, solver).get())
        .ok_or(Error::TooManyElements)?;
    let mut weights = allocate_weights(weight_count)?;
    let mut row_count = 0;
    for (count, next) in &mut groups {
        *next = row_count;
        // Disjoint group counts sum to the validated number of input rows.
        row_count += *count;
    }
    let mut grouped = vec![
        Example {
            label: ClassLabel::default(),
            features: &[]
        };
        row_count
    ];
    for example in examples {
        let class = labels
            .iter()
            .position(|label| *label == example.label)
            .ok_or(Error::MismatchedProblem)?;
        // The first pass reserves one slot in this group for each example.
        let (_, next) = &mut groups[class];
        let label = if solver == CRAMMER_SINGER {
            ClassLabel::new(i32::try_from(class).map_err(|_| Error::TooManyElements)?)
        } else {
            ClassLabel::new(if class == 0 { 1 } else { -1 })
        };
        grouped[*next] = Example {
            label,
            features: example.features,
        };
        *next += 1;
    }

    if solver == CRAMMER_SINGER {
        dual::crammer_singer(
            &grouped,
            &mut weights,
            &costs,
            parameters.tolerance.get(),
            random,
        )?;
    } else {
        if let [positive, negative] = costs.as_slice() {
            train_binary(
                &grouped,
                &mut weights,
                parameters,
                *positive,
                *negative,
                random,
                report,
            )?;
        } else {
            let mut column = vec![0.0; feature_count];
            let mut start = 0;
            for (first_weight, ((_, end), cost)) in groups.into_iter().zip(costs).enumerate() {
                // Group ends partition grouped, and first_weight is below class_count.
                for (i, example) in grouped.iter_mut().enumerate() {
                    example.label = ClassLabel::new(if (start..end).contains(&i) { 1 } else { -1 });
                }
                train_binary(
                    &grouped,
                    &mut column,
                    parameters,
                    cost,
                    parameters.cost.get(),
                    random,
                    report,
                )?;
                for (row, weight) in weights.chunks_exact_mut(class_count.get()).zip(&column) {
                    row[first_weight] = *weight;
                }
                start = end;
            }
        }
    }

    let feature_count = u32::try_from(feature_count)
        .ok()
        .and_then(|count| count.checked_sub(u32::from(bias.get() >= 0.0)))
        .ok_or(Error::InvalidFeatureCount)?;
    Ok(Model {
        labels,
        weights: weights.into_iter().map(Coefficient::new).collect(),
        feature_count: FeatureCount::new(feature_count),
        bias,
        solver,
    })
}

#[cfg(feature = "train")]
fn train_binary(
    examples: &[Example<'_>],
    weights: &mut [f64],
    parameters: &Parameters<'_>,
    positive: f64,
    negative: f64,
    random: &mut Random,
    report: &mut impl FnMut(fmt::Arguments<'_>),
) -> Result<(), Error> {
    weights.fill(0.0);
    let tolerance = parameters.tolerance.get();
    let positives = examples
        .iter()
        .filter(|example| example.label.get() == 1)
        .count();
    let relative_tolerance =
        tolerance * positives.min(examples.len() - positives) as f64 / examples.len() as f64;

    match parameters.solver {
        L2_LOGISTIC => {
            return tron::train::<true>(
                examples,
                weights,
                positive,
                negative,
                relative_tolerance,
                report,
            );
        }
        L2_SQUARED_HINGE => {
            return tron::train::<false>(
                examples,
                weights,
                positive,
                negative,
                relative_tolerance,
                report,
            );
        }
        DUAL_L2_HINGE | DUAL_L2_SQUARED_HINGE => dual::support_vector(
            examples,
            weights,
            positive,
            negative,
            tolerance,
            parameters.solver == DUAL_L2_HINGE,
            random,
        ),
        L1_SQUARED_HINGE | L1_LOGISTIC => primal::train(
            examples,
            weights,
            positive,
            negative,
            relative_tolerance,
            parameters.solver == L1_LOGISTIC,
            random,
        )?,
        DUAL_L2_LOGISTIC => {
            dual::logistic(examples, weights, positive, negative, tolerance, random)
        }
        _ => {}
    }
    Ok(())
}

#[cfg(feature = "train")]
pub fn cross_validate(
    problem: &Problem<'_, impl AsRef<[Feature]>>,
    parameters: &Parameters<'_>,
    folds: FoldCount,
    random: &mut Random,
) -> Result<Vec<ClassLabel>, Error> {
    cross_validate_with_diagnostics(problem, parameters, folds, random, print_training_output)
}

/// Cross-validates a model and delivers solver messages as borrowed formatting arguments.
#[cfg(feature = "train")]
pub fn cross_validate_with_diagnostics(
    problem: &Problem<'_, impl AsRef<[Feature]>>,
    parameters: &Parameters<'_>,
    folds: FoldCount,
    random: &mut Random,
    mut report: impl FnMut(fmt::Arguments<'_>),
) -> Result<Vec<ClassLabel>, Error> {
    check_parameters(parameters)?;
    let feature_count = validate_problem(problem)?;
    let folds = usize::try_from(folds.get()).map_err(|_| Error::InvalidFoldCount)?;
    if folds < 2 {
        return Err(Error::InvalidFoldCount);
    }
    let len = problem.examples.len();
    let mut perm: Vec<_> = (0..len).collect();
    random.shuffle(&mut perm);

    let example = |i: usize| {
        // Permutation entries remain within len, the validated common input length.
        Example {
            label: problem.labels[i],
            features: problem.examples[i].as_ref(),
        }
    };
    let mut ret = vec![ClassLabel::default(); len];
    let boundary = |fold: usize| ((fold as u64 * len as u64) / folds as u64) as usize;
    for fold in 0..folds {
        // Products fit u64 since both the row count and fold count fit u32.
        // For each fold, its ordered boundaries are between zero and len.
        let start = boundary(fold);
        let end = boundary(fold + 1);
        let subproblem = perm[..start]
            .iter()
            .chain(&perm[end..])
            .copied()
            .map(example);
        let model = train_examples(
            subproblem,
            feature_count,
            problem.bias,
            parameters,
            random,
            &mut report,
        )?;
        for &i in &perm[start..end] {
            ret[i] = model.predict_label(example(i).features).unwrap_or_default();
        }
    }
    Ok(ret)
}

impl Model {
    fn weight_columns(&self) -> Option<NonZeroUsize> {
        NonZeroUsize::new(self.labels.len()).map(|classes| weight_columns(classes, self.solver))
    }

    #[cfg(feature = "predict")]
    pub fn supports_probabilities(&self) -> bool {
        matches!(self.solver, L2_LOGISTIC | L1_LOGISTIC | DUAL_L2_LOGISTIC)
    }

    #[cfg(feature = "predict")]
    fn decision_values(&self, features: &[Feature]) -> Option<(ClassLabel, Vec<f64>)> {
        let columns = self.weight_columns()?.get();
        let mut scores = vec![0.0; columns];
        for feature in features {
            if let Some(row) = self.weights.chunks_exact(columns).nth(feature.slot()) {
                for (score, weight) in scores.iter_mut().zip(row) {
                    *score += weight.get() * feature.value.get();
                }
            }
        }
        let class = if self.labels.len() == 2 && columns == 1 {
            let score = *scores.first()?;
            if score > 0.0 { 0 } else { 1 }
        } else {
            let mut best = (0, *scores.first()?);
            for (i, &score) in scores.iter().enumerate().skip(1) {
                if score > best.1 {
                    best = (i, score);
                }
            }
            best.0
        };
        Some((*self.labels.get(class)?, scores))
    }

    #[cfg(feature = "predict")]
    pub fn predict_values(&self, features: &[Feature]) -> Option<(ClassLabel, Vec<DecisionValue>)> {
        let (label, scores) = self.decision_values(features)?;
        Some((label, scores.into_iter().map(DecisionValue::new).collect()))
    }

    #[cfg(feature = "predict")]
    pub fn predict(&self, features: &[Feature]) -> Option<ClassLabel> {
        self.predict_label(features)
    }

    #[cfg(any(feature = "train", feature = "predict"))]
    fn predict_label(&self, features: &[Feature]) -> Option<ClassLabel> {
        let columns = self.weight_columns()?.get();
        let rows = self.weights.chunks_exact(columns);
        let score = |column: usize| {
            features.iter().fold(0.0, |sum, feature| {
                rows.clone()
                    .nth(feature.slot())
                    .and_then(|row| row.get(column))
                    .map_or(sum, |weight| sum + weight.get() * feature.value.get())
            })
        };

        let first = score(0);
        if self.labels.len() == 2 && columns == 1 {
            let class = if first > 0.0 { 0 } else { 1 };
            return self.labels.get(class).copied();
        }
        let mut best = (0, first);
        for column in 1..columns {
            let value = score(column);
            if value > best.1 {
                best = (column, value);
            }
        }
        self.labels.get(best.0).copied()
    }

    #[cfg(feature = "predict")]
    pub fn predict_probabilities(
        &self,
        features: &[Feature],
    ) -> Option<(ClassLabel, Vec<Probability>)> {
        if !self.supports_probabilities() {
            return None;
        }
        let (label, mut scores) = self.decision_values(features)?;
        for score in &mut scores {
            *score = 1.0 / (1.0 + (-*score).exp());
        }
        if self.labels.len() == 2 {
            scores.push(1.0 - scores.first()?);
        } else {
            let sum: f64 = scores.iter().sum();
            for score in &mut scores {
                *score /= sum;
            }
        }
        Some((label, scores.into_iter().map(Probability::new).collect()))
    }
}

fn weight_columns(classes: NonZeroUsize, solver: Solver) -> NonZeroUsize {
    if classes.get() == 2 && solver != CRAMMER_SINGER {
        NonZeroUsize::MIN
    } else {
        classes
    }
}

#[cfg(feature = "train")]
fn allocate_weights(count: usize) -> Result<Vec<f64>, Error> {
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|_| Error::TooManyElements)?;
    weights.resize(count, 0.0);
    Ok(weights)
}

#[cfg(all(test, any(feature = "train", feature = "predict")))]
mod tests {
    use super::*;

    #[cfg(feature = "train")]
    #[test]
    fn rejects_non_finite_training_parameters() {
        let mut parameters = Parameters {
            solver: DUAL_L2_SQUARED_HINGE,
            tolerance: Tolerance::new(0.1),
            cost: Cost::new(1.0),
            class_weights: &[],
        };

        for value in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            parameters.tolerance = Tolerance::new(value);
            assert_eq!(check_parameters(&parameters), Err(Error::InvalidTolerance));
            parameters.tolerance = Tolerance::new(0.1);

            parameters.cost = Cost::new(value);
            assert_eq!(check_parameters(&parameters), Err(Error::InvalidCost));
            parameters.cost = Cost::new(1.0);
        }
        assert_eq!(check_parameters(&parameters), Ok(()));
    }

    #[cfg(feature = "train")]
    #[test]
    fn generates_the_glibc_rand_sequence() {
        let values = [
            1_804_289_383,
            846_930_886,
            1_681_692_777,
            1_714_636_915,
            1_957_747_793,
            424_238_335,
        ];
        for seed in [0, 1] {
            let mut rng = Random::new(RandomSeed::new(seed));
            for expected in values {
                assert_eq!(rng.generate(), RandomValue::new(expected));
            }
        }
    }

    #[cfg(feature = "predict")]
    #[test]
    fn two_class_crammer_singer_prediction_compares_both_scores() {
        let model = Model {
            labels: [13, 8].map(ClassLabel::new).into(),
            weights: [2.0, 3.0].map(Coefficient::new).into(),
            feature_count: FeatureCount::new(1),
            bias: Bias::new(-1.0),
            solver: CRAMMER_SINGER,
        };
        let features = [Feature {
            index: FeatureIndex::new(1),
            value: FeatureValue::new(1.0),
        }];
        assert_eq!(
            model.predict_values(&features),
            Some((
                ClassLabel::new(8),
                [2.0, 3.0].map(DecisionValue::new).into()
            ))
        );
        assert_eq!(model.predict(&features), Some(ClassLabel::new(8)));
    }

    #[cfg(feature = "train")]
    #[test]
    fn trains_borrowed_rows_with_capturing_and_zero_sized_diagnostics() {
        use std::fmt::Write as _;

        let features = [1.0, -1.0].map(|value| Feature {
            index: FeatureIndex::new(1),
            value: FeatureValue::new(value),
        });
        let labels = [7, 9].map(ClassLabel::new);
        let examples = [&features[..1], &features[1..]];
        let problem = Problem {
            feature_count: FeatureCount::new(1),
            labels: &labels,
            examples: &examples,
            bias: Bias::new(-1.0),
        };
        let parameters = Parameters {
            solver: L2_LOGISTIC,
            tolerance: Tolerance::new(0.01),
            cost: Cost::new(1.0),
            class_weights: &[],
        };

        let mut messages = String::new();
        let model = train_with_diagnostics(&problem, &parameters, &mut Random::default(), |args| {
            messages.write_fmt(args).unwrap();
        })
        .unwrap();
        assert!(messages.contains("iter"));
        for (example, label) in examples.into_iter().zip(labels) {
            assert_eq!(model.predict_label(example), Some(label));
        }

        let silent = |_: fmt::Arguments<'_>| {};
        assert_eq!(std::mem::size_of_val(&silent), 0);
        let silent_model =
            train_with_diagnostics(&problem, &parameters, &mut Random::default(), silent).unwrap();
        assert_eq!(silent_model.weights, model.weights);
    }
}
