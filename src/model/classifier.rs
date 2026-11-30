use super::{
    Dictionary, DictionaryCount, FeatureLookup, FeatureScore, FeatureWeight, WeightDictionary,
    WeightMultiplier, invalid,
};

#[cfg(feature = "predict")]
use crate::Confidence;
use crate::linear::{self, Bias, Solver};
#[cfg(feature = "train")]
use crate::linear::{
    Cost, Feature, FeatureCount, FeatureIndex, FeatureValue, Parameters, Problem, Random, Tolerance,
};
use crate::text::{StringUtil, Text, write_decimal};
use crate::{CharacterId, ClassLabel, DictionaryOrder, FeatureId, NgramWindow};

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasher as _;
use std::io::{self, Write};
#[cfg(feature = "train")]
use std::mem;

/// Linear classifier for segmentation or tagging.
///
/// Optional model slots have the size of one owning pointer.
#[repr(transparent)]
#[derive(Debug)]
pub struct Classifier(Box<ClassifierData>);

#[derive(Debug)]
struct ClassifierData {
    ids: FeatureIds,
    names: FeatureNames,
    #[cfg(feature = "train")]
    old_names: Option<FeatureNames>,
    labels: Vec<ClassLabel>,
    weights: Vec<FeatureWeight>,
    multiplier: WeightMultiplier,
    bias: Bias,
    solver: Solver,
    num_weights: usize,
    add_features: bool,
    binary_only: bool,
    lookup: Option<FeatureLookup>,
}

#[derive(Debug, Default)]
struct FeatureNames {
    contents: Text,
    ends: Vec<usize>,
}

impl FeatureNames {
    fn len(&self) -> usize {
        // The allocated offsets occupy at most isize::MAX bytes.
        self.ends.len() + 1
    }

    fn get(&self, id: usize) -> Option<&[CharacterId]> {
        let Some(index) = id.checked_sub(1) else {
            return Some(&[]);
        };
        let &end = self.ends.get(index)?;
        let start = self.ends.get(index.wrapping_sub(1)).copied().unwrap_or(0);
        // The offsets are recorded from the length of contents after each append.
        Some(&self.contents[start..end])
    }

    fn push(&mut self, name: &[CharacterId]) {
        self.contents.extend_from_slice(name);
        self.ends.push(self.contents.len());
    }

    fn iter(names: Option<&Self>) -> impl ExactSizeIterator<Item = &[CharacterId]> {
        (0..names.map_or(0, Self::len))
            .map(move |id| names.and_then(|names| names.get(id)).unwrap_or_default())
    }
}

#[derive(Debug, Default)]
struct FeatureIds {
    heads: HashMap<u64, FeatureId>,
    collisions: HashMap<FeatureId, FeatureId>,
}

impl FeatureIds {
    fn hash(&self, name: &[CharacterId]) -> u64 {
        self.heads.hasher().hash_one(name)
    }

    fn find(&self, hash: u64, name: &[CharacterId], names: &FeatureNames) -> Option<FeatureId> {
        let mut id = *self.heads.get(&hash)?;
        loop {
            if names.get(id.get() as usize)? == name {
                return Some(id);
            }
            id = *self.collisions.get(&id)?;
        }
    }

    fn insert(&mut self, hash: u64, id: FeatureId) {
        if let Some(previous) = self.heads.insert(hash, id) {
            self.collisions.insert(id, previous);
        }
    }

    #[cfg(feature = "train")]
    fn clear(&mut self) {
        self.heads.clear();
        self.collisions.clear();
    }
}

impl Default for Classifier {
    fn default() -> Self {
        Self(Box::new(ClassifierData {
            ids: FeatureIds::default(),
            names: FeatureNames::default(),
            #[cfg(feature = "train")]
            old_names: None,
            labels: Vec::new(),
            weights: Vec::new(),
            multiplier: WeightMultiplier::new(1.0),
            bias: Bias::new(1.0),
            solver: linear::DUAL_L2_SQUARED_HINGE,
            num_weights: 0,
            add_features: true,
            binary_only: false,
            lookup: None,
        }))
    }
}

impl Classifier {
    pub(in crate::model) fn mark_binary_only(&mut self) {
        self.0.binary_only = true;
        self.freeze_features();
    }

    /// Returns whether this classifier was loaded from a binary model without named weights.
    pub fn is_binary_only(&self) -> bool {
        self.0.binary_only
    }

    /// Returns feature names in ID order, starting with the empty name for ID zero.
    pub fn feature_names(&self) -> impl ExactSizeIterator<Item = &[CharacterId]> {
        FeatureNames::iter(Some(&self.0.names))
    }

    /// Returns the feature names from before training pruned zero-weight features.
    #[cfg(feature = "train")]
    pub fn old_feature_names(&self) -> impl ExactSizeIterator<Item = &[CharacterId]> {
        FeatureNames::iter(self.0.old_names.as_ref())
    }

    #[cfg(feature = "train")]
    pub(crate) fn clear_old_feature_names(&mut self) {
        self.0.old_names = None;
    }

    pub fn labels(&self) -> &[ClassLabel] {
        &self.0.labels
    }

    pub fn set_label(&mut self, index: usize, label: ClassLabel) -> io::Result<()> {
        let dst = self
            .0
            .labels
            .get_mut(index)
            .ok_or_else(|| invalid("invalid classifier label index"))?;
        *dst = label;
        Ok(())
    }

    pub fn multiplier(&self) -> WeightMultiplier {
        self.0.multiplier
    }

    pub fn set_multiplier(&mut self, multiplier: WeightMultiplier) {
        self.0.multiplier = multiplier;
    }

    pub fn bias(&self) -> Bias {
        self.0.bias
    }

    pub fn set_bias(&mut self, bias: Bias) {
        self.0.bias = bias;
    }

    pub fn solver(&self) -> Solver {
        self.0.solver
    }

    pub fn set_solver(&mut self, solver: Solver) {
        self.0.solver = solver;
    }

    pub fn lookup(&self) -> Option<&FeatureLookup> {
        self.0.lookup.as_ref()
    }

    pub fn set_lookup(&mut self, lookup: Option<FeatureLookup>) {
        self.0.lookup = lookup;
    }

    pub fn is_probabilistic(solver: Solver) -> bool {
        matches!(
            solver,
            linear::L2_LOGISTIC | linear::L1_LOGISTIC | linear::DUAL_L2_LOGISTIC
        )
    }

    pub fn map_feature(&mut self, feature: &[CharacterId]) -> FeatureId {
        if feature.is_empty() {
            return FeatureId::NONE;
        }
        let hash = self.0.ids.hash(feature);
        if let Some(id) = self.0.ids.find(hash, feature, &self.0.names) {
            return id;
        }
        if !self.0.add_features {
            return FeatureId::NONE;
        }

        let Ok(id) = u32::try_from(self.0.names.len()).map(FeatureId::new) else {
            return FeatureId::NONE;
        };
        self.0.ids.insert(hash, id);
        self.0.names.push(feature);
        id
    }

    /// Looks up a mapped feature name without adding a new ID.
    ///
    /// Binary KyTea models do not store feature names.
    pub fn find_feature(&self, feature: &[CharacterId]) -> Option<FeatureId> {
        let hash = self.0.ids.hash(feature);
        self.0.ids.find(hash, feature, &self.0.names)
    }

    pub fn set_add_features(&mut self, add_features: bool) {
        self.0.add_features = add_features;
    }

    pub(in crate::model) fn freeze_features(&mut self) {
        self.set_add_features(false);
    }

    pub fn weight_count(&self) -> usize {
        self.0.num_weights
    }

    pub fn feature_count(&self) -> usize {
        self.0.names.len().saturating_sub(1)
    }

    pub fn set_class_count(&mut self, count: usize) -> io::Result<()> {
        if count == 1 {
            return Err(invalid(
                "cannot set the number of classifier classes to one",
            ));
        }
        self.0
            .labels
            .try_reserve_exact(count.saturating_sub(self.0.labels.len()))
            .map_err(|_| invalid("cannot allocate classifier labels"))?;
        self.0.labels.resize(count, ClassLabel::default());
        self.set_weight_count();
        Ok(())
    }

    /// Sets the class labels in score-column order.
    ///
    /// For two labels the positive score selects the first label. A single-label
    /// list is rejected.
    pub fn set_labels(&mut self, labels: Vec<ClassLabel>) -> io::Result<()> {
        if labels.len() == 1 {
            return Err(invalid(
                "cannot set the number of classifier classes to one",
            ));
        }
        self.0.labels = labels;
        self.set_weight_count();
        Ok(())
    }

    fn set_weight_count(&mut self) {
        self.0.num_weights = match self.0.labels.len() {
            // KyTea stores a single weight column for two classes, including Crammer–Singer.
            2 => 1,
            count => count,
        };
    }

    /// Borrows the named weights in feature ID order, with one row per feature.
    ///
    /// The table omits feature ID zero. Each row has [`Self::weight_count()`]
    /// columns. If present, the bias weights form the last row. Binary KyTea
    /// models store a feature lookup instead of this table.
    pub fn weights(&self) -> &[FeatureWeight] {
        &self.0.weights
    }

    pub(in crate::model) fn push_weight(&mut self, weight: FeatureWeight) {
        self.0.weights.push(weight);
    }

    pub fn weight(&self, feature: usize, class: usize) -> Option<FeatureWeight> {
        if class >= self.0.num_weights {
            return None;
        }
        feature
            .checked_mul(self.0.num_weights)
            .and_then(|offset| offset.checked_add(class))
            .and_then(|index| self.0.weights.get(index))
            .copied()
    }

    #[cfg(feature = "predict")]
    pub fn classify(&self, features: &[FeatureId]) -> Vec<(ClassLabel, Confidence)> {
        fn sigmoid(value: f64) -> f64 {
            1.0 / (1.0 + (-value).exp())
        }

        let decision = |class| {
            let mut total = FeatureScore::ZERO;
            let mut scaled_bias = 0.0;
            let bias = self.0.bias.get();
            if bias > 0.0
                && let Some(weight) = self.weight(self.feature_count(), class)
            {
                if bias == 1.0 {
                    total = total.add_weight(weight);
                } else {
                    scaled_bias = FeatureScore::from(weight).as_f64() * bias;
                }
            }
            for &feature in features {
                if let Some(weight) =
                    feature_slot(feature).and_then(|slot| self.weight(slot, class))
                {
                    total = total.add_weight(weight);
                }
            }
            total.as_f64() + scaled_bias
        };

        let probabilistic = Self::is_probabilistic(self.0.solver);
        if self.0.num_weights == 1
            && let [first, second] = self.0.labels.as_slice()
        {
            let total = decision(0);
            let mut best = total.abs() * self.0.multiplier.get();
            let mut other = 0.0;
            if probabilistic {
                best = sigmoid(best);
                other = 1.0 - best;
            }
            if total > 0.0 {
                return vec![
                    (*first, Confidence::new(best)),
                    (*second, Confidence::new(other)),
                ];
            }
            return vec![
                (*second, Confidence::new(best)),
                (*first, Confidence::new(other)),
            ];
        }

        let mut scores = Vec::with_capacity(self.0.labels.len());
        let (mut highest, mut second_highest, mut sum) = (-100_000.0, -100_000.0, 0.0);
        for (class, &label) in self.0.labels.iter().enumerate().take(self.0.num_weights) {
            let mut value = decision(class) * self.0.multiplier.get();
            if probabilistic {
                value = sigmoid(value);
                sum += value;
            } else if value > highest {
                second_highest = highest;
                highest = value;
            } else if value > second_highest {
                second_highest = value;
            }
            scores.push((label, Confidence::new(value)));
        }
        for (_, value) in &mut scores {
            let adjusted = if probabilistic {
                value.get() / sum
            } else {
                value.get() - second_highest
            };
            *value = Confidence::new(adjusted);
        }
        scores.sort_by(|lhs, rhs| rhs.1.partial_cmp(&lhs.1).unwrap_or(Ordering::Equal));
        scores
    }

    /// Writes the feature weights in descending order of contribution magnitude.
    pub fn write_diagnostics<W: Write>(
        &self,
        features: &[FeatureId],
        util: &StringUtil,
        dst: &mut W,
    ) -> io::Result<()> {
        #[cfg(not(feature = "unquantized"))]
        type Magnitude = u64;
        #[cfg(feature = "unquantized")]
        type Magnitude = f64;

        let mut contributions = Vec::new();
        if self.0.bias.get() >= 0.0 {
            contributions.push((None, self.feature_count(), Magnitude::default()));
        }
        for &id in features {
            let feature =
                feature_slot(id).ok_or_else(|| invalid("invalid classifier feature ID"))?;
            let name = self
                .0
                .names
                .get(id.get() as usize)
                .ok_or_else(|| invalid("invalid classifier feature ID"))?;
            contributions.push((Some(name), feature, Magnitude::default()));
        }

        let mut sums = vec![0.0; self.0.num_weights];
        for (name, feature, magnitude) in &mut contributions {
            for (class, sum) in sums.iter_mut().enumerate() {
                let weight = self
                    .weight(*feature, class)
                    .ok_or_else(|| invalid("missing classifier weight"))?;
                let score = FeatureScore::from(weight).as_f64();
                if name.is_none() && self.0.num_weights == 1 {
                    *sum = score;
                } else {
                    *sum += score;
                }
                #[cfg(not(feature = "unquantized"))]
                {
                    *magnitude = magnitude.saturating_add(u64::from(weight.get().unsigned_abs()));
                }
                #[cfg(feature = "unquantized")]
                {
                    *magnitude += score.abs();
                }
            }
        }
        contributions.sort_by(|lhs, rhs| rhs.2.partial_cmp(&lhs.2).unwrap_or(Ordering::Equal));

        for (index, (name, feature, _)) in contributions.into_iter().enumerate() {
            if index != 0 {
                dst.write_all(b" ")?;
            }
            if let Some(name) = name {
                util.write_text(dst, name)?;
            } else {
                dst.write_all(b"BIAS")?;
            }
            dst.write_all(b"=")?;
            for class in 0..self.0.num_weights {
                if class != 0 {
                    dst.write_all(b"/")?;
                }
                let weight = self
                    .weight(feature, class)
                    .ok_or_else(|| invalid("missing classifier weight"))?;
                #[cfg(not(feature = "unquantized"))]
                write!(dst, "{weight}")?;
                #[cfg(feature = "unquantized")]
                write_decimal(dst, weight.get())?;
            }
        }

        dst.write_all(b" --- TOTAL=")?;
        for (class, sum) in sums.into_iter().enumerate() {
            if class != 0 {
                dst.write_all(b"/")?;
            }
            write_decimal(dst, sum)?;
        }
        Ok(())
    }

    // The arguments expose the independent options accepted by the original classifier.
    #[cfg(feature = "train")]
    #[allow(clippy::too_many_arguments)]
    pub fn train(
        &mut self,
        examples: &[Vec<FeatureId>],
        labels: &[ClassLabel],
        bias: Bias,
        solver: Solver,
        epsilon: Tolerance,
        cost: Cost,
        random: &mut Random,
    ) -> io::Result<()> {
        self.train_rows(
            examples.iter().map(Vec::as_slice),
            labels,
            bias,
            solver,
            epsilon,
            cost,
            random,
        )
    }

    /// Trains on borrowed rows of feature IDs and their corresponding labels.
    ///
    /// Each row must have a corresponding label, and each ID must come from
    /// [`Self::map_feature()`] on this classifier. On successful training, feature
    /// IDs may change as zero-weight features are pruned. Use
    /// [`Self::find_feature()`] to resolve names for classification. An empty set
    /// of rows leaves the classifier unchanged. An infinite tolerance selects
    /// the default for the chosen solver.
    ///
    /// ```
    /// # use kytea_rs::linear::{Bias, Cost, DUAL_L2_SQUARED_HINGE, Random, Tolerance};
    /// # use kytea_rs::model::Classifier;
    /// # use kytea_rs::{CharacterId, ClassLabel};
    /// let mut classifier = Classifier::default();
    /// let names = [[CharacterId::new(1)], [CharacterId::new(2)]];
    /// let rows = names.map(|name| [classifier.map_feature(&name)]);
    /// let labels = [ClassLabel::new(1), ClassLabel::new(-1)];
    ///
    /// classifier.train_rows(
    ///     rows.iter().map(|row| row.as_slice()),
    ///     &labels,
    ///     Bias::new(-1.0),
    ///     DUAL_L2_SQUARED_HINGE,
    ///     Tolerance::new(f64::INFINITY),
    ///     Cost::new(1.0),
    ///     &mut Random::default(),
    /// )?;
    ///
    /// assert_eq!(classifier.labels(), &labels);
    /// for name in &names {
    ///     assert!(classifier.find_feature(name).is_some());
    /// }
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[cfg(feature = "train")]
    #[allow(clippy::too_many_arguments)]
    pub fn train_rows<'a>(
        &mut self,
        examples: impl ExactSizeIterator<Item = &'a [FeatureId]>,
        labels: &[ClassLabel],
        bias: Bias,
        solver: Solver,
        epsilon: Tolerance,
        cost: Cost,
        random: &mut Random,
    ) -> io::Result<()> {
        let row_count = examples.len();
        if row_count == 0 {
            return Ok(());
        }
        if row_count != labels.len() {
            return Err(invalid(linear::Error::MismatchedProblem.to_string()));
        }

        let bias_id = u32::try_from(self.0.names.len())
            .map_err(|_| invalid("too many classifier features"))?;
        let feature_count = bias_id
            .checked_add(u32::from(bias.get() >= 0.0))
            .ok_or_else(|| invalid("too many classifier features"))?;
        let mut ends = Vec::new();
        ends.try_reserve_exact(row_count)
            .map_err(|_| invalid("cannot allocate classifier training row offsets"))?;
        let mut features = Vec::new();
        for row in examples {
            features.extend(row.iter().map(|&index| Feature {
                index: FeatureIndex::new(index.get()),
                value: FeatureValue::new(1.0),
            }));
            if bias.get() > 0.0 {
                features.push(Feature {
                    index: FeatureIndex::new(bias_id),
                    value: FeatureValue::new(bias.get()),
                });
            }
            ends.push(features.len());
        }
        let mut start = 0;
        let rows: Vec<_> = ends
            .into_iter()
            .map(|end| {
                // Each end is the length of the feature buffer after appending one row.
                let row = &features[start..end];
                start = end;
                row
            })
            .collect();
        let tolerance = if epsilon.get() == f64::INFINITY {
            if matches!(
                solver,
                linear::L2_LOGISTIC
                    | linear::L2_SQUARED_HINGE
                    | linear::L1_SQUARED_HINGE
                    | linear::L1_LOGISTIC
            ) {
                Tolerance::new(0.01)
            } else {
                Tolerance::new(0.1)
            }
        } else {
            epsilon
        };

        let problem = Problem {
            feature_count: FeatureCount::new(feature_count),
            labels,
            examples: &rows,
            bias,
        };
        let parameters = Parameters {
            solver,
            tolerance,
            cost,
            class_weights: &[],
        };
        let trained =
            linear::train(&problem, &parameters, random).map_err(|e| invalid(e.to_string()))?;
        let weight_count = if trained.labels.len() == 2 && solver != linear::CRAMMER_SINGER {
            1
        } else {
            trained.labels.len()
        };
        if weight_count == 0 {
            return Err(invalid("training produced a classifier with no classes"));
        }

        self.0.binary_only = false;
        self.0.solver = solver;
        self.0.bias = bias;
        self.0.labels = trained.labels;
        self.set_weight_count();

        #[cfg(not(feature = "unquantized"))]
        {
            let maximum =
                trained
                    .weights
                    .chunks_exact(weight_count)
                    .fold(0.0f64, |maximum, row| match row {
                        [first, second] => maximum.max((first.get() - second.get()).abs()),
                        _ => row
                            .iter()
                            .fold(maximum, |maximum, weight| maximum.max(weight.get().abs())),
                    });
            self.0.multiplier = WeightMultiplier::new(maximum / f64::from(i16::MAX));
        }
        #[cfg(feature = "unquantized")]
        {
            self.0.multiplier = WeightMultiplier::new(1.0);
        }

        fn quantize(value: f64, multiplier: WeightMultiplier) -> FeatureWeight {
            #[cfg(not(feature = "unquantized"))]
            {
                FeatureWeight::new((value / multiplier.get()) as i16)
            }
            #[cfg(feature = "unquantized")]
            {
                FeatureWeight::new(value / multiplier.get())
            }
        }

        let old_names = mem::take(&mut self.0.names);
        self.0.ids.clear();
        self.0.weights.clear();
        self.set_add_features(true);
        let mut rows = trained.weights.chunks_exact(weight_count);

        for (feature, weights) in FeatureNames::iter(Some(&old_names)).skip(1).zip(&mut rows) {
            if weights.iter().any(|weight| weight.get().abs() > 1e-6) {
                self.map_feature(feature);
                if let [first, second] = weights {
                    self.0
                        .weights
                        .push(quantize(first.get() - second.get(), self.0.multiplier));
                } else {
                    self.0.weights.extend(
                        weights
                            .iter()
                            .map(|&weight| quantize(weight.get(), self.0.multiplier)),
                    );
                }
            }
        }
        if bias.get() >= 0.0
            && let Some(weights) = rows.next()
        {
            if let [first, second] = weights {
                self.0
                    .weights
                    .push(quantize(first.get() - second.get(), self.0.multiplier));
            } else {
                self.0.weights.extend(
                    weights
                        .iter()
                        .map(|&weight| quantize(weight.get(), self.0.multiplier)),
                );
            }
        }
        self.0.old_names = Some(old_names);
        self.freeze_features();
        Ok(())
    }

    fn signed_weight(&self, feature: usize, class: usize) -> Option<FeatureWeight> {
        let label = self.0.labels.first().copied()?;
        let value = self.weight(feature, class)?;
        if label.get() >= 0 {
            return Some(value);
        }
        #[cfg(not(feature = "unquantized"))]
        {
            Some(FeatureWeight::new(value.get().saturating_neg()))
        }
        #[cfg(feature = "unquantized")]
        {
            Some(FeatureWeight::new(-value.get()))
        }
    }

    fn lookup_dictionary(
        &self,
        prefixes: &[Text],
        adjust_position: bool,
        features_added: &mut usize,
    ) -> io::Result<Option<WeightDictionary>> {
        let weights_per_entry = prefixes
            .len()
            .checked_mul(self.0.num_weights)
            .ok_or_else(|| invalid("feature lookup overflow"))?;
        let mut entries = BTreeMap::new();
        let mut weights = Vec::new();
        for (feature, name) in self.feature_names().skip(1).enumerate() {
            let Some((position, suffix)) =
                prefixes.iter().enumerate().find_map(|(position, prefix)| {
                    name.strip_prefix(prefix.as_slice())
                        .map(|suffix| (position, suffix))
                })
            else {
                continue;
            };
            *features_added += 1;
            let range = entries.entry(suffix).or_insert_with(|| {
                let start = weights.len();
                weights.extend(std::iter::repeat_n(FeatureWeight::ZERO, weights_per_entry));
                start..weights.len()
            });
            let position = if adjust_position {
                prefixes
                    .len()
                    .checked_sub(position.saturating_add(suffix.len()))
                    .ok_or_else(|| invalid("invalid lookup n-gram position"))?
            } else {
                position
            };
            let row = position
                .checked_mul(self.0.num_weights)
                .and_then(|start| weights.get_mut(range.clone())?.get_mut(start..))
                .ok_or_else(|| invalid("invalid lookup weight position"))?;
            for (class, weight) in row.iter_mut().take(self.0.num_weights).enumerate() {
                *weight = self
                    .signed_weight(feature, class)
                    .ok_or_else(|| invalid("missing classifier weight"))?;
            }
        }
        if entries.is_empty() {
            Ok(None)
        } else {
            let dictionary = Dictionary::build_borrowed(entries, DictionaryCount::default())?;
            Ok(Some(WeightDictionary::new(dictionary, weights)))
        }
    }

    pub fn build_lookup(
        &mut self,
        util: &mut StringUtil,
        char_window: NgramWindow,
        type_window: NgramWindow,
        num_dicts: DictionaryCount,
        max_length: DictionaryOrder,
    ) -> io::Result<()> {
        if self.0.binary_only {
            return Ok(());
        }
        self.0.lookup = None;
        if self.0.labels.len() < 2 {
            return Ok(());
        }
        let mut features_added = 0;
        let mut lookup = FeatureLookup::default();
        let mut prefixes = |marker: char, window: NgramWindow| -> io::Result<Vec<_>> {
            // The relative position can be negative, and the window fits u8.
            let window = i16::from(window.get());
            (1 - window..=window)
                .map(|position| util.encode(format!("{marker}{position}").as_bytes()))
                .collect()
        };

        lookup.char_dict =
            self.lookup_dictionary(&prefixes('X', char_window)?, true, &mut features_added)?;
        lookup.type_dict =
            self.lookup_dictionary(&prefixes('T', type_window)?, true, &mut features_added)?;
        lookup.self_dict = self.lookup_dictionary(
            &[util.encode(b"SX")?, util.encode(b"ST")?],
            false,
            &mut features_added,
        )?;

        if self.0.bias.get() != 0.0 {
            lookup.biases = (0..self.0.num_weights)
                .map(|class| {
                    // The lookup keeps a bias slot with -nobias even though training
                    // omits the corresponding weight row.
                    if self.0.bias.get() < 0.0 {
                        Ok(FeatureWeight::default())
                    } else {
                        self.signed_weight(self.feature_count(), class)
                            .ok_or_else(|| invalid("missing classifier bias"))
                    }
                })
                .collect::<io::Result<_>>()?;
        }

        if num_dicts.get() > 0 && max_length.get() > 0 {
            let max_length = max_length.get();
            for dict in 0..num_dicts.get() {
                for length in 1..=max_length {
                    for marker in ['L', 'I', 'R'] {
                        let name = util.encode(format!("D{dict}{marker}{length}").as_bytes())?;
                        let mut weight = FeatureWeight::ZERO;
                        if let Some(id) = self.find_feature(&name).and_then(feature_slot) {
                            features_added += 1;
                            weight = self
                                .signed_weight(id, 0)
                                .ok_or_else(|| invalid("missing dictionary feature weight"))?;
                        }
                        lookup.dictionary_weights.push(weight);
                    }
                }
            }
        }

        if num_dicts.get() > 0 {
            let classes = self.0.labels.len();
            let count = classes
                .checked_mul(classes)
                .and_then(|count| count.checked_mul(usize::from(num_dicts.get())))
                .ok_or_else(|| invalid("too many tag dictionary weights"))?;
            lookup
                .tag_dictionary_weights
                .resize(count, FeatureWeight::ZERO);
            let mut rows = lookup.tag_dictionary_weights.chunks_exact_mut(classes);
            for dict in 0..=num_dicts.get() {
                for tag in 0..classes {
                    let row = rows.next();
                    let name = util.encode(format!("D{dict}T{tag}").as_bytes())?;
                    if let Some(id) = self.find_feature(&name).and_then(feature_slot) {
                        features_added += 1;
                        let row = row.ok_or_else(|| {
                            invalid("tag dictionary index exceeds the lookup size")
                        })?;
                        for (class, weight) in row.iter_mut().take(self.0.num_weights).enumerate() {
                            *weight = self
                                .signed_weight(id, class)
                                .ok_or_else(|| invalid("missing tag dictionary weight"))?;
                        }
                    }
                }
            }
        }

        if let Some(id) = self
            .find_feature(&util.encode(b"UNK")?)
            .and_then(feature_slot)
        {
            features_added += 1;
            lookup
                .tag_unknown_weights
                .resize(self.0.labels.len(), FeatureWeight::ZERO);
            for (class, weight) in lookup
                .tag_unknown_weights
                .iter_mut()
                .take(self.0.num_weights)
                .enumerate()
            {
                *weight = self
                    .signed_weight(id, class)
                    .ok_or_else(|| invalid("missing unknown tag weight"))?;
            }
        }

        if features_added != self.feature_count() {
            return Err(invalid(format!(
                "did not add all features to the lookup ({features_added} != {})",
                self.feature_count()
            )));
        }
        self.0.lookup = Some(lookup);
        Ok(())
    }
}

fn feature_slot(id: FeatureId) -> Option<usize> {
    id.nonzero().map(|id| {
        // Nonzero feature IDs are one-based, so subtracting one cannot underflow.
        (id.get() - 1) as usize
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::Encoding;

    #[test]
    fn optional_classifier_uses_one_owning_pointer() {
        use std::mem::size_of;

        assert_eq!(
            size_of::<Option<Classifier>>(),
            size_of::<Box<ClassifierData>>()
        );
    }

    #[test]
    fn pooled_names_keep_distinct_ids_for_hash_collisions() {
        let mut names = FeatureNames::default();
        let mut ids = FeatureIds::default();
        let first = [CharacterId::new(1)];
        let second = [CharacterId::new(1), CharacterId::new(2)];
        let hash = 0;

        names.push(&first);
        ids.insert(hash, FeatureId::new(1));
        names.push(&second);
        ids.insert(hash, FeatureId::new(2));

        assert_eq!(ids.find(hash, &first, &names), Some(FeatureId::new(1)));
        assert_eq!(ids.find(hash, &second, &names), Some(FeatureId::new(2)));
        assert_eq!(ids.find(hash, &second[1..], &names), None);
        assert_eq!(
            FeatureNames::iter(Some(&names)).collect::<Vec<_>>(),
            [[].as_slice(), first.as_slice(), second.as_slice()]
        );
    }

    #[test]
    fn writes_classifier_diagnostics_by_absolute_weight() -> io::Result<()> {
        let mut util = StringUtil::new(Encoding::Utf8);
        let mut classifier = Classifier::default();
        classifier.set_class_count(2)?;
        let first = classifier.map_feature(&util.encode(b"X0a")?);
        let second = classifier.map_feature(&util.encode(b"X0b")?);
        classifier.0.weights = [4.0, -2.0, 5.0].map(FeatureWeight::from_float).to_vec();

        let mut diagnostic = Vec::new();
        classifier.write_diagnostics(&[second, first], &util, &mut diagnostic)?;
        assert_eq!(diagnostic, b"BIAS=5 X0a=4 X0b=-2 --- TOTAL=7");

        let error = classifier
            .write_diagnostics(&[FeatureId::NONE], &util, &mut diagnostic)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        Ok(())
    }

    #[cfg(not(feature = "unquantized"))]
    #[test]
    fn writes_classifier_diagnostics_for_large_weight_magnitudes() -> io::Result<()> {
        let mut util = StringUtil::new(Encoding::Utf8);
        let mut classifier = Classifier::default();
        let classes = 65_536;
        classifier.set_class_count(classes)?;
        classifier.set_bias(Bias::new(-1.0));
        let large = classifier.map_feature(&util.encode(b"large")?);
        let small = classifier.map_feature(&util.encode(b"small")?);
        classifier
            .0
            .weights
            .extend(std::iter::repeat_n(FeatureWeight::new(i16::MIN), classes));
        classifier
            .0
            .weights
            .extend(std::iter::repeat_n(FeatureWeight::new(1), classes));

        let mut diagnostic = Vec::new();
        classifier.write_diagnostics(&[small, large], &util, &mut diagnostic)?;

        assert!(diagnostic.starts_with(b"large=-32768/"));
        Ok(())
    }

    #[test]
    fn builds_single_column_tag_weights_without_reading_the_next_feature() -> io::Result<()> {
        let mut util = StringUtil::new(Encoding::Utf8);
        let mut classifier = Classifier::default();
        classifier.set_class_count(2)?;
        classifier.set_label(0, ClassLabel::new(1))?;
        classifier.set_label(1, ClassLabel::new(2))?;
        classifier.set_bias(Bias::new(-1.0));
        classifier.map_feature(&util.encode(b"D0T1")?);
        classifier.map_feature(&util.encode(b"UNK")?);
        classifier.0.weights = [4.0, 7.0].map(FeatureWeight::from_float).to_vec();

        assert_eq!(classifier.weight(0, 1), None);
        classifier.build_lookup(
            &mut util,
            NgramWindow::new(3),
            NgramWindow::new(3),
            DictionaryCount::new(1),
            DictionaryOrder::new(4),
        )?;
        let lookup = classifier.lookup().unwrap();
        assert_eq!(
            lookup.tag_dictionary_weights,
            [0.0, 0.0, 4.0, 0.0].map(FeatureWeight::from_float)
        );
        assert_eq!(
            lookup.tag_unknown_weights,
            [7.0, 0.0].map(FeatureWeight::from_float)
        );
        Ok(())
    }

    #[test]
    fn builds_a_lookup_for_a_zero_bias_classifier() -> io::Result<()> {
        let mut util = StringUtil::new(Encoding::Utf8);
        let mut classifier = Classifier::default();
        classifier.set_class_count(2)?;
        classifier.set_label(0, ClassLabel::new(1))?;
        classifier.set_label(1, ClassLabel::new(-1))?;
        classifier.set_bias(Bias::new(0.0));
        classifier.map_feature(&util.encode_str("X0猫")?);
        classifier.0.weights = [4.0, 0.0].map(FeatureWeight::from_float).to_vec();

        classifier.build_lookup(
            &mut util,
            NgramWindow::new(3),
            NgramWindow::new(3),
            DictionaryCount::default(),
            DictionaryOrder::new(4),
        )?;
        let lookup = classifier.lookup().unwrap();
        assert!(lookup.biases.is_empty());
        assert!(lookup.char_dict.is_some());
        Ok(())
    }

    #[test]
    fn builds_dictionary_weights_in_boundary_order() -> io::Result<()> {
        let mut util = StringUtil::new(Encoding::Utf8);
        let mut classifier = Classifier::default();
        classifier.set_labels([1, -1].map(ClassLabel::new).into())?;
        classifier.set_bias(Bias::new(-1.0));
        for name in [b"D0L1", b"D0I1", b"D0R1"] {
            classifier.map_feature(&util.encode(name)?);
        }
        let weights = [2.0, 3.0, 7.0].map(FeatureWeight::from_float);
        classifier.0.weights = weights.to_vec();

        classifier.build_lookup(
            &mut util,
            NgramWindow::new(0),
            NgramWindow::new(0),
            DictionaryCount::new(1),
            DictionaryOrder::new(1),
        )?;

        assert_eq!(classifier.lookup().unwrap().dictionary_weights, weights);
        Ok(())
    }

    #[cfg(feature = "predict")]
    #[test]
    fn classification_scales_the_bias_coefficient() -> io::Result<()> {
        let mut classifier = Classifier::default();
        classifier.set_labels([1, -1].map(ClassLabel::new).into())?;
        let feature = classifier.map_feature(&[CharacterId::new(1)]);
        classifier.0.weights = [-3.0, 4.0].map(FeatureWeight::from_float).to_vec();

        for (bias, label, margin) in [(0.0, -1, 3.0), (0.5, -1, 1.0), (1.0, 1, 1.0), (2.0, 1, 5.0)]
        {
            classifier.set_bias(Bias::new(bias));
            assert_eq!(
                classifier.classify(&[feature])[0],
                (ClassLabel::new(label), Confidence::new(margin)),
                "bias {bias}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "train")]
    #[test]
    fn retraining_preserves_names_of_nonzero_features() -> io::Result<()> {
        let mut classifier = Classifier::default();
        let name = [CharacterId::new(1)];
        let mut feature = classifier.map_feature(&name);
        let labels = [1, -1].map(ClassLabel::new);

        for _ in 0..2 {
            let positive = [feature];
            let rows = [positive.as_slice(), &[]];
            classifier.train_rows(
                rows.into_iter(),
                &labels,
                Bias::new(-1.0),
                linear::DUAL_L2_SQUARED_HINGE,
                Tolerance::new(0.001),
                Cost::new(1.0),
                &mut Random::default(),
            )?;

            feature = classifier
                .find_feature(&name)
                .expect("nonzero feature name");
            assert_eq!(
                classifier.map_feature(&[CharacterId::new(2)]),
                FeatureId::NONE
            );
        }
        Ok(())
    }

    #[test]
    fn gives_lookup_weights_the_orientation_of_the_first_class_label() -> io::Result<()> {
        let mut classifier = Classifier::default();
        classifier.set_class_count(2)?;
        classifier
            .0
            .weights
            .push(FeatureWeight::from_float(20_000.0));
        for (label, expected) in [(2, 20_000.0), (-1, -20_000.0)] {
            classifier.set_label(0, ClassLabel::new(label))?;
            assert_eq!(
                classifier.signed_weight(0, 0),
                Some(FeatureWeight::from_float(expected))
            );
        }
        Ok(())
    }

    #[cfg(feature = "train")]
    #[test]
    fn rejects_oversized_training_row_count_before_allocating() {
        let mut classifier = Classifier::default();
        let error = classifier
            .train_rows(
                std::iter::repeat_n([].as_slice(), usize::MAX),
                &[],
                Bias::new(-1.0),
                linear::DUAL_L2_SQUARED_HINGE,
                Tolerance::new(0.1),
                Cost::new(1.0),
                &mut Random::default(),
            )
            .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            error.to_string(),
            "examples and labels have different lengths"
        );
    }

    #[cfg(all(feature = "train", feature = "predict"))]
    #[test]
    fn trains_a_binary_crammer_singer_classifier_without_weight_wraparound() -> io::Result<()> {
        let mut classifier = Classifier::default();
        let positive = classifier.map_feature(&[CharacterId::new(1)]);
        let negative = classifier.map_feature(&[CharacterId::new(2)]);
        let labels = [1, -1].map(ClassLabel::new);
        classifier.train(
            &[vec![positive], vec![negative]],
            &labels,
            Bias::new(-1.0),
            linear::CRAMMER_SINGER,
            Tolerance::new(0.1),
            Cost::new(1.0),
            &mut Random::default(),
        )?;

        assert_eq!(classifier.weight_count(), 1);
        assert_eq!(classifier.classify(&[positive])[0].0, labels[0]);
        assert_eq!(classifier.classify(&[negative])[0].0, labels[1]);
        Ok(())
    }
}
