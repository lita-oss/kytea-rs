use super::{Dictionary, FeatureWeight};
#[cfg(feature = "predict")]
use super::{DictionaryCount, DictionaryId, FeatureScore, ModelEntry, TagIndex};

use crate::CharacterId;
#[cfg(feature = "predict")]
use crate::{DictionaryOrder, NgramOrder, NgramWindow};

use std::ops::Range;

/// A dictionary whose feature rows share one contiguous weight buffer.
#[derive(Debug)]
pub struct WeightDictionary {
    dictionary: Dictionary<Range<usize>>,
    weights: Vec<FeatureWeight>,
}

impl WeightDictionary {
    pub(in crate::model) fn new(
        dictionary: Dictionary<Range<usize>>,
        weights: Vec<FeatureWeight>,
    ) -> Self {
        Self {
            dictionary,
            weights,
        }
    }

    pub(in crate::model) fn dictionary(&self) -> &Dictionary<Range<usize>> {
        &self.dictionary
    }

    pub(in crate::model) fn weights(&self, range: &Range<usize>) -> &[FeatureWeight] {
        self.weights.get(range.clone()).unwrap_or_default()
    }

    /// Finds the weight row for an exact character sequence.
    pub fn find(&self, text: &[CharacterId]) -> Option<&[FeatureWeight]> {
        self.dictionary.find(text).map(|range| self.weights(range))
    }

    /// Returns weight rows for successive dictionary matches.
    pub fn matches(
        &self,
        text: impl IntoIterator<Item = CharacterId>,
    ) -> impl Iterator<Item = (usize, &[FeatureWeight])> {
        self.dictionary
            .matches_iter(text)
            .map(|(position, range)| (position, self.weights(range)))
    }
}

/// Indexed feature weights used to score corpus input.
#[derive(Debug, Default)]
pub struct FeatureLookup {
    pub char_dict: Option<WeightDictionary>,
    pub type_dict: Option<WeightDictionary>,
    pub self_dict: Option<WeightDictionary>,
    pub dictionary_weights: Vec<FeatureWeight>,
    pub biases: Vec<FeatureWeight>,
    pub tag_dictionary_weights: Vec<FeatureWeight>,
    pub tag_unknown_weights: Vec<FeatureWeight>,
}

#[cfg(feature = "predict")]
impl FeatureLookup {
    pub fn add_ngram_scores(
        dict: Option<&WeightDictionary>,
        text: &[CharacterId],
        window: NgramWindow,
        scores: &mut [FeatureScore],
    ) {
        let Some(dict) = dict else {
            return;
        };
        let window = usize::from(window.get());

        // Twice a u8 window fits usize.
        for (end, weights) in dict.matches(text.iter().copied()) {
            let start = window.saturating_sub(end);
            let boundary = end.saturating_sub(window);
            if let Some(scores) = scores.get_mut(boundary..) {
                let weights = weights.iter().take(window * 2).skip(start);
                for (score, &weight) in scores.iter_mut().zip(weights) {
                    *score = score.add_weight(weight);
                }
            }
        }
    }

    pub fn add_tag_ngrams(
        text: &[CharacterId],
        dict: Option<&WeightDictionary>,
        scores: &mut [FeatureScore],
        window: NgramOrder,
        start: usize,
        end: usize,
    ) {
        let Some(dict) = dict else {
            return;
        };
        let window = usize::from(window.get());

        let context_start = start.saturating_sub(window);
        let context_end = end.saturating_add(window).min(text.len());
        let Some(left) = text.get(context_start..start) else {
            return;
        };
        let Some(right) = text.get(end..context_end) else {
            return;
        };
        let context = left.iter().chain(right).copied();
        let offset = window.saturating_sub(left.len());

        // Twice a u8 window fits usize.
        for (index, weights) in dict.matches(context) {
            if let Some(reverse_index) =
                (window * 2).checked_sub(index.saturating_add(offset).saturating_add(1))
            {
                Self::add_weights(scores, weights, reverse_index);
            }
        }
    }

    pub fn add_self_weights(
        &self,
        word: &[CharacterId],
        scores: &mut [FeatureScore],
        index: usize,
    ) {
        if let Some(weights) = self.self_dict.as_ref().and_then(|dict| dict.find(word)) {
            Self::add_weights(scores, weights, index);
        }
    }

    pub fn add_dictionary_scores<'a, I>(
        &self,
        matches: I,
        num_dicts: DictionaryCount,
        max: DictionaryOrder,
        scores: &mut [FeatureScore],
    ) where
        I: IntoIterator<Item = (usize, &'a ModelEntry)>,
    {
        self.add_dictionary_scores_with(matches, num_dicts, max, scores, &mut Vec::new());
    }

    pub(crate) fn add_dictionary_scores_with<'a>(
        &self,
        matches: impl IntoIterator<Item = (usize, &'a ModelEntry)>,
        num_dicts: DictionaryCount,
        max: DictionaryOrder,
        scores: &mut [FeatureScore],
        active: &mut Vec<bool>,
    ) {
        let max = usize::from(max.get());
        if self.dictionary_weights.is_empty() || max == 0 || scores.is_empty() {
            return;
        }

        // Each of at most u8::MAX word lengths has three positions.
        let row_size = max * 3;
        let len = scores.len();
        let Some(dict_size) = len.checked_mul(row_size) else {
            return;
        };
        let Some(num_flags) = dict_size.checked_mul(usize::from(num_dicts.get())) else {
            return;
        };
        active.clear();
        active.resize(num_flags, false);

        for (end, entry) in matches {
            if end > len {
                continue;
            }

            let word_length = entry.word.len();
            let Some(length_id) = word_length.min(max).checked_sub(1) else {
                continue;
            };
            let Some(start) = end
                .checked_add(1)
                .and_then(|end| end.checked_sub(word_length))
            else {
                continue;
            };
            for dictionary in 0..num_dicts.get() {
                if !entry.is_in_dict(DictionaryId::new(dictionary)) {
                    continue;
                }
                // Every active position is below len, each offset in the row is below row_size,
                // and dictionary is below num_dicts. All products are bounded by num_flags.
                let offset = usize::from(dictionary) * dict_size + length_id * 3;
                if let Some(before) = start.checked_sub(1)
                    && let Some(flag) = active.get_mut(offset + before * row_size)
                {
                    *flag = true;
                }
                for inside in start..end {
                    if let Some(flag) = active.get_mut(offset + inside * row_size + 1) {
                        *flag = true;
                    }
                }
                if end != len
                    && let Some(flag) = active.get_mut(offset + end * row_size + 2)
                {
                    *flag = true;
                }
            }
        }

        for (active, weights) in active
            .chunks(dict_size)
            .zip(self.dictionary_weights.chunks(row_size))
        {
            for (score, active) in scores.iter_mut().zip(active.chunks(row_size)) {
                for (&active, &weight) in active.iter().zip(weights) {
                    if active {
                        *score = score.add_weight(weight);
                    }
                }
            }
        }
    }

    pub fn add_tag_dictionary_weights(
        &self,
        exists: impl IntoIterator<Item = (DictionaryId, TagIndex)>,
        scores: &mut [FeatureScore],
    ) {
        let mut exists = exists.into_iter();
        let Some(first) = exists.next() else {
            Self::add_weights(scores, &self.tag_unknown_weights, 0);
            return;
        };

        // Legacy dictionary rows use the number of labels for both axes, even
        // when a two-label classifier stores just one score.
        let tags = scores.len().max(2);
        for (dictionary, tag) in Some(first).into_iter().chain(exists) {
            let dictionary = usize::from(dictionary.get());
            let tag = tag.get();
            if tag >= tags {
                continue;
            }
            if let Some(offset) = dictionary
                .checked_mul(tags)
                .and_then(|value| value.checked_add(tag))
                .and_then(|index| index.checked_mul(tags))
                && let Some(weights) = self.tag_dictionary_weights.get(offset..)
            {
                for (score, &weight) in scores.iter_mut().zip(weights) {
                    *score = score.add_weight(weight);
                }
            }
        }
    }

    fn add_weights(scores: &mut [FeatureScore], weights: &[FeatureWeight], index: usize) {
        if let Some(weights) = index
            .checked_mul(scores.len())
            .and_then(|offset| weights.get(offset..))
        {
            for (score, &weight) in scores.iter_mut().zip(weights) {
                *score = score.add_weight(weight);
            }
        }
    }
}
