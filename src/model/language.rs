use super::{LanguageModelOrder, LogProbability, VocabularySize};

use crate::{CharacterId, Text};

#[cfg(feature = "train")]
use std::collections::BTreeMap;
#[cfg(feature = "predict")]
use std::iter::repeat_n;
use std::ops::Range;

#[derive(Debug)]
struct Ngram {
    key: Range<usize>,
    probability: Option<LogProbability>,
    fallback: Option<LogProbability>,
}

impl Ngram {
    fn key<'a>(&self, characters: &'a [CharacterId]) -> &'a [CharacterId] {
        // The range starts and ends at lengths of this append-only character pool.
        &characters[self.key.clone()]
    }
}

/// An n-gram language model with Kneser–Ney smoothing.
#[derive(Debug)]
pub struct LanguageModel {
    pub order: LanguageModelOrder,
    pub vocabulary_size: VocabularySize,
    characters: Text,
    ngrams: Vec<Ngram>,
}

impl LanguageModel {
    pub fn new(order: LanguageModelOrder) -> Self {
        Self {
            order,
            vocabulary_size: VocabularySize::new(10_000),
            characters: Vec::new(),
            ngrams: Vec::new(),
        }
    }

    pub(in crate::model) fn push_ngram(
        &mut self,
        key: &[CharacterId],
        probability: Option<LogProbability>,
        fallback: Option<LogProbability>,
    ) {
        if probability.is_none() && fallback.is_none() {
            return;
        }

        let start = self.characters.len();
        self.characters.extend_from_slice(key);
        self.ngrams.push(Ngram {
            key: start..self.characters.len(),
            probability,
            fallback,
        });
    }

    pub(in crate::model) fn sort_ngrams(&mut self) {
        let characters = &self.characters;
        if self
            .ngrams
            .is_sorted_by(|lhs, rhs| lhs.key(characters) < rhs.key(characters))
        {
            return;
        }

        self.ngrams
            .sort_by(|lhs, rhs| lhs.key(characters).cmp(rhs.key(characters)));
        self.ngrams.dedup_by(|later, earlier| {
            if later.key(characters) != earlier.key(characters) {
                return false;
            }
            earlier.probability = earlier.probability.or(later.probability);
            earlier.fallback = earlier.fallback.or(later.fallback);
            true
        });
    }

    /// Iterates over n-gram keys with their log probabilities and backoff weights.
    ///
    /// Keys are returned in lexicographic order. An empty key can carry the
    /// backoff weight of the empty context.
    pub fn ngrams(
        &self,
    ) -> impl ExactSizeIterator<
        Item = (
            &[CharacterId],
            Option<LogProbability>,
            Option<LogProbability>,
        ),
    > {
        self.ngrams.iter().map(|ngram| {
            (
                ngram.key(&self.characters),
                ngram.probability,
                ngram.fallback,
            )
        })
    }

    /// Replaces the n-gram probabilities with estimates from the given words.
    #[cfg(feature = "train")]
    pub fn train(&mut self, corpus: &[impl AsRef<[CharacterId]>]) {
        #[derive(Default)]
        struct Counts {
            probability: u32,
            fallback: u32,
            denominator: u32,
        }

        fn update_count<T>(
            counts: &mut BTreeMap<Text, Counts>,
            key: &[CharacterId],
            update: impl FnOnce(&mut Counts) -> T,
        ) -> T {
            if let Some(count) = counts.get_mut(key) {
                update(count)
            } else {
                update(counts.entry(key.to_vec()).or_default())
            }
        }

        self.characters.clear();
        self.ngrams.clear();
        let n = self.order.get() as usize;
        if n == 0 {
            return;
        }

        let mut counts = BTreeMap::<Text, Counts>::new();
        let mut word = Vec::new();
        for text in corpus {
            word.clear();
            word.resize(n - 1, CharacterId::NULL);
            word.extend_from_slice(text.as_ref());
            word.push(CharacterId::NULL);
            for end in n..=word.len() {
                for length in (1..=n).rev() {
                    // end >= n >= length >= 1, and end <= word.len().
                    let key = &word[end - length..end];
                    let exists = update_count(&mut counts, key, |count| {
                        let exists = count.probability != 0;
                        count.probability = count.probability.saturating_add(1);
                        exists
                    });
                    let context = &word[end - length..end - 1];
                    update_count(&mut counts, context, |count| {
                        count.denominator = count.denominator.saturating_add(1);
                        count.fallback = count.fallback.saturating_add(u32::from(!exists));
                    });
                    if exists {
                        break;
                    }
                }
            }
        }

        let mut frequencies = vec![(0u32, 0u32); n];
        for (key, count) in &counts {
            let Some((_, context)) = key.split_last() else {
                continue;
            };
            if let Some((ones, twos)) = frequencies.get_mut(context.len()) {
                if count.probability == 1 {
                    *ones = ones.saturating_add(1);
                } else if count.probability == 2 {
                    *twos = twos.saturating_add(1);
                }
            }
        }

        let discounts: Vec<_> = frequencies
            .into_iter()
            .enumerate()
            .map(|(index, (ones, twos))| {
                if ones == 0 || twos == 0 {
                    eprintln!(
                        "WARNING: Setting discount[{index}] to 0.5 for lack of training data"
                    );
                    0.5
                } else {
                    f64::from(ones) / (f64::from(ones) + f64::from(twos) * 2.0)
                }
            })
            .collect();

        for (key, count) in &counts {
            let probability = key.split_last().and_then(|(_, context)| {
                let discount = discounts.get(context.len())?;
                let denominator = counts.get(context)?.denominator;
                (count.probability != 0).then(|| {
                    LogProbability::new(
                        ((f64::from(count.probability) - discount) / f64::from(denominator)).ln(),
                    )
                })
            });
            let fallback = discounts.get(key.len()).and_then(|discount| {
                (count.fallback != 0).then(|| {
                    LogProbability::new(
                        ((f64::from(count.fallback) * discount) / f64::from(count.denominator))
                            .ln(),
                    )
                })
            });
            self.push_ngram(key, probability, fallback);
        }
    }
}

#[cfg(feature = "predict")]
impl LanguageModel {
    fn lookup(&self, text: &[CharacterId], padding: usize, at_end: bool) -> Option<&Ngram> {
        let index = self
            .ngrams
            .binary_search_by(|ngram| {
                let key = ngram.key(&self.characters);
                if padding == 0 && !at_end {
                    return key.cmp(text);
                }
                let view = repeat_n(CharacterId::NULL, padding)
                    .chain(text.iter().copied())
                    .chain(at_end.then_some(CharacterId::NULL));
                key.iter().copied().cmp(view)
            })
            .ok()?;
        self.ngrams.get(index)
    }

    fn score_prefix(&self, mut text: &[CharacterId], at_end: bool, score: &mut f64) -> bool {
        let available = (self.order.get() as usize).saturating_sub(usize::from(at_end));
        text = text
            .get(text.len().saturating_sub(available)..)
            .unwrap_or_default();
        let padding = available.saturating_sub(text.len());

        for padding in (1..=padding).rev() {
            if self.score_ngram(text, padding, at_end, score) {
                return true;
            }
        }
        loop {
            if text.is_empty() && !at_end {
                return false;
            }
            if self.score_ngram(text, 0, at_end, score) {
                return true;
            }
            let Some((_, rest)) = text.split_first() else {
                return false;
            };
            text = rest;
        }
    }

    fn score_ngram(
        &self,
        text: &[CharacterId],
        padding: usize,
        at_end: bool,
        score: &mut f64,
    ) -> bool {
        if let Some(probability) = self
            .lookup(text, padding, at_end)
            .and_then(|ngram| ngram.probability)
        {
            *score += probability.get();
            return true;
        }
        let context = if at_end {
            self.lookup(text, padding, false)
        } else if let Some((_, rest)) = text.split_last() {
            self.lookup(rest, padding, false)
        } else {
            self.lookup(text, padding.saturating_sub(1), false)
        };
        if let Some(fallback) = context.and_then(|ngram| ngram.fallback) {
            *score += fallback.get();
        }
        false
    }

    fn uniform_score(&self) -> f64 {
        (1.0 / f64::from(self.vocabulary_size.get())).ln()
    }

    /// Scores a character or the end-of-word boundary at `word.len()`.
    pub fn score_single(&self, word: &[CharacterId], position: usize) -> LogProbability {
        let at_end = position == word.len();
        let end = position.saturating_add(usize::from(!at_end));
        let prefix = word.get(..end).unwrap_or_default();
        let mut score = 0.0;
        if self.order.get() == 0 || !self.score_prefix(prefix, at_end, &mut score) {
            score += self.uniform_score();
        }
        LogProbability::new(score)
    }

    /// Scores the characters in a word before its end-of-word boundary.
    pub fn score(&self, word: &[CharacterId]) -> LogProbability {
        if self.order.get() == 0 {
            let uniform = self.uniform_score();
            return LogProbability::new(word.iter().map(|_| uniform).sum());
        }

        let mut score = 0.0;
        let mut uniform = None;
        for end in 1..=word.len() {
            if let Some(prefix) = word.get(..end)
                && !self.score_prefix(prefix, false, &mut score)
            {
                score += *uniform.get_or_insert_with(|| self.uniform_score());
            }
        }
        LogProbability::new(score)
    }
}

#[cfg(all(test, any(feature = "train", feature = "predict")))]
mod tests {
    use super::*;

    #[cfg(feature = "predict")]
    #[test]
    fn word_score_includes_the_uniform_fallback_for_unseen_characters() {
        let mut model = LanguageModel::new(LanguageModelOrder::new(1));
        model.vocabulary_size = VocabularySize::new(4);
        let word = [CharacterId::new(1), CharacterId::new(2)];
        let known = 0.5_f64.ln();
        model.push_ngram(&[], None, Some(LogProbability::new(known)));
        model.push_ngram(&word[..1], Some(LogProbability::new(known)), None);

        let expected = known + known + 0.25_f64.ln();
        assert_eq!(model.score(&word).get(), expected);
        let individual: f64 = (0..word.len())
            .map(|i| model.score_single(&word, i).get())
            .sum();
        assert_eq!(individual, expected);
    }

    #[cfg(feature = "train")]
    #[test]
    fn training_learns_end_of_word_probabilities() {
        let mut model = LanguageModel::new(LanguageModelOrder::new(2));
        let word = [CharacterId::new(1), CharacterId::new(2)];
        model.train(&[word]);

        #[cfg(feature = "predict")]
        assert_eq!(model.score_single(&word, word.len()).get(), 0.5_f64.ln(),);
        let final_bigram = [word[1], CharacterId::NULL];
        assert!(
            model
                .ngrams()
                .any(|(key, probability, _)| { key == final_bigram && probability.is_some() })
        );
    }
}
