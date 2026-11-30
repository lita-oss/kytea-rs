use super::{corpus_options, descending_score, dictionary_tags, tag_count, unknown};

use crate::corpus::Corpus;
use crate::model::{Classifier, Dictionary, FeatureLookup, FeatureScore, ModelData, ModelEntry};
use crate::{
    CharacterId, Confidence, Config, DebugLevel, NgramOrder, Sentence, StringUtil, TagCount,
    TagLevel, TagText, Text, Word, invalid_data,
};

use std::io::{self, BufRead, Write};

/// Mutable analysis state for a shared KyTea model.
///
/// Newly encountered characters receive IDs local to this tokenizer. Use the
/// originating tokenizer to decode or further analyze text with those IDs.
pub struct Tokenizer<'a> {
    config: &'a Config,
    data: &'a ModelData,
    strings: StringUtil,
    scratch: Scratch,
}

#[derive(Default)]
pub(super) struct Scratch {
    types: Text,
    scores: Vec<FeatureScore>,
    ranked: Vec<(usize, Confidence)>,
    dictionary_flags: Vec<bool>,
}

impl Scratch {
    pub(super) fn prepare_types(
        &mut self,
        strings: &mut StringUtil,
        sentence: &Sentence,
    ) -> io::Result<()> {
        self.types.clear();
        strings.encode_types_into(sentence.norm(), &mut self.types)
    }
}

impl<'a> Tokenizer<'a> {
    pub(super) fn new(config: &'a Config, data: &'a ModelData, strings: StringUtil) -> Self {
        Self {
            config,
            data,
            strings,
            scratch: Scratch::default(),
        }
    }

    /// Returns the character mapper used by this tokenizer.
    pub fn strings(&mut self) -> &mut StringUtil {
        &mut self.strings
    }

    /// Segments a raw UTF-8 sentence and assigns tags at the enabled levels.
    ///
    /// Requires word segmentation to be enabled.
    pub fn tokenize(&mut self, input: &str) -> io::Result<Sentence> {
        let config = self.config;
        if !config.segment {
            return Err(invalid_data("Raw input requires word segmentation."));
        }
        let surface = self.strings.encode_str(input)?;
        let norm = self.strings.normalize(&surface)?;
        let mut sentence = Sentence::new(surface, norm);
        self.analyze_sentence(&mut sentence)?;
        Ok(sentence)
    }

    /// Analyzes an existing sentence using the configured segmentation and tag levels.
    ///
    /// Encode the sentence with [`Tokenizer::strings()`]. When word
    /// segmentation is disabled, provide its words, for example by reading
    /// an annotated sentence with
    /// [`CorpusReader::read_sentence()`](crate::corpus::CorpusReader::read_sentence).
    pub fn analyze_sentence(&mut self, sentence: &mut Sentence) -> io::Result<()> {
        analyze_sentence(
            self.config,
            self.data,
            &mut self.strings,
            sentence,
            &mut self.scratch,
        )
    }

    /// Calculates uncertain word boundaries and updates the sentence's words.
    pub fn segment(&mut self, sentence: &mut Sentence) -> io::Result<()> {
        self.scratch.prepare_types(&mut self.strings, sentence)?;
        segment(
            self.config,
            self.data,
            &self.strings,
            sentence,
            &mut self.scratch,
        )
    }

    /// Assigns candidates for the given zero-based tag level.
    pub fn tag(&mut self, sentence: &mut Sentence, level: TagLevel) -> io::Result<()> {
        self.scratch.prepare_types(&mut self.strings, sentence)?;
        tag(
            self.config,
            self.data,
            &mut self.strings,
            sentence,
            level,
            &mut self.scratch,
        )
    }

    /// Estimates candidates for one word using the subword model at this tag level.
    pub fn estimate_unknown(&mut self, word: &mut Word, level: TagLevel) -> io::Result<()> {
        unknown::estimate(
            self.config,
            self.data,
            &mut self.strings,
            &word.norm,
            &mut word.analysis,
            level,
        )
    }

    /// Analyzes a corpus with the loaded model and explicitly selected formats.
    pub fn analyze_corpus<R: BufRead, W: Write>(
        &mut self,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        analyze_corpus(
            self.config,
            self.data,
            &mut self.strings,
            input,
            output,
            &mut self.scratch,
        )
    }
}

pub(super) fn analyze_corpus(
    config: &Config,
    data: &ModelData,
    strings: &mut StringUtil,
    input: &mut impl BufRead,
    output: &mut impl Write,
    scratch: &mut Scratch,
) -> io::Result<()> {
    let mut options = corpus_options(config);
    options.num_tags = config.num_tags;
    let corpus = Corpus::new(config.input_format, options, strings)?;
    let mut reader = corpus.reader(input);
    if !config.tag {
        options.num_tags = TagCount::default();
    }
    options.do_tag = config.tag_levels();
    options.unknown_tag = &config.unknown_tag;
    let mut writer = Corpus::new(config.output_format, options, strings)?;

    let mut sentence = Sentence::default();
    while reader.read_sentence_into(strings, &mut sentence)? {
        analyze_sentence(config, data, strings, &mut sentence, scratch)?;
        writer.write_sentence(output, strings, &sentence, Confidence::ZERO)?;
    }
    output.flush()
}

pub(super) fn analyze_sentence(
    config: &Config,
    data: &ModelData,
    strings: &mut StringUtil,
    sentence: &mut Sentence,
    scratch: &mut Scratch,
) -> io::Result<()> {
    if !config.segment && (!config.tag || tag_count(config) == 0) {
        return Ok(());
    }
    scratch.prepare_types(strings, sentence)?;
    if config.segment {
        segment(config, data, strings, sentence, scratch)?;
    }
    for level in (0..tag_count(config))
        .map(TagLevel::new)
        .filter(|&level| config.does_tag(level))
    {
        tag(config, data, strings, sentence, level, scratch)?;
    }
    Ok(())
}

pub(super) fn segment(
    config: &Config,
    data: &ModelData,
    strings: &StringUtil,
    sentence: &mut Sentence,
    scratch: &mut Scratch,
) -> io::Result<()> {
    let model = data
        .segmenter
        .as_ref()
        .ok_or_else(|| invalid_data("This model cannot be used for word segmentation."))?;
    if sentence.norm().is_empty() {
        return Ok(());
    }
    let lookup = model
        .lookup()
        .ok_or_else(|| invalid_data("Missing word segmentation feature lookup"))?;
    let scores = &mut scratch.scores;
    scores.clear();
    scores.resize(sentence.norm().len().saturating_sub(1), bias(lookup, 0));

    FeatureLookup::add_ngram_scores(
        lookup.char_dict.as_ref(),
        sentence.norm(),
        config.char_window,
        scores,
    );
    FeatureLookup::add_ngram_scores(
        lookup.type_dict.as_ref(),
        &scratch.types,
        config.type_window,
        scores,
    );
    if let Some(dictionary) = &data.dictionary {
        lookup.add_dictionary_scores_with(
            dictionary.matches(sentence.norm()),
            dictionary.num_dicts,
            config.dictionary_order,
            scores,
            &mut scratch.dictionary_flags,
        );
    }

    let probabilistic = Classifier::is_probabilistic(model.solver());
    if !config.segmentation_constraint.is_empty() {
        for (pair, score) in sentence.norm().windows(2).zip(scores.iter_mut()) {
            if let [first, second] = pair {
                let kind = strings.type_code(*first)?;
                if config.segmentation_constraint.contains(&kind)
                    && kind == strings.type_code(*second)?
                {
                    *score = if probabilistic {
                        FeatureScore::ZERO
                    } else {
                        FeatureScore::new((-100_i16).into())
                    };
                }
            }
        }
    }
    if !(scores.len()..=sentence.norm().len()).contains(&sentence.ws_confs.len()) {
        return Err(invalid_data(
            "Word boundary count does not match normalized text",
        ));
    }
    for (confidence, &score) in sentence.ws_confs.iter_mut().zip(scores.iter()) {
        if confidence.get().abs() <= config.confidence.get() {
            let score = score.as_f64() * model.multiplier().get();
            let score = if probabilistic {
                let probability = 1.0 / (1.0 + (-score.abs()).exp());
                if score > 0.0 {
                    probability
                } else {
                    -probability
                }
            } else {
                score
            };
            *confidence = Confidence::new(score);
        }
    }
    sentence.refresh_boundaries(config.confidence)?;
    for word in sentence.words_mut() {
        word.analysis.unknown = find_word(data.dictionary.as_ref(), word.norm).is_none();
    }
    Ok(())
}

pub(super) fn tag(
    config: &Config,
    data: &ModelData,
    strings: &mut StringUtil,
    sentence: &mut Sentence,
    level: TagLevel,
    scratch: &mut Scratch,
) -> io::Result<()> {
    let (characters, words) = sentence.word_views_mut();
    let types = &scratch.types;
    let scores = &mut scratch.scores;
    let ranked = &mut scratch.ranked;
    let char_window = NgramOrder::new(config.char_window.get());
    let type_window = NgramOrder::new(config.type_window.get());
    let global = data
        .global_tags
        .get(level.get())
        .filter(|tags| !tags.is_empty());
    let mut position = 0usize;

    for (index, word) in words.enumerate() {
        let start = position;
        position = position.saturating_add(word.norm.len());
        let end = position;

        if word
            .analysis
            .tag(level)
            .is_some_and(|(_, score)| score.get().abs() > config.confidence.get())
        {
            continue;
        }
        let entry = find_word(data.dictionary.as_ref(), word.norm);
        word.analysis.unknown = entry.is_none();
        let (candidates, model) = if let Some(tags) = global {
            let model = data.global_models.get(level.get()).and_then(Option::as_ref);
            (Some(tags), model)
        } else if let Some(entry) = entry.and_then(|entry| entry.levels().get(level.get())) {
            (Some(&entry.tags), entry.model.as_ref())
        } else {
            (None, None)
        };

        if let Some(candidates) = candidates.filter(|candidates| !candidates.is_empty()) {
            let solver = model.map_or(config.solver, Classifier::solver);
            let probabilistic = Classifier::is_probabilistic(solver);
            if let Some((model, lookup)) =
                model.and_then(|model| model.lookup().map(|lookup| (model, lookup)))
            {
                scores.clear();
                scores.resize(model.weight_count(), FeatureScore::ZERO);
                FeatureLookup::add_tag_ngrams(
                    characters,
                    lookup.char_dict.as_ref(),
                    scores,
                    char_window,
                    start,
                    end,
                );
                FeatureLookup::add_tag_ngrams(
                    types,
                    lookup.type_dict.as_ref(),
                    scores,
                    type_window,
                    start,
                    end,
                );
                if global.is_some()
                    && let Some(surface) = characters.get(start..end)
                    && let Some(type_word) = types.get(start..end)
                {
                    lookup.add_self_weights(surface, scores, 0);
                    lookup.add_self_weights(type_word, scores, 1);
                    lookup.add_tag_dictionary_weights(
                        dictionary_tags(data.dictionary.as_ref(), surface, level),
                        scores,
                    );
                }
                for (index, score) in scores.iter_mut().enumerate() {
                    if let Some(&weight) = lookup.biases.get(index) {
                        *score = score.add_weight(weight);
                    }
                }
                if let [score] = scores.as_slice() {
                    scores.push(if probabilistic {
                        score.negate()
                    } else {
                        FeatureScore::ZERO
                    });
                }
                if model.labels().len() != scores.len() {
                    return Err(invalid_data("Tag labels do not match the score columns"));
                }

                ranked.clear();
                for (&label, score) in model.labels().iter().zip(scores.iter()) {
                    let index = usize::try_from(label.get())
                        .ok()
                        .and_then(|index| index.checked_sub(1))
                        .filter(|&index| index < candidates.len())
                        .ok_or_else(|| invalid_data("Tag label is outside the candidate list"))?;
                    ranked.push((
                        index,
                        Confidence::new(score.as_f64() * model.multiplier().get()),
                    ));
                }
                ranked.sort_unstable_by(|a, b| {
                    descending_score(a.1.get(), b.1.get()).then_with(|| a.0.cmp(&b.0))
                });
                if probabilistic {
                    normalize_tag_scores(ranked)?;
                } else if let Some(&(_, runner_up)) = ranked.get(1) {
                    for (_, score) in &mut *ranked {
                        *score = Confidence::new(score.get() - runner_up.get());
                    }
                }
                if let Some(limit) = config.tag_limit.limit() {
                    ranked.truncate(limit.get() as usize);
                }
                let tags = word.analysis.candidates_mut(level)?;
                tags.clear();
                tags.extend(ranked.iter().map(|&(index, score)| {
                    // Each index came from scores, which was checked against candidates.
                    (TagText::from(candidates[index].as_slice()), score)
                }));
            } else if let Some(candidate) = candidates.first() {
                let score = if probabilistic { 1.0 } else { 100.0 };
                word.analysis.set_tag(
                    level,
                    (TagText::from(candidate.as_slice()), Confidence::new(score)),
                )?;
            }
        } else if config.estimate_unknown {
            unknown::estimate(config, data, strings, word.norm, word.analysis, level)?;
            if config.debug >= DebugLevel::DETAILED {
                eprintln!(
                    "Tag {} ({}->UNK)",
                    index.saturating_add(1),
                    String::from_utf8_lossy(&strings.decode(word.surface)?)
                );
            }
        }
        if word.analysis.tag(level).is_none() && !config.default_tag.is_empty() {
            word.analysis.set_tag(
                level,
                (strings.encode_tag(&config.default_tag)?, Confidence::ZERO),
            )?;
        }
        if let Some(limit) = config.tag_limit.limit() {
            word.analysis.limit_tags(level, limit.get() as usize);
        }
    }
    Ok(())
}

fn normalize_tag_scores(ranked: &mut [(usize, Confidence)]) -> io::Result<()> {
    let Some(&(_, maximum)) = ranked.first() else {
        return Ok(());
    };
    let maximum = maximum.get();
    if maximum.is_nan() {
        return Err(invalid_data("Tag classifier produced no valid scores"));
    }
    let mut sum = 0.0;
    for (_, score) in &mut *ranked {
        let value = score.get();
        let weight = if value == maximum {
            1.0
        } else if value.is_nan() || !maximum.is_finite() {
            0.0
        } else {
            (value - maximum).exp()
        };
        *score = Confidence::new(weight);
        sum += weight;
    }
    for (_, score) in ranked {
        *score = Confidence::new(score.get() / sum);
    }
    Ok(())
}

fn bias(lookup: &FeatureLookup, index: usize) -> FeatureScore {
    lookup
        .biases
        .get(index)
        .copied()
        .map_or(FeatureScore::ZERO, FeatureScore::from)
}

fn find_word<'a>(
    dictionary: Option<&'a Dictionary<ModelEntry>>,
    word: &[CharacterId],
) -> Option<&'a ModelEntry> {
    dictionary?.find(word)
}
