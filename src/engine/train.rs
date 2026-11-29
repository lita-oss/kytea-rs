use super::features::{Examples, TrainingFeatures, Vocabulary};
use super::{KyTea, corpus_options, dictionary_tags, open_input, tag_count, unknown};

use crate::corpus::{Corpus, CorpusFormat};
use crate::linear::Random;
use crate::model::{
    Classifier, Dictionary, DictionaryCount, DictionaryId, DictionaryMask, ModelEntry, ProbEntry,
};
use crate::{
    CharacterId, ClassLabel, Confidence, Config, DebugLevel, FeatureId, ModelFormat, NgramOrder,
    NgramWindow, Sentence, StringUtil, TagCount, TagLevel, Text, invalid_data,
};

use std::cell::RefCell;
use std::fmt::Write as _;
use std::io::{self, BufReader};
use std::iter;
use std::ops::Range;
use std::path::PathBuf;

thread_local! {
    static TRAINING_RANDOM: RefCell<Random> = RefCell::new(Random::default());
}

impl KyTea {
    /// Trains the configured models and writes them to the configured model path.
    pub fn train(&mut self) -> io::Result<()> {
        let path = self.config.model_path().to_owned();
        if path.as_os_str().is_empty() {
            return Err(invalid_data(
                "An output model file must be specified when training (--model)",
            ));
        }
        if !matches!(
            self.config.model_format,
            ModelFormat::BINARY | ModelFormat::TEXT
        ) {
            return Err(invalid_data("Illegal model format"));
        }
        self.replace_training_model(|tea, dictionary_count| {
            tea.fit_configured(dictionary_count)?;
            tea.write_model(path)
        })
    }

    /// Trains from the configured corpus and feature files and prepares the model for prediction.
    ///
    /// Writes a feature cache if configured. Use [`Self::write_model()`] or
    /// [`Self::write_model_to()`] to save the model.
    pub fn train_model(&mut self) -> io::Result<()> {
        self.replace_training_model(|tea, dictionary_count| {
            tea.fit_configured(dictionary_count)?;
            tea.build_feature_lookups()
        })
    }

    /// Trains from borrowed annotated sentences and prepares the model for prediction.
    ///
    /// Use [`Self::strings()`] to encode the surface text and tags and normalize
    /// the surface text. Build annotated sentences with [`Sentence::from_words()`]
    /// or read them with [`CorpusReader::read_sentence()`](crate::corpus::CorpusReader::read_sentence).
    /// Training uses configured dictionaries and subword dictionaries. It skips
    /// the corpus and feature cache paths. Use [`Self::write_model_to()`] to save
    /// the model to a stream.
    ///
    /// ```
    /// use kytea_rs::corpus::Corpus;
    /// use kytea_rs::{CorpusFormat, CorpusOptions, KyTea, TagLevel};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let mut kytea = KyTea::default();
    /// let data = "猫/名詞 が/助詞 好き/形状詞\n猫/名詞 が/助詞 見える/動詞\n";
    /// let corpus = Corpus::new(CorpusFormat::Full, CorpusOptions::default(), kytea.strings())?;
    /// let mut reader = corpus.reader(data.as_bytes());
    /// let mut sentences = Vec::new();
    /// while let Some(sentence) = reader.read_sentence(kytea.strings())? {
    ///     sentences.push(sentence);
    /// }
    ///
    /// kytea.train_from_sentences(&sentences)?;
    /// let mut tokenizer = kytea.tokenizer();
    /// let prediction = tokenizer.tokenize("猫が好き")?;
    /// let word = prediction.words().next().unwrap();
    /// let (tag, _) = word.analysis.tag(TagLevel::FIRST).unwrap();
    /// assert_eq!(tokenizer.strings().decode(tag)?, "名詞".as_bytes());
    /// # Ok(())
    /// # }
    /// ```
    pub fn train_from_sentences(&mut self, sentences: &[Sentence]) -> io::Result<()> {
        self.replace_training_model(|tea, dictionary_count| {
            let mut features = TrainingFeatures::default();
            let mut max_tags = tag_count(&tea.config);
            for sentence in sentences {
                collect_vocabulary(&mut features.vocabulary, sentence, &mut max_tags);
            }
            let sentences = sentences.iter().filter(|sentence| {
                has_boundary_confidence(sentence)
                    || sentence.words().any(|word| word.analysis.is_certain)
            });
            tea.fit_model(sentences, features, max_tags, dictionary_count)?;
            tea.build_feature_lookups()
        })
    }

    fn replace_training_model(
        &mut self,
        fit: impl FnOnce(&mut Self, DictionaryCount) -> io::Result<()>,
    ) -> io::Result<()> {
        let dictionary_count = DictionaryCount::new(
            u8::try_from(self.config.dictionaries.len())
                .ok()
                .filter(|&count| count <= 8)
                .ok_or_else(|| invalid_data("The maximum number of training dictionaries is 8"))?,
        );
        let old_model = std::mem::take(&mut self.data);
        let old_tag_count = self.config.num_tags;
        if let Err(error) = fit(self, dictionary_count) {
            self.data = old_model;
            self.config.num_tags = old_tag_count;
            return Err(error);
        }
        Ok(())
    }

    fn fit_configured(&mut self, dictionary_count: DictionaryCount) -> io::Result<()> {
        if self.config.corpora.is_empty() && self.config.feature_input.as_os_str().is_empty() {
            return Err(invalid_data(concat!(
                "Provide a training corpus (--full, --tokenized, --partial, or --probability) ",
                "or a feature cache (--feature-input)."
            )));
        }
        let mut features = if self.config.feature_input.as_os_str().is_empty() {
            TrainingFeatures::default()
        } else {
            if self.config.debug >= DebugLevel::PROGRESS {
                eprint!(
                    "Loading features from {}...",
                    self.config.feature_input.display()
                );
            }
            let features = TrainingFeatures::read(&self.config.feature_input, &mut self.strings)?;
            if self.config.debug >= DebugLevel::PROGRESS {
                eprintln!(" done!");
            }
            features
        };
        self.config.num_tags = self.config.num_tags.max(features.tag_count);
        if !self.config.feature_output.as_os_str().is_empty() {
            features.open_output(&self.config.feature_output)?;
        }

        let (sentences, max_tags) = self.read_training_corpora(&mut features.vocabulary)?;
        self.fit_model(sentences.iter(), features, max_tags, dictionary_count)
    }

    fn fit_model<'s>(
        &mut self,
        sentences: impl Iterator<Item = &'s Sentence> + Clone,
        mut features: TrainingFeatures,
        max_tags: usize,
        dictionary_count: DictionaryCount,
    ) -> io::Result<()> {
        self.config.num_tags = u32::try_from(max_tags)
            .map(TagCount::new)
            .map_err(|_| invalid_data("Too many tag levels"))?;
        scan_dictionaries(
            &self.config,
            &mut self.strings,
            &self.config.dictionaries,
            &mut features.vocabulary,
            true,
        )?;
        features.dictionary_count = features.dictionary_count.max(dictionary_count);
        if features.examples.is_empty() && sentences.clone().next().is_none() {
            return Err(invalid_data("There were no sentences in the training data"));
        }
        if features.vocabulary.is_empty() {
            return Err(invalid_data(
                "There were sentences in the training data, but no words were found",
            ));
        }

        features.tag_count = self.config.num_tags;
        features.write_vocabulary(&self.strings)?;
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!("Building dictionary index ");
        }
        let vocabulary = std::mem::take(&mut features.vocabulary);
        self.data.dictionary = Some(Dictionary::build_ordered_words(
            vocabulary.into_iter(),
            features.dictionary_count,
            |entry, word| entry.word = word,
        )?);
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!("done!");
        }

        // The original uses one rand() sequence across successive training calls.
        TRAINING_RANDOM.with(|random| {
            let mut random = random
                .try_borrow_mut()
                .map_err(|_| invalid_data("KyTea training is already active"))?;
            if self.config.segment {
                self.train_segmenter(sentences.clone(), &mut features, &mut random)?;
            }

            if self.config.tag {
                let count = tag_count(&self.config);
                self.data.global_tags.resize_with(count, Vec::new);
                self.data.global_models.resize_with(count, || None);
                for level in (0..count).map(TagLevel::new) {
                    if self.config.is_global(level) {
                        self.train_global(level, sentences.clone(), &mut features, &mut random)?;
                    } else {
                        self.train_local(level, sentences.clone(), &mut features, &mut random)?;
                        if !self.config.subword_dictionaries.is_empty() {
                            self.train_unknown(level)?;
                        }
                    }
                }
            }

            Ok::<_, io::Error>(())
        })?;

        features.close_output()
    }

    fn read_training_corpora(
        &mut self,
        vocabulary: &mut Vocabulary,
    ) -> io::Result<(Vec<Sentence>, usize)> {
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!("Scanning dictionaries and corpora for vocabulary");
        }
        let mut sentences = Vec::new();
        let mut max_tags = tag_count(&self.config);
        let mut options = corpus_options(&self.config);
        options.num_tags = self.config.num_tags;

        for (path, format) in &self.config.corpora {
            if self.config.debug >= DebugLevel::PROGRESS {
                eprint!("Reading corpus from {} ", path.display());
            }
            let corpus = Corpus::new(*format, options, &mut self.strings)?;
            let mut input = corpus.reader(BufReader::new(open_input(path)?));
            let mut lines = LineCount::new(0);
            while let Some(sentence) = input.read_sentence(&mut self.strings)? {
                lines = LineCount::new(lines.get().wrapping_add(1));
                if collect_vocabulary(vocabulary, &sentence, &mut max_tags)
                    || has_boundary_confidence(&sentence)
                {
                    sentences.push(sentence);
                }
            }
            report_lines(&self.config, lines, "lines");
        }
        Ok((sentences, max_tags))
    }

    fn train_segmenter<'s>(
        &mut self,
        sentences: impl Iterator<Item = &'s Sentence>,
        features: &mut TrainingFeatures,
        random: &mut Random,
    ) -> io::Result<()> {
        let key = self.strings.encode(b"WS")?;
        let mut examples = features.examples.remove(&key).unwrap_or_default();
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!("Creating word segmentation features ");
        }
        let dictionary = self.data.dictionary.as_ref();
        let dictionary_count =
            dictionary.map_or_else(DictionaryCount::default, |dict| dict.num_dicts);
        let order = usize::from(self.config.dictionary_order.get());

        let mut dictionary_features = Vec::new();
        for dict in 0..dictionary_count.get() {
            for position in ['L', 'I', 'R'] {
                for length in 1..=order {
                    let name = self
                        .strings
                        .encode(format!("D{dict}{position}{length}").as_bytes())?;
                    dictionary_features.push(examples.classifier.map_feature(&name));
                }
            }
        }
        let (char_prefixes, type_prefixes) = feature_prefixes(&self.config, &mut self.strings)?;

        let mut active = BoundaryDictionaryFeatures::default();
        let mut types = Text::new();
        let mut name = Text::new();
        for (index, sentence) in sentences.enumerate() {
            if index.wrapping_add(1) % 1000 == 0 {
                eprint!(".");
            }

            active.reset(sentence.ws_confs.len(), dictionary_features.len())?;
            if let Some(dictionary) = dictionary
                && dictionary.num_dicts.get() != 0
                && order != 0
            {
                boundary_dictionary_features(dictionary, sentence.norm(), order, &mut active);
            }

            types.clear();
            self.strings
                .encode_types_into(sentence.norm(), &mut types)?;
            for (boundary, &confidence) in sentence.ws_confs.iter().enumerate() {
                let trainable = confidence.get().abs() > self.config.confidence.get();
                if !trainable {
                    continue;
                }

                examples.features.extend(
                    active
                        .at(boundary)
                        .filter_map(|offset| dictionary_features.get(offset).copied())
                        .filter(|id| id.nonzero().is_some()),
                );
                let mut row = FeatureRow::new(&mut examples, &mut name);
                let pivot = boundary.saturating_add(1);
                row.add_boundary_ngrams(
                    sentence.norm(),
                    &char_prefixes,
                    self.config.char_order,
                    pivot,
                );
                row.add_boundary_ngrams(&types, &type_prefixes, self.config.type_order, pivot);
                examples.finish_row(ClassLabel::new(if confidence.get() > 1.0 { 1 } else { -1 }));
            }
        }
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!(" done!");
            eprint!("Building classifier ");
        }

        train_examples(&self.config, &mut examples, random)?;
        features.write_examples(&self.strings, &key, &examples)?;
        examples.classifier.clear_old_feature_names();
        self.data.segmenter = Some(examples.classifier);
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!(" done!");
        }
        Ok(())
    }

    fn train_global<'s>(
        &mut self,
        level: TagLevel,
        sentences: impl Iterator<Item = &'s Sentence>,
        features: &mut TrainingFeatures,
        random: &mut Random,
    ) -> io::Result<()> {
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!(
                "Creating tagging features (tag {}) ",
                level.get().saturating_add(1)
            );
        }
        let (char_prefixes, type_prefixes) = feature_prefixes(&self.config, &mut self.strings)?;
        let key = self.strings.encode(format!("T {level} G").as_bytes())?;
        let mut examples = features.examples.remove(&key).unwrap_or_default();
        let self_char = self.strings.encode(b"SX")?;
        let self_type = self.strings.encode(b"ST")?;
        let mut types = Text::new();
        let mut name = Text::new();
        let mut dict_name = String::new();

        for sentence in sentences {
            types.clear();
            self.strings
                .encode_types_into(sentence.norm(), &mut types)?;
            let mut end = 0usize;
            for word in sentence.words() {
                let start = end;
                end = start.saturating_add(word.norm.len());
                let Some((tag, _)) = word
                    .analysis
                    .tag(level)
                    .filter(|(_, score)| *score > self.config.confidence)
                else {
                    continue;
                };
                let label = match examples
                    .tags
                    .iter()
                    .position(|candidate| candidate == tag.as_slice())
                {
                    Some(index) => index,
                    None => {
                        let index = examples.tags.len();
                        examples.tags.push(tag.to_vec());
                        index
                    }
                };
                let mut row = FeatureRow::new(&mut examples, &mut name);
                row.add_tag_ngrams(
                    sentence.norm(),
                    &char_prefixes,
                    self.config.char_order,
                    start..end,
                );
                row.add_tag_ngrams(&types, &type_prefixes, self.config.type_order, start..end);
                row.add_self_feature(&self_char, word.norm);
                let word_types = types
                    .get(start..end)
                    .ok_or_else(|| invalid_data("Word span exceeds the sentence types"))?;
                row.add_self_feature(&self_type, word_types);

                let mut matches =
                    dictionary_tags(self.data.dictionary.as_ref(), word.norm, level).peekable();
                if matches.peek().is_none() {
                    row.add_encoded(&mut self.strings, "UNK")?;
                } else {
                    for (dict, tag) in matches {
                        dict_name.clear();
                        write!(dict_name, "D{}T{}", dict.get(), tag.get())
                            .map_err(io::Error::other)?;
                        row.add_encoded(&mut self.strings, &dict_name)?;
                    }
                }
                let label = label
                    .checked_add(1)
                    .and_then(|label| i32::try_from(label).ok())
                    .ok_or_else(|| invalid_data("Too many global tag classes"))?;
                examples.finish_row(ClassLabel::new(label));
            }
        }
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!("done!");
            eprint!("Training global tag classifiers ");
        }

        train_examples(&self.config, &mut examples, random)?;
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!(
                "done with {} labels and {} features!",
                examples.tags.len(),
                examples.classifier.feature_count(),
            );
        }
        features.write_examples(&self.strings, &key, &examples)?;
        examples.classifier.clear_old_feature_names();
        if let Some(tags) = self.data.global_tags.get_mut(level.get()) {
            *tags = examples.tags;
        }
        if let Some(model) = self.data.global_models.get_mut(level.get()) {
            *model = Some(examples.classifier);
        }
        Ok(())
    }

    fn train_local<'s>(
        &mut self,
        level: TagLevel,
        sentences: impl Iterator<Item = &'s Sentence>,
        features: &mut TrainingFeatures,
        random: &mut Random,
    ) -> io::Result<()> {
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!(
                "Creating tagging features (tag {}) ",
                level.get().saturating_add(1)
            );
        }
        let prefix = self.strings.encode(format!("T {level} L ").as_bytes())?;
        let (char_prefixes, type_prefixes) = feature_prefixes(&self.config, &mut self.strings)?;
        let Some(dictionary) = &mut self.data.dictionary else {
            return Ok(());
        };
        let write_features = features.has_output();
        let mut key = Text::new();

        for entry in &dictionary.entries {
            if let Some(tag_level) = entry
                .levels()
                .get(level.get())
                .filter(|tag_level| tag_level.tags.len() > 1 || write_features)
            {
                concatenate_into(&mut key, &prefix, &entry.word);
                match features.examples.get_mut(&key) {
                    Some(examples) if write_features => {
                        examples.tags.clone_from(&tag_level.tags);
                    }
                    Some(_) => {}
                    None => {
                        let mut examples = Examples::default();
                        if write_features {
                            examples.tags.clone_from(&tag_level.tags);
                        }
                        features.examples.insert(key.clone(), examples);
                    }
                }
            }
        }

        let mut types = Text::new();
        let mut name = Text::new();
        for sentence in sentences {
            types.clear();
            self.strings
                .encode_types_into(sentence.norm(), &mut types)?;
            let mut end = 0usize;
            for word in sentence.words() {
                let start = end;
                end = start.saturating_add(word.norm.len());
                let Some((tag, _)) = word
                    .analysis
                    .tag(level)
                    .filter(|(_, score)| *score > self.config.confidence)
                else {
                    continue;
                };
                concatenate_into(&mut key, &prefix, word.norm);
                if let Some(examples) = features.examples.get_mut(&key)
                    && let Some(entry) = dictionary.find(word.norm)
                    && let Some(label) = entry.tag_id(tag, level)
                {
                    let mut row = FeatureRow::new(examples, &mut name);
                    row.add_tag_ngrams(
                        sentence.norm(),
                        &char_prefixes,
                        self.config.char_order,
                        start..end,
                    );
                    row.add_tag_ngrams(&types, &type_prefixes, self.config.type_order, start..end);
                    let label = i32::try_from(label.get())
                        .map_err(|_| invalid_data("Too many local tag classes"))?;
                    examples.finish_row(ClassLabel::new(label));
                }
            }
        }
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!("done!");
            eprint!("Training local tag classifiers ");
        }

        for entry in &mut dictionary.entries {
            if !entry
                .levels()
                .get(level.get())
                .is_some_and(|tag_level| tag_level.tags.len() > 1 || write_features)
            {
                continue;
            }
            concatenate_into(&mut key, &prefix, &entry.word);
            // The level was found above and the entry has not changed.
            let tag_level = &mut entry.levels_mut()[level.get()];
            let mut examples = features
                .examples
                .remove(&key)
                .ok_or_else(|| invalid_data("FATAL: Unbuilt model in entry table"))?;
            train_examples(&self.config, &mut examples, random)?;
            if let [label] = examples.classifier.labels() {
                let index = label.get().wrapping_sub(1) as usize;
                if index < tag_level.tags.len() {
                    // The bounds check also proves that index zero exists.
                    tag_level.tags.swap(0, index);
                    if index < tag_level.tag_in_dicts.len() {
                        tag_level.tag_in_dicts.swap(0, index);
                    }
                }
            }
            features.write_examples(&self.strings, &key, &examples)?;
            examples.classifier.clear_old_feature_names();
            tag_level.model = Some(examples.classifier);
        }
        features.examples.retain(|key, _| !key.starts_with(&prefix));
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!("done!");
        }
        Ok(())
    }

    fn train_unknown(&mut self, level: TagLevel) -> io::Result<()> {
        if self.data.subwords.is_none() {
            let mut vocabulary = Vocabulary::new();
            scan_dictionaries(
                &self.config,
                &mut self.strings,
                &self.config.subword_dictionaries,
                &mut vocabulary,
                false,
            )?;
            let entries = vocabulary
                .into_iter()
                .map(|(word, entry)| (word, ProbEntry::from_model_entry(entry)));
            self.data.subwords = Some(Dictionary::build_ordered_words(
                entries,
                DictionaryCount::default(),
                |entry, word| entry.word = word,
            )?);
        }
        if let (Some(dictionary), Some(subwords)) = (&self.data.dictionary, &mut self.data.subwords)
            && let Some(model) = unknown::train(&self.config, dictionary, subwords, level)?
        {
            if self.data.language_models.len() <= level.get() {
                self.data
                    .language_models
                    .resize_with(level.get().saturating_add(1), || None);
            }
            if let Some(slot) = self.data.language_models.get_mut(level.get()) {
                *slot = Some(model);
            }
        }
        Ok(())
    }
}

fn train_examples(config: &Config, examples: &mut Examples, random: &mut Random) -> io::Result<()> {
    let (classifier, rows, labels) = examples.training_data();
    classifier.train_rows(
        rows,
        labels,
        config.bias,
        config.solver,
        config.epsilon,
        config.cost,
        random,
    )
}

fn collect_vocabulary(
    vocabulary: &mut Vocabulary,
    sentence: &Sentence,
    max_tags: &mut usize,
) -> bool {
    let mut certain = false;
    for word in sentence.words().filter(|word| word.analysis.is_certain) {
        let tags = word.analysis.tags();
        *max_tags = (*max_tags).max(tags.len());
        if tags.len() == 0 {
            add_tag(vocabulary, word.norm, TagLevel::FIRST, None, None);
        }
        for (level, tags) in tags.enumerate() {
            if let Some((tag, _)) = tags.first() {
                add_tag(vocabulary, word.norm, TagLevel::new(level), Some(tag), None);
            }
        }
        certain = true;
    }
    certain
}

fn has_boundary_confidence(sentence: &Sentence) -> bool {
    sentence
        .ws_confs
        .iter()
        .any(|&score| score != Confidence::ZERO)
}

fn add_tag(
    vocabulary: &mut Vocabulary,
    word: &[CharacterId],
    level: TagLevel,
    tag: Option<&[CharacterId]>,
    dictionary: Option<DictionaryId>,
) {
    let level = level.get();
    let entry = if let Some(entry) = vocabulary.get_mut(word) {
        entry
    } else {
        let mut entry = ModelEntry::new(Text::new());
        entry.set_num_tags(level.saturating_add(1));
        vocabulary.entry(word.to_vec()).or_insert(entry)
    };
    if let Some(dictionary) = dictionary {
        entry.in_dict.insert(dictionary);
    }

    let Some(tag) = tag else { return };
    if entry.levels().len() <= level {
        entry.set_num_tags(level.saturating_add(1));
    }
    if let Some(level) = entry.levels_mut().get_mut(level) {
        if let Some((_, mask)) = level
            .tags
            .iter()
            .zip(&mut level.tag_in_dicts)
            .find(|(candidate, _)| *candidate == tag)
        {
            if let Some(dictionary) = dictionary {
                mask.insert(dictionary);
            }
        } else {
            let mut mask = DictionaryMask::EMPTY;
            if let Some(dictionary) = dictionary {
                mask.insert(dictionary);
            }
            level.tags.push(tag.to_vec());
            level.tag_in_dicts.push(mask);
        }
    }
}

fn scan_dictionaries(
    config: &Config,
    strings: &mut StringUtil,
    paths: &[PathBuf],
    vocabulary: &mut Vocabulary,
    save_ids: bool,
) -> io::Result<()> {
    let mut options = corpus_options(config);
    options.num_tags = config.num_tags;
    for (index, path) in paths.iter().enumerate() {
        if config.debug >= DebugLevel::PROGRESS {
            eprint!("Reading dictionary from {} ", path.display());
        }
        let corpus = Corpus::new(CorpusFormat::Full, options, strings)?;
        let mut input = corpus.reader(BufReader::new(open_input(path)?));
        let mut lines = LineCount::new(0);
        let dictionary = save_ids.then(|| DictionaryId::new(index as u8));
        while let Some(sentence) = input.read_sentence(strings)? {
            lines = LineCount::new(lines.get().wrapping_add(1));
            let mut words = sentence.words();
            let word = if words.len() == 1 { words.next() } else { None };
            let Some(word) = word else {
                let mut text = Vec::new();
                for (index, word) in words.enumerate() {
                    if index != 0 {
                        text.extend_from_slice(b" --- ");
                    }
                    strings.write_text(&mut text, word.surface)?;
                }
                return Err(invalid_data(format!(
                    "Badly formatted dictionary entry (too many or too few words '{}')",
                    String::from_utf8_lossy(&text)
                )));
            };
            for (level, tags) in word.analysis.tags().enumerate() {
                if let Some((tag, _)) = tags.first() {
                    add_tag(
                        vocabulary,
                        word.norm,
                        TagLevel::new(level),
                        Some(tag),
                        dictionary,
                    );
                }
            }
            if word.analysis.tags().len() == 0 {
                add_tag(vocabulary, word.norm, TagLevel::FIRST, None, dictionary);
            }
        }
        report_lines(config, lines, "entries");
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct LineCount(u32);

impl LineCount {
    const fn new(value: u32) -> Self {
        Self(value)
    }

    const fn get(self) -> u32 {
        self.0
    }
}

fn report_lines(config: &Config, lines: LineCount, unit: &str) {
    if config.debug >= DebugLevel::PROGRESS {
        if lines.get() > 0 {
            eprintln!(" done ({} {unit})", lines.get());
        } else {
            eprintln!(" WARNING - empty training data specified.");
        }
    }
}

pub(super) fn feature_prefixes(
    config: &Config,
    strings: &mut StringUtil,
) -> io::Result<(Vec<Text>, Vec<Text>)> {
    fn prefixes(
        strings: &mut StringUtil,
        name: char,
        window: NgramWindow,
    ) -> io::Result<Vec<Text>> {
        let window = i16::from(window.get());
        // A byte-sized window keeps its signed endpoints within i16.
        (1 - window..=window)
            .map(|offset| strings.encode(format!("{name}{offset}").as_bytes()))
            .collect()
    }

    Ok((
        prefixes(strings, 'X', config.char_window)?,
        prefixes(strings, 'T', config.type_window)?,
    ))
}

fn boundary_dictionary_features(
    dictionary: &Dictionary<ModelEntry>,
    text: &[CharacterId],
    order: usize,
    active: &mut BoundaryDictionaryFeatures,
) {
    let positions = order.saturating_mul(3);
    let end_index = text.len().saturating_sub(1);
    for (end, entry) in dictionary
        .matches(text)
        .filter(|(_, entry)| entry.in_dict != DictionaryMask::EMPTY)
    {
        let length = entry.word.len();
        let Some(start) = end.saturating_add(1).checked_sub(length) else {
            continue;
        };
        let label = length.min(order).saturating_sub(1);
        for dict in (0..dictionary.num_dicts.get())
            .map(DictionaryId::new)
            .filter(|&dict| entry.is_in_dict(dict))
        {
            let offset = usize::from(dict.get())
                .saturating_mul(positions)
                .saturating_add(label);
            let feature = |position: usize| offset.saturating_add(position.saturating_mul(order));
            if let Some(left) = start.checked_sub(1) {
                active.insert(left, feature(0));
            }
            if end < end_index {
                active.insert(end, feature(2));
            }
            let internal = feature(1);
            for middle in start..end {
                active.insert(middle, internal);
            }
        }
    }
}

#[derive(Default)]
struct BoundaryDictionaryFeatures {
    words: Vec<u64>,
    stride: usize,
}

impl BoundaryDictionaryFeatures {
    const WIDTH: usize = u64::BITS as usize;

    fn reset(&mut self, boundaries: usize, feature_count: usize) -> io::Result<()> {
        self.stride = feature_count.div_ceil(Self::WIDTH);
        let len = boundaries
            .checked_mul(self.stride)
            .ok_or_else(|| invalid_data("Too many boundary dictionary features"))?;
        self.words.clear();
        self.words.try_reserve(len).map_err(io::Error::other)?;
        self.words.resize(len, 0);
        Ok(())
    }

    fn insert(&mut self, boundary: usize, feature: usize) {
        let word = boundary
            .saturating_mul(self.stride)
            .saturating_add(feature / Self::WIDTH);
        if let Some(slot) = self.words.get_mut(word) {
            // The remainder is below the mask width.
            *slot |= 1 << (feature % Self::WIDTH);
        }
    }

    fn at(&self, boundary: usize) -> impl Iterator<Item = usize> + '_ {
        let start = boundary.saturating_mul(self.stride);
        let words = self
            .words
            .get(start..start.saturating_add(self.stride))
            .unwrap_or_default();
        words
            .iter()
            .copied()
            .enumerate()
            .flat_map(|(word, mut bits)| {
                iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits.wrapping_sub(1);
                    Some(word.saturating_mul(Self::WIDTH).saturating_add(bit))
                })
            })
    }
}

struct FeatureRow<'a> {
    classifier: &'a mut Classifier,
    features: &'a mut Vec<FeatureId>,
    name: &'a mut Text,
}

impl<'a> FeatureRow<'a> {
    fn new(examples: &'a mut Examples, name: &'a mut Text) -> Self {
        Self {
            classifier: &mut examples.classifier,
            features: &mut examples.features,
            name,
        }
    }

    fn append(&mut self) {
        let id = self.classifier.map_feature(self.name);
        if id.nonzero().is_some() {
            self.features.push(id);
        }
    }

    fn add_ngrams(&mut self, prefix: &[CharacterId], ids: impl IntoIterator<Item = CharacterId>) {
        self.name.clear();
        self.name.extend_from_slice(prefix);
        for id in ids {
            self.name.push(id);
            self.append();
        }
    }

    fn add_boundary_ngrams(
        &mut self,
        text: &[CharacterId],
        prefixes: &[Text],
        order: NgramOrder,
        pivot: usize,
    ) {
        let window = prefixes.len() / 2;
        let order = usize::from(order.get());
        let right = pivot.saturating_add(window).min(text.len());
        for start in pivot.saturating_sub(window)..right {
            let offset = start.saturating_add(window).saturating_sub(pivot);
            if let Some(prefix) = prefixes.get(offset)
                && let Some(part) = text.get(start..right.min(start.saturating_add(order)))
            {
                self.add_ngrams(prefix, part.iter().copied());
            }
        }
    }

    fn add_tag_ngrams(
        &mut self,
        text: &[CharacterId],
        prefixes: &[Text],
        order: NgramOrder,
        span: Range<usize>,
    ) {
        let window = prefixes.len() / 2;
        let order = usize::from(order.get());
        for (offset, prefix) in prefixes.iter().enumerate() {
            let ids = (offset..prefixes.len()).take(order).map_while(|index| {
                let at = if index < window {
                    // This branch selects the part of the context before the word.
                    span.start.checked_sub(window - index)?
                } else {
                    // The previous branch handles every index below the window.
                    span.end.checked_add(index - window)?
                };
                let &id = text.get(at)?;
                id.nonzero().map(|_| id)
            });
            self.add_ngrams(prefix, ids);
        }
    }

    fn add_self_feature(&mut self, prefix: &[CharacterId], text: &[CharacterId]) {
        concatenate_into(self.name, prefix, text);
        self.append();
    }

    fn add_encoded(&mut self, strings: &mut StringUtil, feature: &str) -> io::Result<()> {
        self.name.clear();
        strings.encode_str_into(feature, self.name)?;
        self.append();
        Ok(())
    }
}

fn concatenate_into(result: &mut Text, prefix: &[CharacterId], text: &[CharacterId]) {
    result.clear();
    result.extend_from_slice(prefix);
    result.extend_from_slice(text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_dictionary_masks_keep_features_unique_in_each_row() -> io::Result<()> {
        let mut features = BoundaryDictionaryFeatures::default();
        features.reset(2, 96)?;
        for feature in [95, 0, 64, 64, 63] {
            features.insert(0, feature);
        }
        features.insert(1, 2);

        assert_eq!(features.at(0).collect::<Vec<_>>(), [0, 63, 64, 95]);
        assert_eq!(features.at(1).collect::<Vec<_>>(), [2]);

        features.reset(1, 12)?;
        assert_eq!(features.at(0).next(), None);
        Ok(())
    }
}
