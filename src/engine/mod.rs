#[cfg(feature = "train")]
mod features;
#[cfg(feature = "predict")]
mod tokenizer;
#[cfg(feature = "predict")]
use tokenizer::Scratch;
#[cfg(feature = "predict")]
pub use tokenizer::Tokenizer;
#[cfg(feature = "train")]
mod train;
#[cfg(any(feature = "train", feature = "predict"))]
mod unknown;

#[cfg(all(test, feature = "predict"))]
mod tests;

#[cfg(any(feature = "train", feature = "predict"))]
use crate::CharacterId;
#[cfg(any(feature = "train", feature = "predict"))]
use crate::corpus::CorpusOptions;
use crate::model::{
    Classifier, Dictionary, DictionaryCount, LanguageModel, ModelData, ModelEntry, ProbEntry,
};
#[cfg(any(feature = "train", feature = "predict"))]
use crate::model::{DictionaryId, DictionaryMask, TagIndex};
use crate::{
    Config, DebugLevel, ModelFormat, NgramWindow, StringUtil, TagLevel, Text, invalid_data,
};
#[cfg(feature = "predict")]
use crate::{CorpusFormat, Sentence, Word};

#[cfg(feature = "predict")]
use std::cmp::Ordering;

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// A KyTea model and the settings used to train it or analyze text.
pub struct KyTea {
    config: Config,
    strings: StringUtil,
    data: ModelData,
}

impl Default for KyTea {
    fn default() -> Self {
        Self::new(Config::default())
    }
}

impl KyTea {
    pub fn new(config: Config) -> Self {
        let strings = StringUtil::new(config.encoding);
        Self {
            config,
            strings,
            data: ModelData::default(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut Config {
        &mut self.config
    }

    pub fn strings(&mut self) -> &mut StringUtil {
        &mut self.strings
    }

    /// Borrows the character table for decoding text alongside model data.
    pub fn strings_ref(&self) -> &StringUtil {
        &self.strings
    }

    /// Creates independent analysis state that borrows this model and its configuration.
    ///
    /// A loaded model's character table is shared with the tokenizer. Characters
    /// added during analysis are recorded in the tokenizer's own table.
    #[cfg(feature = "predict")]
    pub fn tokenizer(&self) -> Tokenizer<'_> {
        Tokenizer::new(&self.config, &self.data, self.strings.clone())
    }

    pub fn segmenter(&self) -> Option<&Classifier> {
        self.data.segmenter.as_ref()
    }

    pub fn set_segmenter(&mut self, segmenter: Option<Classifier>) {
        self.data.segmenter = segmenter;
    }

    /// Borrows the word dictionary, including per-word tag candidates and classifiers.
    pub fn dictionary(&self) -> Option<&Dictionary<ModelEntry>> {
        self.data.dictionary.as_ref()
    }

    pub fn set_dictionary(&mut self, dictionary: Option<Dictionary<ModelEntry>>) {
        self.data.dictionary = dictionary;
    }

    /// Borrows the tag vocabulary of a global classifier, or an empty slice if absent.
    ///
    /// A positive class label refers to a one-based position in this slice.
    pub fn global_tags(&self, level: TagLevel) -> &[Text] {
        self.data
            .global_tags
            .get(level.get())
            .map_or(&[], Vec::as_slice)
    }

    /// Borrows the global tag classifier at a zero-based tag level, if available.
    pub fn global_classifier(&self, level: TagLevel) -> Option<&Classifier> {
        self.data.global_models.get(level.get())?.as_ref()
    }

    /// Borrows the subword dictionary used for unknown-word tags, if available.
    pub fn subword_dictionary(&self) -> Option<&Dictionary<ProbEntry>> {
        self.data.subwords.as_ref()
    }

    /// Borrows the language model used for unknown-word tags at this level, if available.
    pub fn language_model(&self, level: TagLevel) -> Option<&LanguageModel> {
        self.data.language_models.get(level.get())?.as_ref()
    }

    /// Loads the model and applies the analysis settings stored in it.
    pub fn read_model<P: AsRef<Path>>(&mut self, path: P) -> io::Result<()> {
        let path = path.as_ref();
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!("Reading model from {}", path.display());
        }
        self.read_model_from(&mut BufReader::new(open_input(path)?))?;
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!(" done!");
        }
        Ok(())
    }

    /// Loads a model from a buffered stream positioned at its header.
    pub fn read_model_from<R: BufRead>(&mut self, input: &mut R) -> io::Result<()> {
        let mut config = self.config.clone();
        let mut strings = StringUtil::new(config.encoding);
        let data = ModelData::read(input, &mut config, &mut strings)?;

        if config.segment
            && data.segmenter.is_some()
            && let Some(dictionary) = &data.dictionary
        {
            for dict in 0..dictionary.num_dicts.get() {
                for position in ['L', 'I', 'R'] {
                    for length in 1..=config.dictionary_order.get() {
                        strings.encode(format!("D{dict}{position}{length}").as_bytes())?;
                    }
                }
            }
        }
        feature_prefixes(&config, &mut strings)?;
        strings.freeze();
        (self.config, self.strings, self.data) = (config, strings, data);
        Ok(())
    }

    /// Writes a model using the format selected in the configuration.
    pub fn write_model<P: AsRef<Path>>(&mut self, path: P) -> io::Result<()> {
        let path = path.as_ref();
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!("Printing model to {}", path.display());
        }
        self.prepare_model_output()?;
        self.write_prepared_model(&mut BufWriter::new(open_output(path)?))?;
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!(" done!");
        }
        Ok(())
    }

    /// Writes a model to a stream using the format selected in the configuration.
    pub fn write_model_to<W: Write>(&mut self, output: &mut W) -> io::Result<()> {
        self.prepare_model_output()?;
        self.write_prepared_model(output)
    }

    fn prepare_model_output(&mut self) -> io::Result<()> {
        ModelData::check_ngram_settings(&self.config)?;
        match self.config.model_format {
            ModelFormat::TEXT => self.data.check_text_writable()?,
            ModelFormat::BINARY => self.data.check_binary_writable(&self.config)?,
            _ => return Err(invalid_data("Illegal model format")),
        }
        self.build_feature_lookups()?;
        ModelData::check_character_table(self.config.model_format, &self.strings)
    }

    fn write_prepared_model(&mut self, output: &mut impl Write) -> io::Result<()> {
        self.data.write(output, &self.config, &mut self.strings)?;
        output.flush()
    }

    /// Analyzes an existing sentence using the configured segmentation and tag levels.
    ///
    /// Encode the sentence with [`KyTea::strings()`]. When word segmentation
    /// is disabled, populate its words first. For repeated analysis, a
    /// [`Tokenizer`] reuses its analysis buffers across sentences.
    #[cfg(feature = "predict")]
    pub fn analyze_sentence(&mut self, sentence: &mut Sentence) -> io::Result<()> {
        tokenizer::analyze_sentence(
            &self.config,
            &self.data,
            &mut self.strings,
            sentence,
            &mut Scratch::default(),
        )
    }

    /// Calculates uncertain word boundaries and updates the sentence's words.
    #[cfg(feature = "predict")]
    pub fn segment(&mut self, sentence: &mut Sentence) -> io::Result<()> {
        let mut scratch = Scratch::default();
        scratch.prepare_types(&mut self.strings, sentence)?;
        tokenizer::segment(
            &self.config,
            &self.data,
            &self.strings,
            sentence,
            &mut scratch,
        )
    }

    /// Assigns candidates for the given zero-based tag level.
    #[cfg(feature = "predict")]
    pub fn tag(&mut self, sentence: &mut Sentence, level: TagLevel) -> io::Result<()> {
        let mut scratch = Scratch::default();
        scratch.prepare_types(&mut self.strings, sentence)?;
        tokenizer::tag(
            &self.config,
            &self.data,
            &mut self.strings,
            sentence,
            level,
            &mut scratch,
        )
    }

    /// Estimates candidates for one word using the subword model at this tag level.
    #[cfg(feature = "predict")]
    pub fn estimate_unknown(&mut self, word: &mut Word, level: TagLevel) -> io::Result<()> {
        unknown::estimate(
            &self.config,
            &self.data,
            &mut self.strings,
            &word.norm,
            &mut word.analysis,
            level,
        )
    }

    /// Loads the configured model and processes the input to the configured output.
    ///
    /// The first two positional arguments select input and output files. The
    /// defaults are standard input and standard output.
    #[cfg(feature = "predict")]
    pub fn analyze(&mut self) -> io::Result<()> {
        if matches!(
            self.config.input_format,
            CorpusFormat::Full | CorpusFormat::Tokenized
        ) {
            self.config.segment = false;
        }
        let path = self.config.model_path().to_owned();
        if path.as_os_str().is_empty() {
            return Err(invalid_data(
                "A model file must be specified to run KyTea (--model)",
            ));
        }
        self.read_model(path)?;

        if !self.config.segment && !self.config.tag {
            return Err(invalid_data(concat!(
                "Both word segmentation and tagging are disabled.\n",
                "At least one must be selected to perform processing.\n",
            )));
        }
        if self.config.input_format == CorpusFormat::Default {
            self.config.input_format = if self.config.segment {
                CorpusFormat::Raw
            } else {
                CorpusFormat::Tokenized
            };
        } else if !self.config.segment && self.config.input_format == CorpusFormat::Raw {
            return Err(invalid_data(concat!(
                "Raw input requires word segmentation.\n",
                "Choose an annotated --input-format, enable segmentation, ",
                "or use a model trained with segmentation.",
            )));
        }

        if self.config.segment && self.data.segmenter.is_none() {
            return Err(invalid_data(concat!(
                "Word segmentation cannot be performed with this model. ",
                "Train a model with word segmentation enabled.",
            )));
        }
        if self.config.debug >= DebugLevel::PROGRESS {
            eprint!("Analyzing input ");
        }

        let mut tokenizer = self.tokenizer();
        match (self.config.arguments.first(), self.config.arguments.get(1)) {
            (Some(input), Some(output)) => tokenizer.analyze_corpus(
                &mut BufReader::new(open_input(input)?),
                &mut BufWriter::new(open_output(output)?),
            )?,
            (Some(input), None) => tokenizer.analyze_corpus(
                &mut BufReader::new(open_input(input)?),
                &mut io::stdout().lock(),
            )?,
            (None, _) => {
                tokenizer.analyze_corpus(&mut io::stdin().lock(), &mut io::stdout().lock())?
            }
        }
        if self.config.debug >= DebugLevel::PROGRESS {
            eprintln!("done!");
        }
        Ok(())
    }

    /// Analyzes a corpus with the loaded model and explicitly selected formats.
    #[cfg(feature = "predict")]
    pub fn analyze_corpus<R: BufRead, W: Write>(
        &mut self,
        input: &mut R,
        output: &mut W,
    ) -> io::Result<()> {
        tokenizer::analyze_corpus(
            &self.config,
            &self.data,
            &mut self.strings,
            input,
            output,
            &mut Scratch::default(),
        )
    }

    /// Builds the feature lookup tables used for prediction with the current settings.
    ///
    /// Call this after installing a classifier or a word dictionary trained
    /// separately. The library training methods prepare these tables automatically.
    pub fn build_feature_lookups(&mut self) -> io::Result<()> {
        let config = &self.config;
        let dictionary_count = self
            .data
            .dictionary
            .as_ref()
            .map_or_else(DictionaryCount::default, |dict| dict.num_dicts);
        let mut build = |model: &mut Classifier| {
            model.build_lookup(
                &mut self.strings,
                config.char_window,
                config.type_window,
                dictionary_count,
                config.dictionary_order,
            )
        };

        for model in self
            .data
            .segmenter
            .iter_mut()
            .chain(self.data.global_models.iter_mut().flatten())
        {
            build(model)?;
        }
        if let Some(dictionary) = &mut self.data.dictionary {
            for model in dictionary
                .entries
                .iter_mut()
                .flat_map(|entry| entry.levels_mut())
                .filter_map(|level| level.model.as_mut())
            {
                build(model)?;
            }
        }
        Ok(())
    }
}

fn feature_prefixes(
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

#[cfg(feature = "predict")]
fn descending_score(a: f64, b: f64) -> Ordering {
    a.is_nan()
        .cmp(&b.is_nan())
        .then_with(|| b.partial_cmp(&a).unwrap_or(Ordering::Equal))
}

#[cfg(any(feature = "train", feature = "predict"))]
fn dictionary_tags<'a>(
    dictionary: Option<&'a Dictionary<ModelEntry>>,
    word: &[CharacterId],
    level: TagLevel,
) -> impl Iterator<Item = (DictionaryId, TagIndex)> + use<'a> {
    dictionary
        .and_then(|dictionary| {
            let entry = dictionary
                .find(word)
                .filter(|entry| entry.in_dict != DictionaryMask::EMPTY)?;
            let masks = &entry.levels().get(level.get())?.tag_in_dicts;
            Some((masks, dictionary.num_dicts.get().min(8)))
        })
        .into_iter()
        .flat_map(|(masks, count)| {
            masks.iter().enumerate().flat_map(move |(index, &mask)| {
                (0..count).map(DictionaryId::new).filter_map(move |dict| {
                    mask.contains(dict).then_some((dict, TagIndex::new(index)))
                })
            })
        })
}

#[cfg(any(feature = "train", feature = "predict"))]
fn tag_count(config: &Config) -> usize {
    usize::try_from(config.num_tags.get()).unwrap_or(0)
}

#[cfg(any(feature = "train", feature = "predict"))]
fn corpus_options(config: &Config) -> CorpusOptions<'_> {
    CorpusOptions {
        word_bound: &config.word_boundary,
        tag_bound: &config.tag_boundary,
        elem_bound: &config.candidate_boundary,
        unk_bound: &config.unknown_boundary,
        no_bound: &config.no_boundary,
        has_bound: &config.has_boundary,
        skip_bound: &config.skip_boundary,
        escape: &config.escape,
        ..CorpusOptions::default()
    }
}

fn open_input(path: &Path) -> io::Result<File> {
    File::open(path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Open {} for reading: {e}", path.display()),
        )
    })
}

fn open_output(path: &Path) -> io::Result<File> {
    File::create(path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Open {} for writing: {e}", path.display()),
        )
    })
}
