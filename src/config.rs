pub(crate) use crate::text::parse_decimal as parse_float;

use crate::linear::{Bias, Cost, DUAL_L2_SQUARED_HINGE, Solver, Tolerance};
use crate::{
    BeamWidth, Confidence, CorpusFormat, DebugLevel, DictionaryOrder, Encoding, ModelFormat,
    NgramOrder, NgramWindow, TagCount, TagLevel, TagLimit, invalid_data,
};

use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::str;

/// Options for training a KyTea model or analyzing a corpus.
///
/// Saved models support values through 127 for character and type windows,
/// character and type n-gram orders, and dictionary order.
#[derive(Clone)]
pub struct Config {
    pub debug: DebugLevel,
    pub encoding: Encoding,
    pub(crate) corpora: Vec<(PathBuf, CorpusFormat)>,
    pub(crate) dictionaries: Vec<PathBuf>,
    pub(crate) subword_dictionaries: Vec<PathBuf>,
    pub model: PathBuf,
    pub model_format: ModelFormat,
    pub input_format: CorpusFormat,
    pub(crate) output_format: CorpusFormat,
    pub feature_input: PathBuf,
    pub feature_output: PathBuf,
    pub segment: bool,
    pub tag: bool,
    pub estimate_unknown: bool,
    pub(crate) confidence: Confidence,
    pub char_window: NgramWindow,
    pub char_order: NgramOrder,
    pub type_window: NgramWindow,
    pub type_order: NgramOrder,
    pub dictionary_order: DictionaryOrder,
    pub unknown_order: NgramOrder,
    pub unknown_beam: BeamWidth,
    pub default_tag: Vec<u8>,
    pub unknown_tag: Vec<u8>,
    pub(crate) bias: Bias,
    pub epsilon: Tolerance,
    pub cost: Cost,
    pub solver: Solver,
    pub(crate) arguments: Vec<PathBuf>,
    pub word_boundary: Vec<u8>,
    pub tag_boundary: Vec<u8>,
    pub candidate_boundary: Vec<u8>,
    pub unknown_boundary: Vec<u8>,
    pub no_boundary: Vec<u8>,
    pub has_boundary: Vec<u8>,
    pub skip_boundary: Vec<u8>,
    pub escape: Vec<u8>,
    pub segmentation_constraint: Vec<u8>,
    pub num_tags: TagCount,
    pub tag_limit: TagLimit,
    tag_levels: Vec<bool>,
    global_levels: Vec<bool>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            debug: DebugLevel::SILENT,
            encoding: Encoding::Utf8,
            corpora: Vec::new(),
            dictionaries: Vec::new(),
            subword_dictionaries: Vec::new(),
            model: PathBuf::new(),
            model_format: ModelFormat::BINARY,
            input_format: CorpusFormat::Default,
            output_format: CorpusFormat::Full,
            feature_input: PathBuf::new(),
            feature_output: PathBuf::new(),
            segment: true,
            tag: true,
            estimate_unknown: true,
            confidence: Confidence::ZERO,
            char_window: NgramWindow::new(3),
            char_order: NgramOrder::new(3),
            type_window: NgramWindow::new(3),
            type_order: NgramOrder::new(3),
            dictionary_order: DictionaryOrder::new(4),
            unknown_order: NgramOrder::new(3),
            unknown_beam: BeamWidth::new(50),
            default_tag: b"UNK".to_vec(),
            unknown_tag: Vec::new(),
            bias: Bias::new(1.0),
            epsilon: Tolerance::new(f64::INFINITY),
            cost: Cost::new(1.0),
            solver: DUAL_L2_SQUARED_HINGE,
            arguments: Vec::new(),
            word_boundary: b" ".to_vec(),
            tag_boundary: b"/".to_vec(),
            candidate_boundary: b"&".to_vec(),
            unknown_boundary: b" ".to_vec(),
            no_boundary: b"-".to_vec(),
            has_boundary: b"|".to_vec(),
            skip_boundary: b"?".to_vec(),
            escape: b"\\".to_vec(),
            segmentation_constraint: Vec::new(),
            num_tags: TagCount::new(0),
            tag_limit: TagLimit::new(3),
            tag_levels: Vec::new(),
            global_levels: Vec::new(),
        }
    }
}

impl Config {
    /// Resolves the model path from the configuration, environment, or installation directory.
    pub fn model_path(&mut self) -> &Path {
        if self.model.as_os_str().is_empty() {
            self.model = env::var_os("KYTEA_MODEL").map_or_else(
                || {
                    Path::new(option_env!("KYTEA_DATA_DIR").unwrap_or("/usr/local/share/kytea"))
                        .join("model.bin")
                },
                PathBuf::from,
            );
        }
        &self.model
    }

    pub fn add_corpus<P: Into<PathBuf>>(&mut self, path: P, format: CorpusFormat) {
        self.corpora.push((path.into(), format));
    }

    pub fn corpora(&self) -> &[(PathBuf, CorpusFormat)] {
        &self.corpora
    }

    pub fn add_dictionary<P: Into<PathBuf>>(&mut self, path: P) {
        self.dictionaries.push(path.into());
    }

    pub fn dictionaries(&self) -> &[PathBuf] {
        &self.dictionaries
    }

    pub fn add_subword_dictionary<P: Into<PathBuf>>(&mut self, path: P) {
        self.subword_dictionaries.push(path.into());
    }

    pub fn subword_dictionaries(&self) -> &[PathBuf] {
        &self.subword_dictionaries
    }

    pub fn confidence(&self) -> Confidence {
        self.confidence
    }

    pub fn bias(&self) -> Bias {
        self.bias
    }

    pub fn set_bias(&mut self, enabled: bool) {
        self.bias = Bias::new(if enabled { 1.0 } else { -1.0 });
    }

    pub fn output_format(&self) -> CorpusFormat {
        self.output_format
    }

    /// Selects the corpus output format for analysis.
    pub fn set_output_format(&mut self, format: CorpusFormat) {
        self.output_format = format;
    }

    pub fn arguments(&self) -> &[PathBuf] {
        &self.arguments
    }

    /// Sets the analysis input and output paths in positional order.
    pub fn set_arguments(&mut self, arguments: Vec<PathBuf>) {
        self.arguments = arguments;
    }

    pub fn does_tag(&self, level: TagLevel) -> bool {
        let level = level.get();
        self.tag && self.tag_levels.get(level).copied().unwrap_or(true)
    }

    #[cfg(feature = "predict")]
    pub(crate) fn tag_levels(&self) -> &[bool] {
        &self.tag_levels
    }

    pub fn set_tag_enabled(&mut self, level: TagLevel, enabled: bool) {
        let level = level.get();
        if level >= self.tag_levels.len() {
            self.tag_levels.resize(level.saturating_add(1), true);
        }
        if let Some(slot) = self.tag_levels.get_mut(level) {
            *slot = enabled;
        }
    }

    pub fn is_global(&self, level: TagLevel) -> bool {
        let level = level.get();
        self.global_levels.get(level).copied().unwrap_or(false)
    }

    pub fn mark_global(&mut self, level: TagLevel) {
        let level = level.get();
        if level >= self.global_levels.len() {
            self.global_levels.resize(level.saturating_add(1), false);
        }
        if let Some(slot) = self.global_levels.get_mut(level) {
            *slot = true;
        }
    }
}

pub(crate) fn parse_integer(value: &[u8]) -> io::Result<i32> {
    parse_decimal_integer(value, "integer")
}

pub(crate) fn parse_unsigned(value: &[u8]) -> io::Result<u32> {
    parse_decimal_integer(value, "unsigned integer")
}

pub(crate) fn parse_byte_bits(value: &[u8]) -> io::Result<u8> {
    str::from_utf8(value)
        .ok()
        .and_then(|text| {
            let text = text.trim_ascii();
            text.parse::<u8>().ok().or_else(|| {
                // Some legacy writers printed the byte as a signed decimal.
                text.parse::<i8>()
                    .ok()
                    .map(|signed| u8::from_ne_bytes(signed.to_ne_bytes()))
            })
        })
        .ok_or_else(|| {
            invalid_data(format!(
                "Bad byte value '{}'",
                String::from_utf8_lossy(value)
            ))
        })
}

fn parse_decimal_integer<T: str::FromStr>(value: &[u8], kind: &str) -> io::Result<T> {
    str::from_utf8(value)
        .ok()
        .and_then(|text| text.trim_ascii().parse().ok())
        .ok_or_else(|| {
            invalid_data(format!(
                "Bad {kind} value '{}'",
                String::from_utf8_lossy(value)
            ))
        })
}
