#![cfg_attr(docsrs, feature(doc_cfg))]

//! KyTea text analysis and model training, including its bundled LIBLINEAR solvers.
//!
//! # Cargo features
//!
//! - `train` enables model training and the `train-kytea` binary.
//! - `predict` enables segmentation, tagging, and the `kytea` binary.
//!
//! Both features are enabled by default. Set `default-features = false` on the
//! dependency to opt out, then list any features you need under `features`.
//! Corpus handling and model I/O are available with either or both disabled.
//!
//! # Training
//!
//! With `train`, train from a UTF-8 corpus in [`CorpusFormat::Full`].
//! The corpus supplies the tag labels, with one annotated sentence per line.
//! Save the trained model to a byte buffer for later use.
//!
//! ```
//! use kytea_rs::corpus::Corpus;
//! use kytea_rs::{CorpusFormat, CorpusOptions, KyTea};
//!
//! # #[cfg(not(feature = "train"))]
//! # fn main() {}
//! # #[cfg(feature = "train")]
//! # fn main() -> std::io::Result<()> {
//! let annotated = "猫/名詞 が/助詞 好き/形状詞\n猫/名詞 が/助詞 見える/動詞";
//! let mut kytea = KyTea::default();
//! let corpus = Corpus::new(CorpusFormat::Full, CorpusOptions::default(), kytea.strings())?;
//! let mut reader = corpus.reader(annotated.as_bytes());
//!
//! let mut sentences = Vec::new();
//! while let Some(sentence) = reader.read_sentence(kytea.strings())? {
//!     sentences.push(sentence);
//! }
//!
//! kytea.train_from_sentences(&sentences)?;
//! let mut model = Vec::new();
//! kytea.write_model_to(&mut model)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Prediction
//!
//! With `predict`, load the saved model and use `Tokenizer::tokenize()` to
//! segment and tag raw text. For example, `猫が好き` is written as
//! `猫/名詞 が/助詞 好き/形状詞`.
//!
//! ```
//! use kytea_rs::corpus::Corpus;
//! use kytea_rs::{Confidence, CorpusFormat, CorpusOptions, KyTea};
//!
//! use std::io::{self, Write};
//!
//! # #[cfg(feature = "predict")]
//! fn predict(mut model: &[u8], text: &str, mut output: impl Write) -> io::Result<()> {
//!     let mut kytea = KyTea::default();
//!     kytea.read_model_from(&mut model)?;
//!
//!     let mut tokenizer = kytea.tokenizer();
//!     let sentence = tokenizer.tokenize(text)?;
//!     let strings = tokenizer.strings();
//!     let mut corpus = Corpus::new(CorpusFormat::Full, CorpusOptions::default(), strings)?;
//!     corpus.write_sentence(&mut output, strings, &sentence, Confidence::ZERO)
//! }
//! # #[cfg(not(all(feature = "train", feature = "predict")))]
//! # fn main() {}
//! # #[cfg(all(feature = "train", feature = "predict"))]
//! # fn main() -> io::Result<()> {
//! #     let annotated = "猫/名詞 が/助詞 好き/形状詞\n猫/名詞 が/助詞 見える/動詞";
//! #     let mut trainer = KyTea::default();
//! #     let corpus = Corpus::new(CorpusFormat::Full, CorpusOptions::default(), trainer.strings())?;
//! #     let mut reader = corpus.reader(annotated.as_bytes());
//! #     let mut sentences = Vec::new();
//! #     while let Some(sentence) = reader.read_sentence(trainer.strings())? {
//! #         sentences.push(sentence);
//! #     }
//! #     trainer.train_from_sentences(&sentences)?;
//! #     let mut model = Vec::new();
//! #     trainer.write_model_to(&mut model)?;
//! #     let mut output = Vec::new();
//! #     predict(&model, "猫が好き", &mut output)?;
//! #     assert_eq!(output, "猫/名詞 が/助詞 好き/形状詞\n".as_bytes());
//! #     Ok(())
//! # }
//! ```

mod config;
pub use config::Config;

pub mod corpus;

mod engine;
pub use engine::KyTea;
#[cfg(feature = "predict")]
pub use engine::Tokenizer;

pub mod linear;
pub mod model;
pub mod text;

mod types;
pub use types::{
    BeamWidth, CharacterId, ClassLabel, Confidence, DebugLevel, DictionaryOrder, FeatureId,
    ModelFormat, NgramOrder, NgramWindow, TagCount, TagLevel, TagLimit,
};

pub use corpus::{CorpusFormat, CorpusOptions};
pub use text::{
    Encoding, Sentence, StringUtil, Tag, TagText, Text, Word, WordAnalysis, WordMut, WordRef,
};

use std::io;

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
