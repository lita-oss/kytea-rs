use crate::text::Text;

use std::io::{self, ErrorKind};

mod classifier;
mod dictionary;
mod language;
mod lookup;
mod storage;
mod types;

pub use classifier::Classifier;
pub use dictionary::{
    Dictionary, ModelEntry, ModelTagLevel, ProbEntry, ProbTagLevel, State as DictionaryState,
};
pub use language::LanguageModel;
pub use lookup::{FeatureLookup, WeightDictionary};

pub use types::{
    DictionaryCount, DictionaryEntryId, DictionaryId, DictionaryMask, DictionaryStateId,
    FeatureScore, FeatureWeight, LanguageModelOrder, LogProbability, TagId, TagIndex,
    TranslationWeight, VocabularySize, WeightMultiplier,
};

#[derive(Debug, Default)]
pub(crate) struct ModelData {
    pub(crate) segmenter: Option<Classifier>,
    pub(crate) global_tags: Vec<Vec<Text>>,
    pub(crate) global_models: Vec<Option<Classifier>>,
    pub(crate) dictionary: Option<Dictionary<ModelEntry>>,
    pub(crate) subwords: Option<Dictionary<ProbEntry>>,
    pub(crate) language_models: Vec<Option<LanguageModel>>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

fn count<T: TryInto<usize>>(value: T) -> io::Result<usize> {
    value.try_into().map_err(|_| invalid("invalid model size"))
}
