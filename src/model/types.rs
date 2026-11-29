use std::fmt;
use std::num::NonZeroU32;

/// Number of source dictionaries represented in a model.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct DictionaryCount(u8);

impl DictionaryCount {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for DictionaryCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Zero-based source dictionary number.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct DictionaryId(u8);

impl DictionaryId {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for DictionaryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Membership in the model’s first eight source dictionaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct DictionaryMask(u8);

impl DictionaryMask {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Index of a state in the dictionary automaton.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct DictionaryStateId(Option<NonZeroU32>);

impl DictionaryStateId {
    pub const ROOT: Self = Self(None);

    pub const fn new(value: u32) -> Self {
        Self(NonZeroU32::new(value))
    }

    pub const fn get(self) -> u32 {
        match self.0 {
            Some(value) => value.get(),
            None => 0,
        }
    }

    pub(super) const fn child(self) -> Option<NonZeroU32> {
        self.0
    }

    pub(super) const fn from_child(value: NonZeroU32) -> Self {
        Self(Some(value))
    }
}

impl fmt::Display for DictionaryStateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

/// Index of an entry in a dictionary.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct DictionaryEntryId(u32);

impl DictionaryEntryId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for DictionaryEntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Zero-based index of a tag candidate within its level.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct TagIndex(usize);

impl TagIndex {
    pub const fn new(value: usize) -> Self {
        Self(value)
    }

    pub const fn get(self) -> usize {
        self.0
    }
}

/// One-based identifier of a tag candidate within its level.
///
/// Optional identifiers have the same size as the underlying integer.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct TagId(NonZeroU32);

impl TagId {
    /// Returns the identifier if the one-based value is nonzero.
    pub const fn new(value: u32) -> Option<Self> {
        match NonZeroU32::new(value) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Maximum n-gram length in a stored language model.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct LanguageModelOrder(u32);

impl LanguageModelOrder {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for LanguageModelOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Size of the language model’s vocabulary.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Eq, Ord, Hash)]
pub struct VocabularySize(u32);

impl VocabularySize {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for VocabularySize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Natural logarithm of a language model probability.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct LogProbability(f64);

impl LogProbability {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl fmt::Display for LogProbability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Subword tag weight, stored as a log probability after training.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct TranslationWeight(f64);

impl TranslationWeight {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl fmt::Display for TranslationWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Scale that converts accumulated feature weights to a classifier score.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct WeightMultiplier(f64);

impl WeightMultiplier {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl fmt::Display for WeightMultiplier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl DictionaryMask {
    pub const EMPTY: Self = Self::new(0);

    pub fn contains(self, dictionary: DictionaryId) -> bool {
        let bit = 1u8.checked_shl(u32::from(dictionary.get())).unwrap_or(0);
        self.0 & bit != 0
    }

    pub fn insert(&mut self, dictionary: DictionaryId) {
        self.0 |= 1u8.checked_shl(u32::from(dictionary.get())).unwrap_or(0);
    }
}

#[cfg(not(feature = "unquantized"))]
type WeightValue = i16;
#[cfg(feature = "unquantized")]
type WeightValue = f64;

/// Weight of a feature for one classifier output.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct FeatureWeight(WeightValue);

impl FeatureWeight {
    pub const ZERO: Self = Self::new(0 as WeightValue);

    pub const fn new(value: WeightValue) -> Self {
        Self(value)
    }

    pub const fn get(self) -> WeightValue {
        self.0
    }

    #[cfg(not(feature = "unquantized"))]
    pub(super) fn from_float(value: f64) -> Self {
        Self(value as i16)
    }

    #[cfg(feature = "unquantized")]
    pub(super) fn from_float(value: f64) -> Self {
        Self(value)
    }
}

impl fmt::Display for FeatureWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(not(feature = "unquantized"))]
type ScoreValue = i32;
#[cfg(feature = "unquantized")]
type ScoreValue = f64;

/// Sum of the weights contributing to a classifier output.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct FeatureScore(ScoreValue);

impl FeatureScore {
    pub const ZERO: Self = Self::new(0 as ScoreValue);

    pub const fn new(value: ScoreValue) -> Self {
        Self(value)
    }

    pub const fn get(self) -> ScoreValue {
        self.0
    }

    #[cfg(not(feature = "unquantized"))]
    pub fn add_weight(self, weight: FeatureWeight) -> Self {
        Self(self.0.wrapping_add(i32::from(weight.get())))
    }

    #[cfg(feature = "unquantized")]
    pub fn add_weight(self, weight: FeatureWeight) -> Self {
        Self(self.0 + weight.get())
    }

    #[cfg(not(feature = "unquantized"))]
    pub const fn negate(self) -> Self {
        Self(self.0.wrapping_neg())
    }

    #[cfg(feature = "unquantized")]
    pub const fn negate(self) -> Self {
        Self(-self.0)
    }

    #[cfg(not(feature = "unquantized"))]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0)
    }

    #[cfg(feature = "unquantized")]
    pub const fn as_f64(self) -> f64 {
        self.0
    }
}

impl From<FeatureWeight> for FeatureScore {
    fn from(weight: FeatureWeight) -> Self {
        #[cfg(not(feature = "unquantized"))]
        let value = i32::from(weight.get());
        #[cfg(feature = "unquantized")]
        let value = weight.get();
        Self(value)
    }
}
