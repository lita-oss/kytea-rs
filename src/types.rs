use std::fmt;
use std::num::{NonZeroU16, NonZeroU32};

/// A character ID in KyTea's text representation.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord, Hash)]
pub struct CharacterId(Option<NonZeroU16>);

impl CharacterId {
    pub const NULL: Self = Self(None);

    pub const fn new(value: u16) -> Self {
        Self(NonZeroU16::new(value))
    }

    pub const fn get(self) -> u16 {
        match self.0 {
            Some(value) => value.get(),
            None => 0,
        }
    }

    pub const fn nonzero(self) -> Option<NonZeroU16> {
        self.0
    }
}

impl fmt::Display for CharacterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

/// A boundary or tag confidence.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
pub struct Confidence(f64);

impl Confidence {
    pub const ZERO: Self = Self(0.0);

    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl fmt::Display for Confidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A zero-based tag level.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct TagLevel(usize);

impl TagLevel {
    pub const FIRST: Self = Self(0);

    pub const fn new(value: usize) -> Self {
        Self(value)
    }

    pub const fn get(self) -> usize {
        self.0
    }
}

impl fmt::Display for TagLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The number of configured or serialized tag levels.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct TagCount(u32);

impl TagCount {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for TagCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// A feature ID in a KyTea classifier.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord, Hash)]
pub struct FeatureId(Option<NonZeroU32>);

impl FeatureId {
    pub const NONE: Self = Self(None);

    pub const fn new(value: u32) -> Self {
        Self(NonZeroU32::new(value))
    }

    pub const fn get(self) -> u32 {
        match self.0 {
            Some(value) => value.get(),
            None => 0,
        }
    }

    pub const fn nonzero(self) -> Option<NonZeroU32> {
        self.0
    }
}

impl fmt::Display for FeatureId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

/// A classifier label.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord, Hash)]
pub struct ClassLabel(i32);

impl ClassLabel {
    pub const fn new(value: i32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> i32 {
        self.0
    }
}

impl fmt::Display for ClassLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The width of a feature window on one side of a boundary.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct NgramWindow(u8);

impl NgramWindow {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for NgramWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The maximum order of an n-gram feature.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct NgramOrder(u8);

impl NgramOrder {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for NgramOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The maximum word length distinguished by dictionary features.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct DictionaryOrder(u8);

impl DictionaryOrder {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for DictionaryOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The format code of a stored KyTea model.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Eq, Ord)]
pub struct ModelFormat(u8);

impl ModelFormat {
    /// The binary model format uses little-endian order for multibyte numbers.
    pub const BINARY: Self = Self(b'B');
    pub const TEXT: Self = Self(b'T');

    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The amount of diagnostic output.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct DebugLevel(u32);

impl DebugLevel {
    pub const SILENT: Self = Self(0);
    pub const PROGRESS: Self = Self(1);
    pub const DETAILED: Self = Self(2);

    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for DebugLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// The search beam for unknown-word candidates. A width of zero disables pruning.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct BeamWidth(Option<NonZeroU32>);

impl BeamWidth {
    pub const fn new(value: u32) -> Self {
        Self(NonZeroU32::new(value))
    }

    pub const fn get(self) -> u32 {
        match self.0 {
            Some(value) => value.get(),
            None => 0,
        }
    }

    pub const fn limit(self) -> Option<NonZeroU32> {
        self.0
    }
}

impl fmt::Display for BeamWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

/// The maximum number of candidates to retain per tag level. Zero keeps all candidates.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default, Eq, Ord)]
pub struct TagLimit(Option<NonZeroU32>);

impl TagLimit {
    pub const fn new(value: u32) -> Self {
        Self(NonZeroU32::new(value))
    }

    pub const fn get(self) -> u32 {
        match self.0 {
            Some(value) => value.get(),
            None => 0,
        }
    }

    pub const fn limit(self) -> Option<NonZeroU32> {
        self.0
    }
}

impl fmt::Display for TagLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::mem::size_of;

    #[test]
    fn optional_sentinels_keep_their_storage_widths() {
        assert_eq!(size_of::<CharacterId>(), size_of::<u16>());
        assert_eq!(size_of::<FeatureId>(), size_of::<u32>());
        assert_eq!(size_of::<BeamWidth>(), size_of::<u32>());
        assert_eq!(size_of::<TagLimit>(), size_of::<u32>());

        assert_eq!(CharacterId::new(0), CharacterId::NULL);
        assert_eq!(
            CharacterId::new(u16::MAX).nonzero().map(NonZeroU16::get),
            Some(u16::MAX)
        );
        assert_eq!(FeatureId::new(0), FeatureId::NONE);
        assert_eq!(
            FeatureId::new(u32::MAX).nonzero().map(NonZeroU32::get),
            Some(u32::MAX)
        );
        assert_eq!(BeamWidth::new(0).limit(), None);
        assert_eq!(TagLimit::new(0).limit(), None);
        assert_eq!(BeamWidth::new(u32::MAX).get(), u32::MAX);
        assert_eq!(TagLimit::new(u32::MAX).get(), u32::MAX);
    }
}
