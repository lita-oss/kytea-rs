//! KyTea's character encoding and sentence representation.

mod normalization;

mod tag;
pub use tag::TagText;

mod decimal;
pub use decimal::write_decimal_with_precision;
pub(crate) use decimal::{parse_decimal, write_decimal};

use crate::{CharacterId, Confidence, TagLevel, invalid_data as invalid};

use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::io::{self, ErrorKind, Write};
use std::iter;
use std::mem;
use std::num::NonZeroU8;
use std::ops::Range;
use std::slice;
use std::str;
use std::sync::Arc;

/// The encoding used for KyTea models and corpus text.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Encoding {
    #[default]
    Utf8,
}

impl Encoding {
    /// Returns the encoding name used in KyTea models.
    pub fn name(self) -> &'static str {
        match self {
            Self::Utf8 => "utf8",
        }
    }
}

impl str::FromStr for Encoding {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        let matches = |aliases: &[&str]| {
            aliases
                .iter()
                .any(|alias| value.eq_ignore_ascii_case(alias))
        };
        if matches(&["utf8", "utf-8"]) {
            return Ok(Self::Utf8);
        }

        let legacy = if matches(&["sjis", "shift_jis", "shift-jis", "shiftjis"]) {
            "Shift_JIS"
        } else if matches(&["euc", "euc-jp", "euc_jp", "eucjp"]) {
            "EUC-JP"
        } else {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("Unsupported encoding '{value}'. KyTea supports UTF-8 only."),
            ));
        };

        Err(io::Error::new(
            ErrorKind::Unsupported,
            format!("{legacy} encoding is no longer supported. KyTea supports UTF-8 only."),
        ))
    }
}

/// A sequence of 16-bit KyTea character IDs.
pub type Text = Vec<CharacterId>;

/// A tag candidate and its confidence.
pub type Tag = (TagText, Confidence);

/// A segmented word and its tag candidates by level.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub surface: Text,
    pub norm: Text,
    pub analysis: WordAnalysis,
}

impl Word {
    /// Creates a standalone word with certain boundaries.
    pub fn new(surface: Text, norm: Text) -> Self {
        Self {
            surface,
            norm,
            analysis: WordAnalysis::default(),
        }
    }
}

/// Tags and flags for one word.
#[derive(Clone, Debug, PartialEq)]
pub struct WordAnalysis {
    tags: TagLevels,
    pub is_certain: bool,
    pub unknown: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
enum TagLevels {
    #[default]
    Empty,
    First(Vec<Tag>),
    Several(Vec<Vec<Tag>>),
}

impl Default for WordAnalysis {
    fn default() -> Self {
        Self {
            tags: TagLevels::Empty,
            is_certain: true,
            unknown: false,
        }
    }
}

impl WordAnalysis {
    /// Borrows the candidate lists in increasing tag-level order.
    pub fn tags(&self) -> impl ExactSizeIterator<Item = &[Tag]> {
        let levels = match &self.tags {
            TagLevels::Empty => &[],
            TagLevels::First(tags) => slice::from_ref(tags),
            TagLevels::Several(levels) => levels.as_slice(),
        };
        levels.iter().map(Vec::as_slice)
    }

    /// Returns the top candidate at a tag level.
    pub fn tag(&self, level: TagLevel) -> Option<&Tag> {
        self.candidates(level).first()
    }

    /// Returns tag candidates at a level in their current order.
    pub fn candidates(&self, level: TagLevel) -> &[Tag] {
        match &self.tags {
            TagLevels::First(tags) if level == TagLevel::FIRST => tags,
            TagLevels::Several(levels) => levels.get(level.get()).map_or(&[], Vec::as_slice),
            _ => &[],
        }
    }

    /// Sets a level's sole tag candidate.
    pub fn set_tag(&mut self, level: TagLevel, tag: Tag) -> io::Result<()> {
        let candidates = self.candidates_mut(level)?;
        candidates.clear();
        candidates.push(tag);
        Ok(())
    }

    /// Appends a candidate to a tag level.
    pub fn add_tag(&mut self, level: TagLevel, tag: Tag) -> io::Result<()> {
        self.candidates_mut(level)?.push(tag);
        Ok(())
    }

    /// Removes all candidates at a tag level.
    pub fn clear_tags(&mut self, level: TagLevel) {
        if let Some(tags) = self.existing_candidates_mut(level) {
            tags.clear();
        }
    }

    /// Retains up to the specified number of candidates at a tag level.
    pub fn limit_tags(&mut self, level: TagLevel, limit: usize) {
        if let Some(tags) = self.existing_candidates_mut(level) {
            tags.truncate(limit);
        }
    }

    pub(crate) fn candidates_mut(&mut self, level: TagLevel) -> io::Result<&mut Vec<Tag>> {
        if level == TagLevel::FIRST && matches!(self.tags, TagLevels::Empty) {
            self.tags = TagLevels::First(Vec::new());
        }
        let count = self.tags().len();
        if level.get() >= count {
            let len = level
                .get()
                .checked_add(1)
                .ok_or_else(|| invalid("Tag level overflows"))?;
            match &mut self.tags {
                TagLevels::Several(levels) => {
                    levels.try_reserve(len - count).map_err(|e| {
                        io::Error::other(format!("Cannot allocate tag level {level}: {e}"))
                    })?;
                    levels.resize_with(len, Vec::new);
                }
                _ => {
                    let mut levels = Vec::new();
                    levels.try_reserve_exact(len).map_err(|e| {
                        io::Error::other(format!("Cannot allocate tag level {level}: {e}"))
                    })?;
                    let first = match mem::take(&mut self.tags) {
                        TagLevels::First(tags) => tags,
                        _ => Vec::new(),
                    };
                    levels.push(first);
                    levels.resize_with(len, Vec::new);
                    self.tags = TagLevels::Several(levels);
                }
            }
        }

        self.existing_candidates_mut(level)
            .ok_or_else(|| invalid("Tag level is unavailable"))
    }

    pub(crate) fn existing_candidates_mut(&mut self, level: TagLevel) -> Option<&mut Vec<Tag>> {
        match &mut self.tags {
            TagLevels::First(tags) if level == TagLevel::FIRST => Some(tags),
            TagLevels::Several(levels) => levels.get_mut(level.get()),
            _ => None,
        }
    }
}

/// A word backed by the text of its sentence.
#[derive(Clone, Copy, Debug)]
pub struct WordRef<'a> {
    pub surface: &'a [CharacterId],
    pub norm: &'a [CharacterId],
    pub analysis: &'a WordAnalysis,
}

/// A word view with mutable tags and flags.
#[derive(Debug)]
pub struct WordMut<'a> {
    pub surface: &'a [CharacterId],
    pub norm: &'a [CharacterId],
    pub analysis: &'a mut WordAnalysis,
}

#[derive(Clone, Debug, PartialEq)]
struct WordSpan {
    range: Range<usize>,
    analysis: WordAnalysis,
}

/// The surface, normalized text, and analysis for one sentence.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sentence {
    pub(crate) surface: Text,
    norm: Text,
    pub ws_confs: Vec<Confidence>,
    words: Vec<WordSpan>,
}

impl Sentence {
    /// Creates a sentence with unknown word boundaries.
    pub fn new(surface: Text, norm: Text) -> Self {
        Self {
            ws_confs: vec![Confidence::ZERO; surface.len().saturating_sub(1)],
            surface,
            norm,
            words: Vec::new(),
        }
    }

    /// Creates an annotated sentence from nonempty words in order.
    ///
    /// Preserves word annotations and assigns boundary confidences of `100`
    /// between words and `-100` within words. Returns an error if any word
    /// is empty or its surface and normalized character counts differ.
    pub fn from_words(words: impl IntoIterator<Item = Word>) -> io::Result<Self> {
        let mut sentence = Self::default();
        for Word {
            surface,
            norm,
            analysis,
        } in words
        {
            let length = surface.len();
            if length == 0 || norm.len() != length {
                return Err(invalid(
                    "Expected a nonempty word with matching surface and normalized lengths",
                ));
            }

            let start = sentence.surface.len();
            if start == 0 {
                sentence.surface = surface;
                sentence.norm = norm;
            } else {
                sentence.ws_confs.push(Confidence::new(100.0));
                sentence.surface.extend(surface);
                sentence.norm.extend(norm);
            }
            sentence.ws_confs.extend(iter::repeat_n(
                Confidence::new(-100.0),
                length.saturating_sub(1),
            ));
            sentence.words.push(WordSpan {
                range: start..sentence.surface.len(),
                analysis,
            });
        }
        Ok(sentence)
    }

    /// Returns the original surface character IDs.
    pub fn surface(&self) -> &[CharacterId] {
        &self.surface
    }

    /// Returns the normalized character IDs.
    pub fn norm(&self) -> &[CharacterId] {
        &self.norm
    }

    /// Returns the number of segmented words.
    pub fn word_count(&self) -> usize {
        self.words.len()
    }

    /// Borrows the words in sentence order.
    pub fn words(&self) -> impl ExactSizeIterator<Item = WordRef<'_>> + DoubleEndedIterator {
        self.words.iter().map(|word| WordRef {
            // Only complete spans within both text buffers are stored.
            surface: &self.surface[word.range.clone()],
            norm: &self.norm[word.range.clone()],
            analysis: &word.analysis,
        })
    }

    /// Borrows the words and gives mutable access to their annotations.
    pub fn words_mut(
        &mut self,
    ) -> impl ExactSizeIterator<Item = WordMut<'_>> + DoubleEndedIterator {
        self.word_views_mut().1
    }

    pub(crate) fn word_views_mut(
        &mut self,
    ) -> (
        &[CharacterId],
        impl ExactSizeIterator<Item = WordMut<'_>> + DoubleEndedIterator,
    ) {
        let surface = &self.surface;
        let norm = &self.norm;
        let words = self.words.iter_mut().map(move |word| WordMut {
            // Only complete spans within both text buffers are stored.
            surface: &surface[word.range.clone()],
            norm: &norm[word.range.clone()],
            analysis: &mut word.analysis,
        });
        (norm, words)
    }

    pub(crate) fn finish_word(
        &mut self,
        analysis: WordAnalysis,
        util: &mut StringUtil,
    ) -> io::Result<()> {
        let end = self.surface.len();
        let start = self.norm.len();
        let surface = self
            .surface
            .get(start..end)
            .ok_or_else(|| invalid("Word start exceeds the surface length"))?;
        util.normalize_into(surface, &mut self.norm)?;
        self.words.push(WordSpan {
            range: start..end,
            analysis,
        });
        Ok(())
    }

    pub(crate) fn clear(&mut self) {
        self.surface.clear();
        self.norm.clear();
        self.ws_confs.clear();
        self.words.clear();
    }

    pub(crate) fn set_raw(&mut self, line: &str, util: &mut StringUtil) -> io::Result<()> {
        util.encode_str_into(line, &mut self.surface)?;
        util.normalize_into(&self.surface, &mut self.norm)?;
        self.ws_confs
            .resize(self.surface.len().saturating_sub(1), Confidence::ZERO);
        Ok(())
    }

    /// Segments at boundaries whose confidence exceeds the threshold.
    ///
    /// Retains tags and flags on words whose spans match the new segmentation.
    pub fn refresh_boundaries(&mut self, confidence: Confidence) -> io::Result<()> {
        let length = self.surface.len();
        let boundaries = length.saturating_sub(1);
        if self.norm.len() != length || !(boundaries..=length).contains(&self.ws_confs.len()) {
            return Err(invalid(
                "Word segmentation does not match the sentence length",
            ));
        }
        if self.surface.is_empty() {
            self.words.clear();
            return Ok(());
        }

        let ends = self
            .ws_confs
            .iter()
            .take(boundaries)
            .enumerate()
            // A confidence vector occupies fewer than isize::MAX elements.
            .filter_map(|(index, &score)| (score > confidence).then_some(index + 1))
            .chain(iter::once(length));
        let mut start = 0;
        let ranges = ends.map(move |end| {
            let range = start..end;
            start = end;
            range
        });
        if self.words.is_empty() {
            self.words.extend(ranges.map(|range| WordSpan {
                range,
                analysis: WordAnalysis::default(),
            }));
            return Ok(());
        }
        if ranges
            .clone()
            .eq(self.words.iter().map(|word| word.range.clone()))
        {
            return Ok(());
        }

        let mut old = mem::take(&mut self.words).into_iter().peekable();
        self.words.extend(ranges.map(|range| {
            while old.peek().is_some_and(|word| word.range.end < range.end) {
                old.next();
            }
            if let Some(word) = old.next_if(|word| word.range == range) {
                word
            } else {
                WordSpan {
                    range,
                    analysis: WordAnalysis::default(),
                }
            }
        }));
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
struct CharacterTable {
    ids: HashMap<CharacterName, CharacterId>,
    entries: Vec<CharacterEntry>,
}

#[derive(Clone, Debug)]
struct CharacterEntry {
    name: CharacterName,
    kind: CharacterType,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct CharacterName {
    bytes: [u8; 4],
    length: Option<NonZeroU8>,
}

impl Borrow<[u8]> for CharacterName {
    fn borrow(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Hash for CharacterName {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl CharacterName {
    fn new(bytes: &[u8]) -> io::Result<Self> {
        let mut name = Self::default();
        let prefix = name
            .bytes
            .get_mut(..bytes.len())
            .ok_or_else(|| invalid("Malformed UTF-8 character in KyTea character table"))?;
        // The destination was sliced to the input length above.
        prefix.copy_from_slice(bytes);
        name.length = NonZeroU8::new(bytes.len() as u8);
        Ok(name)
    }

    const fn from_byte(byte: u8) -> Self {
        Self {
            bytes: [byte, 0, 0, 0],
            length: Some(NonZeroU8::MIN),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        let length = self.length.map_or(0, |length| usize::from(length.get()));
        // Both constructors store a length within the four-byte array.
        &self.bytes[..length]
    }
}

#[derive(Clone, Copy, Debug)]
struct CharacterType(u8);

impl CharacterType {
    const DIGIT: Self = Self::new(b'D');
    const HIRAGANA: Self = Self::new(b'H');
    const KANJI: Self = Self::new(b'K');
    const KATAKANA: Self = Self::new(b'T');
    const LATIN: Self = Self::new(b'R');
    const OTHER: Self = Self::new(b'O');

    const fn new(value: u8) -> Self {
        Self(value)
    }

    const fn get(self) -> u8 {
        self.0
    }
}

/// Converts between UTF-8 text and the character IDs stored in a model.
#[derive(Clone, Debug)]
pub struct StringUtil {
    frozen: Option<Arc<CharacterTable>>,
    additions: CharacterTable,
    normalization: Option<HashMap<CharacterId, CharacterId>>,
}

impl StringUtil {
    /// Creates a UTF-8 codec with KyTea's initial character IDs.
    pub fn new(_encoding: Encoding) -> Self {
        let mut table = CharacterTable::default();
        let reserved = iter::once(CharacterName::default())
            .chain(b"KTHRDO".iter().copied().map(CharacterName::from_byte));
        for (id, name) in (0..).map(CharacterId::new).zip(reserved) {
            table.ids.insert(name, id);
            table.entries.push(CharacterEntry {
                name,
                kind: if id == CharacterId::NULL {
                    CharacterType::OTHER
                } else {
                    CharacterType::LATIN
                },
            });
        }

        Self {
            frozen: None,
            additions: table,
            normalization: None,
        }
    }

    /// Shares the loaded character table with subsequent clones.
    pub(crate) fn freeze(&mut self) {
        self.frozen
            .get_or_insert_with(|| Arc::new(mem::take(&mut self.additions)));
    }

    /// Returns the encoding used by the codec.
    pub fn encoding(&self) -> Encoding {
        Encoding::Utf8
    }

    /// Looks up a single UTF-8 character, adding its spelling as needed.
    ///
    /// The empty spelling returns the reserved null ID.
    pub fn map_char(&mut self, bytes: &[u8]) -> io::Result<CharacterId> {
        self.map_utf8(bytes)
    }

    fn map_utf8(&mut self, bytes: &[u8]) -> io::Result<CharacterId> {
        if let Some(id) = self.character_id(bytes) {
            return Ok(id);
        }

        let kind = utf8_type(bytes)?;
        let frozen_len = self.frozen.as_ref().map_or(0, |table| table.entries.len());
        // Each allocated vector has length at most isize::MAX, so their sum fits usize.
        let id = u16::try_from(frozen_len + self.additions.entries.len())
            .map(CharacterId::new)
            .map_err(|_| invalid("KyTea character ID exceeds 16 bits"))?;
        let name = CharacterName::new(bytes)?;
        self.additions.ids.insert(name, id);
        self.additions.entries.push(CharacterEntry { name, kind });
        Ok(id)
    }

    fn character_id(&self, bytes: &[u8]) -> Option<CharacterId> {
        self.frozen
            .as_ref()
            .and_then(|table| table.ids.get(bytes))
            .or_else(|| self.additions.ids.get(bytes))
            .copied()
    }

    pub(crate) fn contains_char(&self, character: char) -> bool {
        let mut bytes = [0; 4];
        let spelling = character.encode_utf8(&mut bytes);
        self.character_id(spelling.as_bytes()).is_some()
    }

    /// Converts UTF-8 text bytes to IDs.
    pub fn encode(&mut self, bytes: &[u8]) -> io::Result<Text> {
        self.encode_str(utf8_text(bytes)?)
    }

    /// Converts a string to character IDs.
    pub fn encode_str(&mut self, value: &str) -> io::Result<Text> {
        let mut text = Vec::new();
        self.encode_str_into(value, &mut text)?;
        Ok(text)
    }

    /// Appends a string's character IDs to an existing text buffer.
    pub fn encode_str_into(&mut self, value: &str, text: &mut Text) -> io::Result<()> {
        for spelling in spellings(value) {
            text.push(self.map_utf8(spelling)?);
        }
        Ok(())
    }

    /// Converts UTF-8 bytes to the compact representation used for tag candidates.
    pub fn encode_tag(&mut self, bytes: &[u8]) -> io::Result<TagText> {
        let mut tag = TagText::default();
        for spelling in spellings(utf8_text(bytes)?) {
            tag.push(self.map_utf8(spelling)?);
        }
        Ok(tag)
    }

    /// Converts character IDs to UTF-8 bytes.
    pub fn decode(&self, text: &[CharacterId]) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(text.len());
        self.write_text(&mut bytes, text)?;
        Ok(bytes)
    }

    /// Writes the UTF-8 spelling of character IDs to a writer.
    pub fn write_text(&self, dst: &mut impl Write, text: &[CharacterId]) -> io::Result<()> {
        for &id in text {
            self.write_char(dst, id)?;
        }
        Ok(())
    }

    pub(crate) fn write_char(&self, dst: &mut impl Write, id: CharacterId) -> io::Result<()> {
        dst.write_all(self.entry(id)?.name.as_bytes())
    }

    /// Returns KyTea character type codes as bytes.
    pub fn types(&self, text: &[CharacterId]) -> io::Result<Vec<u8>> {
        text.iter().map(|&id| self.type_code(id)).collect()
    }

    pub(crate) fn type_code(&self, id: CharacterId) -> io::Result<u8> {
        Ok(self.entry(id)?.kind.get())
    }

    /// Appends the character IDs of KyTea type codes to an existing text buffer.
    pub fn encode_types_into(
        &mut self,
        source: &[CharacterId],
        target: &mut Text,
    ) -> io::Result<()> {
        target.reserve(source.len());
        for &id in source {
            let kind = self.type_code(id)?;
            target.push(self.map_utf8(&[kind])?);
        }
        Ok(())
    }

    /// Applies the original KyTea normalization for UTF-8 text.
    pub fn normalize(&mut self, text: &[CharacterId]) -> io::Result<Text> {
        let mut norm = Vec::with_capacity(text.len());
        self.normalize_into(text, &mut norm)?;
        Ok(norm)
    }

    /// Appends normalized character IDs to an existing text buffer.
    pub fn normalize_into(&mut self, text: &[CharacterId], norm: &mut Text) -> io::Result<()> {
        if self.normalization.is_none() {
            let (original, normalized) = normalization::strings();
            let original = utf8_text(original)?;
            let normalized = utf8_text(normalized)?;
            let count = original.chars().count();
            if count != normalized.chars().count() {
                return Err(invalid("Unmatched KyTea normalization strings"));
            }

            for spelling in spellings(original).chain(spellings(normalized)) {
                self.map_utf8(spelling)?;
            }
            let mut map = HashMap::with_capacity(count);
            for (from, to) in spellings(original).zip(spellings(normalized)) {
                let from = self.map_utf8(from)?;
                let to = self.map_utf8(to)?;
                map.entry(from).or_insert(to);
            }
            self.normalization = Some(map);
        }

        let replacements = self
            .normalization
            .as_ref()
            .ok_or_else(|| invalid("KyTea normalization map is unavailable"))?;
        norm.extend(
            text.iter()
                .map(|id| replacements.get(id).copied().unwrap_or(*id)),
        );
        Ok(())
    }

    /// Returns the character table in the original KyTea model format.
    pub fn serialize(&self) -> Vec<u8> {
        self.frozen
            .iter()
            .flat_map(|table| &table.entries)
            .chain(&self.additions.entries)
            .skip(1)
            .flat_map(|entry| entry.name.as_bytes())
            .copied()
            .collect()
    }

    /// Loads the character table from the original KyTea model format.
    pub fn unserialize(&mut self, bytes: &[u8]) -> io::Result<()> {
        let text = utf8_text(bytes)?;
        self.frozen = None;
        self.normalization = None;
        self.additions.ids.clear();
        self.additions.entries.clear();
        self.map_utf8(b"")?;
        for spelling in spellings(text) {
            self.map_utf8(spelling)?;
        }
        Ok(())
    }

    fn entry(&self, id: CharacterId) -> io::Result<&CharacterEntry> {
        let index = usize::from(id.get());
        let entry = match &self.frozen {
            Some(table) if index < table.entries.len() => table.entries.get(index),
            // The previous arm handles every index below the frozen prefix length.
            Some(table) => self.additions.entries.get(index - table.entries.len()),
            None => self.additions.entries.get(index),
        };
        entry.ok_or_else(|| invalid(format!("Unknown KyTea character ID {id}")))
    }
}

fn spellings(text: &str) -> impl Iterator<Item = &[u8]> {
    text.char_indices().map(|(start, character)| {
        // char_indices() locates a complete scalar within the string.
        &text.as_bytes()[start..start + character.len_utf8()]
    })
}

fn utf8_text(bytes: &[u8]) -> io::Result<&str> {
    str::from_utf8(bytes).map_err(|error| invalid(format!("Invalid UTF-8 text: {error}")))
}

fn utf8_type(bytes: &[u8]) -> io::Result<CharacterType> {
    let mut chars = utf8_text(bytes)?.chars();
    let Some(character) = chars.next() else {
        return Ok(CharacterType::OTHER);
    };
    if chars.next().is_some() {
        return Err(invalid("Expected a single UTF-8 character"));
    }

    Ok(match u32::from(character) {
        0x41..=0x5a | 0x61..=0x7a | 0xff21..=0xff3a | 0xff41..=0xff5a => CharacterType::LATIN,
        0x3040..=0x3096 => CharacterType::HIRAGANA,
        0x30a0..=0x30fa | 0x30fc..=0x30ff | 0xff66..=0xff9f => CharacterType::KATAKANA,
        0x30..=0x39 | 0xff10..=0xff19 => CharacterType::DIGIT,
        0x3400..=0x4dbf
        | 0x4e00..=0x9fff
        | 0xf900..=0xfaff
        | 0x20000..=0x2a6df
        | 0x2a700..=0x2b73f
        | 0x2b740..=0x2b81f
        | 0x2f800..=0x2fa1f => CharacterType::KANJI,
        _ => CharacterType::OTHER,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_keeps_the_empty_character_name_and_nul_distinct() {
        let mut util = StringUtil::new(Encoding::Utf8);
        let empty = util.map_char(b"").unwrap();
        let nul = util.map_char(b"\0").unwrap();

        assert_eq!(empty, CharacterId::NULL);
        assert_ne!(nul, empty);
        assert_eq!(util.decode(&[empty, nul, empty]).unwrap(), b"\0");
        assert_eq!(util.serialize(), b"KTHRDO\0");
    }

    #[test]
    fn utf8_ids_and_types_follow_the_serialized_map() {
        let mut util = StringUtil::new(Encoding::Utf8);
        let text = util.encode("KT猫𠁀".as_bytes()).unwrap();

        assert_eq!(text, [1, 2, 7, 8].map(CharacterId::new));
        assert_eq!(util.types(&text).unwrap(), b"RRKK");

        let mut restored = StringUtil::new(Encoding::Utf8);
        restored.unserialize(&util.serialize()).unwrap();

        assert_eq!(restored.types(&text).unwrap(), b"RRKK");
        assert_eq!(restored.decode(&text).unwrap(), "KT猫𠁀".as_bytes());
        assert_eq!(
            restored.encode("猫KT𠁀".as_bytes()).unwrap(),
            [7, 1, 2, 8].map(CharacterId::new)
        );
    }

    #[test]
    fn rejects_multiple_characters_in_a_character_table_entry() {
        let mut util = StringUtil::new(Encoding::Utf8);
        let before = util.serialize();

        for text in ["ab", "猫a"] {
            let error = util.map_char(text.as_bytes()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidData);
        }

        assert_eq!(util.serialize(), before);
    }

    #[test]
    fn frozen_character_ids_are_shared_and_new_ids_are_local() {
        let mut model = StringUtil::new(Encoding::Utf8);
        model.unserialize("K猫猫\0".as_bytes()).unwrap();
        model.freeze();

        let mut left = model.clone();
        let mut right = model.clone();

        let left_id = left.map_char("犬".as_bytes()).unwrap();
        let right_id = right.map_char("鳥".as_bytes()).unwrap();
        assert_eq!(left_id, CharacterId::new(4));
        assert_eq!(right_id, left_id);

        let ids = [1, 2, 3, 4].map(CharacterId::new);
        assert_eq!(left.decode(&ids).unwrap(), "K猫\0犬".as_bytes());
        assert_eq!(right.decode(&ids).unwrap(), "K猫\0鳥".as_bytes());
        assert_eq!(left.serialize(), "K猫\0犬".as_bytes());
        assert_eq!(right.serialize(), "K猫\0鳥".as_bytes());
        assert!(model.decode(&[left_id]).is_err());
        assert_eq!(model.serialize(), "K猫\0".as_bytes());

        left.unserialize("狸".as_bytes()).unwrap();
        assert_eq!(left.serialize(), "狸".as_bytes());
        assert_eq!(right.decode(&ids).unwrap(), "K猫\0鳥".as_bytes());
    }

    #[test]
    fn freezing_preserves_normalization_id_order() {
        let mut original = StringUtil::new(Encoding::Utf8);
        original.unserialize("猫あ".as_bytes()).unwrap();
        let mut frozen = original.clone();
        frozen.freeze();

        let orig_text = original.encode_str("A1あ").unwrap();
        let text = frozen.encode_str("A1あ").unwrap();
        let orig_norm = original.normalize(&orig_text).unwrap();
        let norm = frozen.normalize(&text).unwrap();

        assert_eq!(text, orig_text);
        assert_eq!(norm, orig_norm);
        assert_eq!(frozen.decode(&norm).unwrap(), "Ａ１あ".as_bytes());
        assert_eq!(frozen.serialize(), original.serialize());
    }

    #[test]
    fn normalizes_utf8_without_changing_character_count() {
        let mut util = StringUtil::new(Encoding::Utf8);
        let text = util.encode_str("A1あ").unwrap();
        let norm = util.normalize(&text).unwrap();

        assert_eq!(util.decode(&text).unwrap(), "A1あ".as_bytes());
        assert_eq!(util.decode(&norm).unwrap(), "Ａ１あ".as_bytes());
        assert_eq!(util.types(&norm).unwrap(), b"RDH");
    }

    #[test]
    fn rejects_legacy_encoding_labels() {
        for alias in ["utf8", "UTF8", "utf-8", "UTF-8"] {
            assert_eq!(alias.parse::<Encoding>().unwrap(), Encoding::Utf8);
        }

        for (aliases, name) in [
            (["sjis", "SHIFT_JIS", "Shift-JIS", "ShiftJIS"], "Shift_JIS"),
            (["euc", "EUC-JP", "EUC_JP", "EUCJP"], "EUC-JP"),
        ] {
            for alias in aliases {
                let error = alias.parse::<Encoding>().unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Unsupported, "{alias}");
                assert_eq!(
                    error.to_string(),
                    format!("{name} encoding is no longer supported. KyTea supports UTF-8 only.")
                );
            }
        }
    }

    #[test]
    fn rejects_invalid_utf8_before_modifying_the_character_table() {
        let mut util = StringUtil::new(Encoding::Utf8);
        util.encode_str("猫").unwrap();
        let before = util.serialize();

        let invalid_spellings: &[&[u8]] = &[
            b"z\x82\xa0",
            b"z\xa4\xa2",
            b"z\xc0\x80",
            b"z\xed\xa0\x80",
            b"z\xf4\x90\x80\x80",
            b"z\xe3\x81",
        ];
        for &bytes in invalid_spellings {
            for error in [
                util.map_char(bytes).unwrap_err(),
                util.encode(bytes).unwrap_err(),
                util.unserialize(bytes).unwrap_err(),
            ] {
                assert_eq!(error.kind(), ErrorKind::InvalidData, "{bytes:?}");
                assert!(error.to_string().contains("Invalid UTF-8"), "{error}");
            }
            assert_eq!(util.serialize(), before, "{bytes:?}");
        }
    }

    #[test]
    fn refresh_retains_tags_on_unchanged_word_spans() {
        fn text<const N: usize>(ids: [u16; N]) -> Text {
            Vec::from(ids.map(CharacterId::new))
        }

        let mut sentence = Sentence::new(text([1, 2, 3, 4]), text([5, 6, 7, 8]));
        sentence.ws_confs = Vec::from([-1.0, 1.0, 1.0].map(Confidence::new));
        let mut first = WordAnalysis::default();
        first
            .add_tag(TagLevel::new(0), (text([9]).into(), Confidence::new(1.0)))
            .unwrap();
        sentence.words = vec![
            WordSpan {
                range: 0..2,
                analysis: first.clone(),
            },
            WordSpan {
                range: 2..4,
                analysis: WordAnalysis::default(),
            },
        ];

        sentence.refresh_boundaries(Confidence::ZERO).unwrap();

        let mut words = sentence.words();
        for (range, analysis) in [
            (0..2, first),
            (2..3, WordAnalysis::default()),
            (3..4, WordAnalysis::default()),
        ] {
            let word = words.next().unwrap();
            assert_eq!(word.surface, &sentence.surface()[range.clone()]);
            assert_eq!(word.norm, &sentence.norm()[range]);
            assert_eq!(*word.analysis, analysis);
        }
        assert!(words.next().is_none());
    }

    #[test]
    fn refresh_retains_explicit_terminal_boundary() {
        let ids = [1, 2, 3].map(CharacterId::new);
        let mut sentence = Sentence::new(ids.to_vec(), ids.to_vec());
        let scores = [-1.0, 1.0, 100.0].map(Confidence::new);
        sentence.ws_confs = scores.to_vec();

        sentence.refresh_boundaries(Confidence::ZERO).unwrap();

        let mut words = sentence.words();
        assert_eq!(words.next().unwrap().surface, &ids[..2]);
        assert_eq!(words.next().unwrap().surface, &ids[2..]);
        assert!(words.next().is_none());
        assert_eq!(sentence.ws_confs, scores);
    }
}
