use super::{
    Classifier, DictionaryCount, DictionaryEntryId, DictionaryId, DictionaryMask,
    DictionaryStateId, FeatureWeight, TagId, TranslationWeight, invalid,
};

use crate::{CharacterId, TagLevel};

#[cfg(feature = "unquantized")]
use crate::text::write_decimal;
use crate::text::{StringUtil, Text};

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::mem;
use std::num::NonZeroU32;
use std::ops::Range;

/// A state in the dictionary’s Aho–Corasick automaton.
#[derive(Clone, Copy, Debug)]
pub struct State<'a> {
    pub failure: DictionaryStateId,
    pub transitions: &'a [(CharacterId, DictionaryStateId)],
    pub outputs: &'a [DictionaryEntryId],
    pub branch: bool,
}

impl State<'_> {
    pub fn step(&self, input: CharacterId) -> DictionaryStateId {
        child_transition(self.transitions, input)
            .map_or(DictionaryStateId::ROOT, DictionaryStateId::from_child)
    }
}

type Transition = (CharacterId, DictionaryStateId);

fn child_transition(transitions: &[Transition], input: CharacterId) -> Option<NonZeroU32> {
    transitions
        .binary_search_by_key(&input, |&(character, _)| character)
        .ok()
        .and_then(|index| transitions.get(index))
        .and_then(|&(_, target)| target.child())
}

#[derive(Clone, Copy, Debug)]
struct StateOffsets {
    failure: DictionaryStateId,
    transitions: u32,
    outputs: u32,
    branch: bool,
}

#[derive(Debug, Default)]
pub(in crate::model) struct DictionaryIndex {
    states: Vec<StateOffsets>,
    transitions: Vec<(CharacterId, DictionaryStateId)>,
    outputs: Vec<DictionaryEntryId>,
}

pub(in crate::model) struct StateBuilder<'a> {
    transitions: &'a mut Vec<(CharacterId, DictionaryStateId)>,
    outputs: &'a mut Vec<DictionaryEntryId>,
    start: usize,
}

impl StateBuilder<'_> {
    pub(in crate::model) fn add_transition(&mut self, id: CharacterId, target: DictionaryStateId) {
        self.transitions.push((id, target));
    }

    pub(in crate::model) fn sort_transitions(&mut self) {
        // start is the pool length on entry, and the builder only appends.
        self.transitions[self.start..].sort_unstable();
    }

    pub(in crate::model) fn add_output(&mut self, id: DictionaryEntryId) {
        self.outputs.push(id);
    }
}

impl DictionaryIndex {
    pub(in crate::model) fn reserve_states(&mut self, len: usize) -> io::Result<()> {
        self.states.try_reserve_exact(len).map_err(|error| {
            io::Error::other(format!("Cannot allocate dictionary states: {error}"))
        })
    }

    pub(in crate::model) fn push_state(
        &mut self,
        failure: DictionaryStateId,
        fill: impl FnOnce(&mut StateBuilder<'_>) -> io::Result<bool>,
    ) -> io::Result<()> {
        let start = self.transitions.len();
        let end = self.outputs.len();
        let transitions =
            u32::try_from(start).map_err(|_| invalid("too many dictionary transitions"))?;
        let outputs = u32::try_from(end).map_err(|_| invalid("too many dictionary outputs"))?;
        let mut state = StateBuilder {
            transitions: &mut self.transitions,
            outputs: &mut self.outputs,
            start,
        };
        match fill(&mut state) {
            Ok(branch) => {
                self.states.push(StateOffsets {
                    failure,
                    transitions,
                    outputs,
                    branch,
                });
                Ok(())
            }
            Err(error) => {
                self.transitions.truncate(start);
                self.outputs.truncate(end);
                Err(error)
            }
        }
    }

    fn state(&self, id: usize) -> Option<State<'_>> {
        let state = self.states.get(id)?;
        // Since id indexes a state, adding one stays within usize.
        Some(self.view(state, self.states.get(id + 1)))
    }

    fn transition_range(&self, id: usize) -> Option<Range<usize>> {
        let state = self.states.get(id)?;
        // id indexes an existing state, which keeps id + 1 within usize.
        let end = self
            .states
            .get(id + 1)
            .map_or(self.transitions.len(), |next| next.transitions as usize);
        Some(state.transitions as usize..end)
    }

    fn transition_state(&self, id: usize) -> Option<(DictionaryStateId, &[Transition])> {
        Some((
            self.states.get(id)?.failure,
            self.transitions.get(self.transition_range(id)?)?,
        ))
    }

    fn output_range(&self, id: usize) -> Option<Range<usize>> {
        let state = self.states.get(id)?;
        // id indexes an existing state, which keeps id + 1 within usize.
        let end = self
            .states
            .get(id + 1)
            .map_or(self.outputs.len(), |next| next.outputs as usize);
        Some(state.outputs as usize..end)
    }

    fn view(&self, state: &StateOffsets, next: Option<&StateOffsets>) -> State<'_> {
        let transition_end = next.map_or(self.transitions.len(), |next| next.transitions as usize);
        let output_end = next.map_or(self.outputs.len(), |next| next.outputs as usize);

        // push_state() records each pool length in order before appending its entries.
        State {
            failure: state.failure,
            transitions: &self.transitions[state.transitions as usize..transition_end],
            outputs: &self.outputs[state.outputs as usize..output_end],
            branch: state.branch,
        }
    }

    fn states(&self) -> impl ExactSizeIterator<Item = State<'_>> {
        self.states.iter().enumerate().map(|(id, state)| {
            // id is below the number of states, which fits isize.
            self.view(state, self.states.get(id + 1))
        })
    }

    fn build_failures(&mut self) -> io::Result<()> {
        let root = self
            .transition_state(0)
            .ok_or_else(|| invalid("dictionary is missing its root"))?;
        let mut order: Vec<_> = root.1.iter().map(|&(_, child)| child).collect();
        let first_level = order.len();
        let mut counts: Vec<_> = self
            .states
            .iter()
            .map(|node| u32::from(node.branch))
            .collect();
        let mut cursor = 0;
        while let Some(&parent) = order.get(cursor) {
            // cursor indexes order, which is at most the number of states.
            cursor += 1;
            let parent = parent.get() as usize;
            let edges = self
                .transition_range(parent)
                .ok_or_else(|| invalid("invalid dictionary state"))?;
            let failure = self
                .states
                .get(parent)
                .ok_or_else(|| invalid("invalid dictionary state"))?
                .failure;
            for offset in edges {
                let &(character, child) = self
                    .transitions
                    .get(offset)
                    .ok_or_else(|| invalid("invalid dictionary transition"))?;
                order.push(child);
                let target = next_state(self.states.len(), failure, character, |id| {
                    self.transition_state(id)
                });
                let inherited = counts
                    .get(target.get() as usize)
                    .copied()
                    .ok_or_else(|| invalid("invalid dictionary failure state"))?;
                let child = child.get() as usize;
                let node = self
                    .states
                    .get_mut(child)
                    .ok_or_else(|| invalid("invalid dictionary state"))?;
                node.failure = target;
                let count = counts
                    .get_mut(child)
                    .ok_or_else(|| invalid("invalid dictionary state"))?;
                *count = count
                    .checked_add(inherited)
                    .ok_or_else(|| invalid("too many dictionary outputs"))?;
            }
        }

        let size = counts
            .iter()
            .try_fold(0u32, |size, count| size.checked_add(*count))
            .ok_or_else(|| invalid("too many dictionary outputs"))?;
        self.outputs
            .resize(size as usize, DictionaryEntryId::new(0));
        let mut offset = 0;
        for (node, count) in self.states.iter_mut().zip(counts) {
            if node.branch {
                // The branch contributes its own entry before any inherited entries.
                if let Some(output) = self.outputs.get_mut(offset as usize) {
                    *output = DictionaryEntryId::new(node.outputs);
                }
            }
            node.outputs = offset;
            // size is the checked sum of all counts in state order.
            offset += count;
        }

        // Failure states precede their dependents in breadth-first order.
        // The root's immediate children have no inherited outputs.
        for child in order.into_iter().skip(first_level) {
            let child = child.get() as usize;
            let node = self
                .states
                .get(child)
                .ok_or_else(|| invalid("invalid dictionary state"))?;
            let source = self
                .output_range(node.failure.get() as usize)
                .ok_or_else(|| invalid("invalid dictionary failure state"))?;
            // The target range has the failure state's count after any direct entry.
            let target = node.outputs as usize + usize::from(node.branch);
            self.outputs.copy_within(source, target);
        }
        Ok(())
    }
}

/// An Aho–Corasick dictionary indexed by KyTea characters.
#[derive(Debug)]
pub struct Dictionary<E> {
    index: DictionaryIndex,
    pub entries: Vec<E>,
    pub num_dicts: DictionaryCount,
}

impl<E> Dictionary<E> {
    pub(in crate::model) fn from_index(
        index: DictionaryIndex,
        entries: Vec<E>,
        num_dicts: DictionaryCount,
    ) -> Self {
        Self {
            index,
            entries,
            num_dicts,
        }
    }

    pub fn build(input: BTreeMap<Text, E>, num_dicts: DictionaryCount) -> io::Result<Self> {
        Self::build_ordered(input.into_iter(), num_dicts, |_, _| {})
    }

    /// Builds a dictionary from borrowed keys and owned entries.
    pub fn build_borrowed(
        input: BTreeMap<&[CharacterId], E>,
        num_dicts: DictionaryCount,
    ) -> io::Result<Self> {
        Self::build_ordered(input.into_iter(), num_dicts, |_, _| {})
    }

    /// Builds a dictionary from ascending keys and moves each key into its entry.
    #[cfg(feature = "train")]
    pub(crate) fn build_ordered_words(
        input: impl ExactSizeIterator<Item = (Text, E)>,
        num_dicts: DictionaryCount,
        mut attach_word: impl FnMut(&mut E, Text),
    ) -> io::Result<Self> {
        Self::build_ordered(input, num_dicts, |word, entry| {
            attach_word(entry, mem::take(word));
        })
    }

    fn build_ordered<K: AsRef<[CharacterId]>>(
        input: impl ExactSizeIterator<Item = (K, E)>,
        num_dicts: DictionaryCount,
        mut finish: impl FnMut(&mut K, &mut E),
    ) -> io::Result<Self> {
        if input.len() == 0 {
            return Err(invalid("cannot build a dictionary from empty input"));
        }

        let mut index = DictionaryIndex::default();
        let mut entries = Vec::with_capacity(input.len());
        let mut input: Vec<_> = input.map(|(word, entry)| (word, Some(entry))).collect();

        Self::build_transitions(&mut index, &mut entries, &mut input, 0, &mut finish)?;
        index.build_failures()?;
        Ok(Self::from_index(index, entries, num_dicts))
    }

    fn build_transitions<K: AsRef<[CharacterId]>>(
        index: &mut DictionaryIndex,
        entries: &mut Vec<E>,
        input: &mut [(K, Option<E>)],
        level: usize,
        finish: &mut impl FnMut(&mut K, &mut E),
    ) -> io::Result<DictionaryStateId> {
        let output =
            u32::try_from(entries.len()).map_err(|_| invalid("too many dictionary entries"))?;
        let mut branch = false;
        let input = match input.split_first_mut() {
            Some((first, remaining)) if first.0.as_ref().len() == level => {
                if let Some(mut entry) = first.1.take() {
                    finish(&mut first.0, &mut entry);
                    entries.push(entry);
                    branch = true;
                }
                remaining
            }
            _ => input,
        };

        let state = u32::try_from(index.states.len())
            .map(DictionaryStateId::new)
            .map_err(|_| invalid("too many dictionary states"))?;
        let start = index.transitions.len();
        let transitions =
            u32::try_from(start).map_err(|_| invalid("too many dictionary transitions"))?;
        index.states.push(StateOffsets {
            failure: DictionaryStateId::ROOT,
            transitions,
            outputs: output,
            branch,
        });

        let count = input
            .chunk_by(|a, b| a.0.as_ref().get(level) == b.0.as_ref().get(level))
            .count();
        let end = start
            .checked_add(count)
            .ok_or_else(|| invalid("too many dictionary transitions"))?;
        index
            .transitions
            .resize(end, (CharacterId::NULL, DictionaryStateId::ROOT));

        let mut groups =
            input.chunk_by_mut(|a, b| a.0.as_ref().get(level) == b.0.as_ref().get(level));
        for offset in start..end {
            let Some(group) = groups.next() else {
                return Err(invalid("missing dictionary transition"));
            };
            let Some(&character) = group.first().and_then(|(word, _)| word.as_ref().get(level))
            else {
                return Err(invalid("missing dictionary transition character"));
            };
            // This group's keys have a character at level, so level + 1 fits.
            let target = Self::build_transitions(index, entries, group, level + 1, finish)?;
            // The parent's slots were assigned before any child appended its slots.
            index.transitions[offset] = (character, target);
        }
        Ok(state)
    }

    fn next_state(&self, current: DictionaryStateId, input: CharacterId) -> DictionaryStateId {
        next_state(self.index.states.len(), current, input, |id| {
            self.index.transition_state(id)
        })
    }

    fn entry_index(&self, text: &[CharacterId]) -> Option<usize> {
        let mut state = DictionaryStateId::ROOT;
        for &character in text {
            state = self.index.state(state.get() as usize)?.step(character);
            if state == DictionaryStateId::ROOT {
                return None;
            }
        }
        let node = self.index.state(state.get() as usize)?;
        node.branch.then_some(())?;
        node.outputs.first().map(|&index| index.get() as usize)
    }

    fn write_index_with<W: Write>(
        &self,
        util: &StringUtil,
        dst: &mut W,
        mut write_entry: impl FnMut(&mut W, &E) -> io::Result<()>,
    ) -> io::Result<()> {
        for (index, state) in self.states().enumerate() {
            write!(dst, "s={index}, f={}, o='", state.failure)?;
            for (index, &entry) in state.outputs.iter().enumerate() {
                if index != 0 {
                    dst.write_all(b" ")?;
                }
                let entry = self
                    .entries
                    .get(entry.get() as usize)
                    .ok_or_else(|| invalid("invalid dictionary output index"))?;
                write_entry(dst, entry)?;
            }

            dst.write_all(b"' g='")?;
            for (index, &(character, target)) in state.transitions.iter().enumerate() {
                if index != 0 {
                    dst.write_all(b" ")?;
                }
                util.write_char(dst, character)?;
                write!(dst, "->{target}")?;
            }
            dst.write_all(b"'\n")?;
        }
        Ok(())
    }

    /// Borrows automaton states in their stored order.
    pub fn states(&self) -> impl ExactSizeIterator<Item = State<'_>> {
        self.index.states()
    }

    /// Finds the entry for an exact dictionary key.
    pub fn find(&self, text: &[CharacterId]) -> Option<&E> {
        self.entries.get(self.entry_index(text)?)
    }

    /// Finds the mutable entry for an exact dictionary key.
    pub fn find_mut(&mut self, text: &[CharacterId]) -> Option<&mut E> {
        let index = self.entry_index(text)?;
        self.entries.get_mut(index)
    }

    pub fn matches<'s, 't>(
        &'s self,
        text: &'t [CharacterId],
    ) -> impl Iterator<Item = (usize, &'s E)> + use<'s, 't, E> {
        self.matches_iter(text.iter().copied())
    }

    /// Finds dictionary matches as characters arrive from an iterator.
    ///
    /// Each match reports the zero-based input position where it was found. For
    /// nonempty keys this is the position of the last character.
    pub fn matches_iter<I: IntoIterator<Item = CharacterId>>(
        &self,
        text: I,
    ) -> impl Iterator<Item = (usize, &E)> {
        (0..=usize::MAX)
            .zip(text.into_iter().fuse())
            .scan(DictionaryStateId::ROOT, move |state, (index, character)| {
                *state = self.next_state(*state, character);
                Some((index, self.index.state(state.get() as usize)))
            })
            .flat_map(move |(index, node)| {
                node.into_iter()
                    .flat_map(|node| node.outputs)
                    .filter_map(move |&entry| {
                        self.entries
                            .get(entry.get() as usize)
                            .map(|entry| (index, entry))
                    })
            })
    }
}

fn next_state<'a>(
    count: usize,
    mut current: DictionaryStateId,
    input: CharacterId,
    state: impl Fn(usize) -> Option<(DictionaryStateId, &'a [Transition])>,
) -> DictionaryStateId {
    for _ in 0..count {
        let Some((failure, transitions)) = state(current.get() as usize) else {
            break;
        };
        if let Some(next) = child_transition(transitions, input) {
            return DictionaryStateId::from_child(next);
        }
        if current == DictionaryStateId::ROOT {
            break;
        }
        current = failure;
    }
    DictionaryStateId::ROOT
}

#[derive(Debug)]
enum EntryLevels<T> {
    Inline { levels: [T; 2], len: usize },
    Many(Vec<T>),
}

impl<T: Default> Default for EntryLevels<T> {
    fn default() -> Self {
        Self::Inline {
            levels: Default::default(),
            len: 0,
        }
    }
}

impl<T> EntryLevels<T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { levels, len } => {
                // The inline length is initialized to zero and only set within the array.
                &levels[..*len]
            }
            Self::Many(levels) => levels,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { levels, len } => {
                // The inline length is initialized to zero and only set within the array.
                &mut levels[..*len]
            }
            Self::Many(levels) => levels,
        }
    }

    fn resize(&mut self, count: usize)
    where
        T: Default,
    {
        match self {
            Self::Inline { levels, len } if count <= levels.len() => {
                for level in levels.iter_mut().take(*len).skip(count) {
                    *level = T::default();
                }
                *len = count;
            }
            Self::Inline { levels, len } => {
                let mut entries = Vec::with_capacity(count);
                entries.extend(mem::take(levels).into_iter().take(*len));
                entries.resize_with(count, T::default);
                *self = Self::Many(entries);
            }
            Self::Many(levels) => levels.resize_with(count, T::default),
        }
    }

    fn map<U>(self, map: impl FnMut(T) -> U) -> EntryLevels<U> {
        match self {
            Self::Inline { levels, len } => EntryLevels::Inline {
                levels: levels.map(map),
                len,
            },
            Self::Many(levels) => EntryLevels::Many(levels.into_iter().map(map).collect()),
        }
    }
}

/// Dictionary tags and an optional classifier at one tag level.
#[derive(Debug, Default)]
pub struct ModelTagLevel {
    pub tags: Vec<Text>,
    pub tag_in_dicts: Vec<DictionaryMask>,
    pub model: Option<Classifier>,
}

/// Dictionary tags and optional classifiers for a word.
#[derive(Debug)]
pub struct ModelEntry {
    pub word: Text,
    pub in_dict: DictionaryMask,
    levels: EntryLevels<ModelTagLevel>,
}

impl ModelEntry {
    pub fn new(word: Text) -> Self {
        Self {
            word,
            in_dict: DictionaryMask::EMPTY,
            levels: EntryLevels::default(),
        }
    }

    pub fn set_num_tags(&mut self, count: usize) {
        self.levels.resize(count);
    }

    pub fn levels(&self) -> &[ModelTagLevel] {
        self.levels.as_slice()
    }

    pub fn levels_mut(&mut self) -> &mut [ModelTagLevel] {
        self.levels.as_mut_slice()
    }

    pub fn in_dictionary(mask: DictionaryMask, index: DictionaryId) -> bool {
        mask.contains(index)
    }

    pub fn is_in_dict(&self, index: DictionaryId) -> bool {
        self.in_dict.contains(index)
    }

    pub fn tag_id(&self, tag: &[CharacterId], level: TagLevel) -> Option<TagId> {
        let index = self
            .levels()
            .get(level.get())?
            .tags
            .iter()
            .position(|item| item == tag)?;
        let one_based = u32::try_from(index).ok()?.checked_add(1)?;
        TagId::new(one_based)
    }
}

/// Subword tags and their probabilities at one tag level.
#[derive(Debug, Default)]
pub struct ProbTagLevel {
    pub tags: Vec<Text>,
    pub tag_in_dicts: Vec<DictionaryMask>,
    pub probabilities: Vec<TranslationWeight>,
}

/// Subword tags and their probabilities.
#[derive(Debug)]
pub struct ProbEntry {
    pub word: Text,
    pub in_dict: DictionaryMask,
    levels: EntryLevels<ProbTagLevel>,
}

impl ProbEntry {
    pub fn new(word: Text) -> Self {
        Self {
            word,
            in_dict: DictionaryMask::EMPTY,
            levels: EntryLevels::default(),
        }
    }

    /// Moves the word, tags, and dictionary memberships into a subword entry.
    ///
    /// Each tag level starts with an empty probability list. Local classifiers
    /// are discarded.
    pub fn from_model_entry(entry: ModelEntry) -> Self {
        let ModelEntry {
            word,
            in_dict,
            levels,
        } = entry;
        let levels = levels.map(
            |ModelTagLevel {
                 tags, tag_in_dicts, ..
             }| ProbTagLevel {
                tags,
                tag_in_dicts,
                probabilities: Vec::new(),
            },
        );
        Self {
            word,
            in_dict,
            levels,
        }
    }

    pub fn set_num_tags(&mut self, count: usize) {
        self.levels.resize(count);
    }

    pub fn levels(&self) -> &[ProbTagLevel] {
        self.levels.as_slice()
    }

    pub fn levels_mut(&mut self) -> &mut [ProbTagLevel] {
        self.levels.as_mut_slice()
    }

    pub fn is_in_dict(&self, index: DictionaryId) -> bool {
        self.in_dict.contains(index)
    }

    pub fn increment_probability(
        &mut self,
        tag: &[CharacterId],
        level: TagLevel,
    ) -> io::Result<TranslationWeight> {
        let level = self
            .levels_mut()
            .get_mut(level.get())
            .ok_or_else(|| invalid("invalid tag level"))?;
        level
            .probabilities
            .resize(level.tags.len(), TranslationWeight::default());

        let value = level
            .tags
            .iter()
            .zip(&mut level.probabilities)
            .find_map(|(item, value)| (item == tag).then_some(value))
            .ok_or_else(|| invalid("attempt to increment a nonexistent tag"))?;
        *value = TranslationWeight::new(value.get() + 1.0);
        Ok(*value)
    }
}

impl Dictionary<ModelEntry> {
    /// Writes the dictionary states, their output words, and their transitions.
    pub fn write_index<W: Write>(&self, util: &StringUtil, dst: &mut W) -> io::Result<()> {
        self.write_index_with(util, dst, |dst, entry| util.write_text(dst, &entry.word))
    }
}

impl Dictionary<ProbEntry> {
    /// Writes the dictionary states, their output words, and their transitions.
    pub fn write_index<W: Write>(&self, util: &StringUtil, dst: &mut W) -> io::Result<()> {
        self.write_index_with(util, dst, |dst, entry| util.write_text(dst, &entry.word))
    }
}

impl Dictionary<Vec<FeatureWeight>> {
    /// Writes the feature dictionary states, their output weights, and their transitions.
    pub fn write_index<W: Write>(&self, util: &StringUtil, dst: &mut W) -> io::Result<()> {
        self.write_index_with(util, dst, |dst, weights| {
            for (index, weight) in weights.iter().enumerate() {
                if index != 0 {
                    dst.write_all(b",")?;
                }
                #[cfg(not(feature = "unquantized"))]
                write!(dst, "{weight}")?;
                #[cfg(feature = "unquantized")]
                write_decimal(dst, weight.get())?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::Encoding;

    #[test]
    fn exact_lookup_distinguishes_the_empty_key_from_missing_paths() -> io::Result<()> {
        let a = CharacterId::new(1);
        let b = CharacterId::new(2);
        let mut dictionary = Dictionary::build(
            BTreeMap::from([(vec![], "empty"), (vec![a], "a"), (vec![a, a], "aa")]),
            DictionaryCount::default(),
        )?;

        assert_eq!(dictionary.find(&[]), Some(&"empty"));
        assert_eq!(dictionary.find(&[a, a]), Some(&"aa"));
        for missing in [vec![b], vec![a, b], vec![a, a, a]] {
            assert_eq!(dictionary.find(&missing), None);
            assert_eq!(dictionary.find_mut(&missing), None);
        }
        *dictionary.find_mut(&[]).expect("stored empty key") = "updated";
        assert_eq!(dictionary.find(&[]), Some(&"updated"));
        Ok(())
    }

    #[test]
    fn builds_null_transitions_even_without_siblings() -> io::Result<()> {
        let a = CharacterId::new(1);
        let null = CharacterId::NULL;
        for key in [vec![null], vec![a, null]] {
            let dictionary = Dictionary::build(
                BTreeMap::from([(key.clone(), "match")]),
                DictionaryCount::default(),
            )?;

            assert_eq!(dictionary.find(&key), Some(&"match"));
            assert_eq!(
                dictionary.matches(&key).collect::<Vec<_>>(),
                [(key.len() - 1, &"match")]
            );
        }
        Ok(())
    }

    #[test]
    fn growing_inline_levels_preserves_tags_and_membership() {
        let mut entry = ModelEntry::new(vec![CharacterId::new(10)]);
        entry.set_num_tags(2);
        entry.levels_mut()[1].tags.push(vec![CharacterId::new(11)]);
        entry.levels_mut()[1]
            .tag_in_dicts
            .push(DictionaryMask::new(4));

        entry.set_num_tags(3);
        let mut probabilities = ProbEntry::from_model_entry(entry);
        assert_eq!(probabilities.levels().len(), 3);
        assert_eq!(probabilities.levels()[1].tags, [vec![CharacterId::new(11)]]);
        assert_eq!(
            probabilities.levels()[1].tag_in_dicts,
            [DictionaryMask::new(4)]
        );
        assert!(probabilities.levels()[2].tags.is_empty());

        probabilities.set_num_tags(1);
        probabilities.set_num_tags(3);
        assert!(probabilities.levels()[1].tags.is_empty());
    }

    #[test]
    fn optional_tag_id_retains_the_full_one_based_range() {
        use std::mem::size_of;

        assert_eq!(size_of::<Option<TagId>>(), size_of::<u32>());
        assert_eq!(TagId::new(0), None);
        assert_eq!(TagId::new(u32::MAX).map(TagId::get), Some(u32::MAX));
    }

    #[test]
    fn writes_dictionary_index_in_state_and_output_order() -> io::Result<()> {
        let mut util = StringUtil::new(Encoding::Utf8);
        let mut words = BTreeMap::new();
        for word in [b"aba".as_slice(), b"ba", b"a"] {
            let word = util.encode(word)?;
            words.insert(word.clone(), ModelEntry::new(word));
        }
        let dictionary = Dictionary::build(words, DictionaryCount::default())?;

        let mut diagnostic = Vec::new();
        dictionary.write_index(&util, &mut diagnostic)?;
        assert_eq!(
            diagnostic,
            b"s=0, f=0, o='' g='a->1 b->4'\n\
              s=1, f=0, o='a' g='b->2'\n\
              s=2, f=4, o='' g='a->3'\n\
              s=3, f=5, o='aba ba a' g=''\n\
              s=4, f=0, o='' g='a->5'\n\
              s=5, f=1, o='ba a' g=''\n"
        );
        Ok(())
    }
}
