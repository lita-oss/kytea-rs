use crate::{CharacterId, Text};

use std::ops::Deref;

const INLINE_LEN: usize = 7;

/// The character IDs of a tag candidate.
///
/// Short tags fit inside the value itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagText(Storage);

#[derive(Clone, Debug, PartialEq, Eq)]
enum Storage {
    Inline {
        ids: [CharacterId; INLINE_LEN],
        len: u8,
    },
    Heap(Text),
}

impl Default for TagText {
    fn default() -> Self {
        Self(Storage::Inline {
            ids: [CharacterId::NULL; INLINE_LEN],
            len: 0,
        })
    }
}

impl TagText {
    /// Borrows the character IDs.
    pub fn as_slice(&self) -> &[CharacterId] {
        match &self.0 {
            Storage::Inline { ids, len } => {
                // The inline length is set only up to the array's capacity.
                &ids[..usize::from(*len)]
            }
            Storage::Heap(ids) => ids,
        }
    }

    pub(crate) fn push(&mut self, id: CharacterId) {
        match &mut self.0 {
            Storage::Inline { ids, len } => {
                if let Some(slot) = ids.get_mut(usize::from(*len)) {
                    *slot = id;
                    // The previous length fit within the seven available slots.
                    *len += 1;
                } else {
                    let mut text = Vec::with_capacity(INLINE_LEN + 1);
                    text.extend_from_slice(ids);
                    text.push(id);
                    self.0 = Storage::Heap(text);
                }
            }
            Storage::Heap(ids) => ids.push(id),
        }
    }

    #[cfg(feature = "predict")]
    pub(crate) fn reverse(&mut self) {
        match &mut self.0 {
            Storage::Inline { ids, len } => {
                // The inline length is set only up to the array's capacity.
                ids[..usize::from(*len)].reverse();
            }
            Storage::Heap(ids) => ids.reverse(),
        }
    }
}

impl AsRef<[CharacterId]> for TagText {
    fn as_ref(&self) -> &[CharacterId] {
        self.as_slice()
    }
}

impl Deref for TagText {
    type Target = [CharacterId];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl From<&[CharacterId]> for TagText {
    fn from(text: &[CharacterId]) -> Self {
        let mut ids = [CharacterId::NULL; INLINE_LEN];
        let Some(prefix) = ids.get_mut(..text.len()) else {
            return Self(Storage::Heap(text.to_vec()));
        };
        // The prefix was sliced to exactly text.len().
        prefix.copy_from_slice(text);
        Self(Storage::Inline {
            ids,
            len: text.len() as u8,
        })
    }
}

impl From<Text> for TagText {
    fn from(text: Text) -> Self {
        if text.len() <= INLINE_LEN {
            Self::from(text.as_slice())
        } else {
            Self(Storage::Heap(text))
        }
    }
}

impl FromIterator<CharacterId> for TagText {
    fn from_iter<T: IntoIterator<Item = CharacterId>>(iter: T) -> Self {
        let mut text = Self::default();
        for id in iter {
            text.push(id);
        }
        text
    }
}
