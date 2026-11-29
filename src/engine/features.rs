use super::{open_input, open_output};

use crate::config::{parse_byte_bits, parse_integer, parse_unsigned};
use crate::model::{Classifier, DictionaryCount, DictionaryMask, ModelEntry};
use crate::{CharacterId, ClassLabel, FeatureId, StringUtil, TagCount, Text, invalid_data};

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, BufWriter, Write as _};
use std::path::Path;
use std::str::SplitAsciiWhitespace;

/// Owns the words until the dictionary builder moves them into the entries.
pub(super) type Vocabulary = BTreeMap<Text, ModelEntry>;

#[derive(Default)]
pub(super) struct Examples {
    pub(super) features: Vec<FeatureId>,
    ends: Vec<usize>,
    pub(super) labels: Vec<ClassLabel>,
    pub(super) classifier: Classifier,
    pub(super) tags: Vec<Text>,
}

impl Examples {
    pub(super) fn finish_row(&mut self, label: ClassLabel) {
        self.ends.push(self.features.len());
        self.labels.push(label);
    }

    fn rows(&self) -> impl ExactSizeIterator<Item = &[FeatureId]> {
        feature_rows(&self.features, &self.ends)
    }

    pub(super) fn training_data(
        &mut self,
    ) -> (
        &mut Classifier,
        impl ExactSizeIterator<Item = &[FeatureId]>,
        &[ClassLabel],
    ) {
        (
            &mut self.classifier,
            feature_rows(&self.features, &self.ends),
            &self.labels,
        )
    }
}

fn feature_rows<'a>(
    features: &'a [FeatureId],
    ends: &'a [usize],
) -> impl ExactSizeIterator<Item = &'a [FeatureId]> {
    ends.iter().enumerate().map(|(index, &end)| {
        let start = ends.get(index.wrapping_sub(1)).copied().unwrap_or(0);
        // The row ends are recorded from the length of the append-only buffer.
        &features[start..end]
    })
}

#[derive(Default)]
pub(super) struct TrainingFeatures {
    pub(super) vocabulary: Vocabulary,
    pub(super) examples: BTreeMap<Text, Examples>,
    pub(super) tag_count: TagCount,
    pub(super) dictionary_count: DictionaryCount,
    output: Option<BufWriter<std::fs::File>>,
}

impl TrainingFeatures {
    pub(super) fn has_output(&self) -> bool {
        self.output.is_some()
    }

    pub(super) fn read(path: &Path, strings: &mut StringUtil) -> io::Result<Self> {
        let mut input = BufReader::new(open_input(path)?);
        let mut line = String::new();
        let mut name = Text::new();
        let mut features = Self::default();

        read_line(&mut input, &mut line)?;
        features.tag_count = TagCount::new(parse_unsigned(line.as_bytes())?);
        read_line(&mut input, &mut line)?;
        let word_count = count(&line)?;
        let mut max_mask = DictionaryMask::EMPTY;
        for _ in 0..word_count {
            read_line(&mut input, &mut line)?;
            let (word, mut entry) = {
                let mut fields = line.split_ascii_whitespace();
                let word = strings.encode_str(next_field(&mut fields)?)?;
                let mut entry = ModelEntry::new(Text::new());
                entry.in_dict = read_mask(next_field(&mut fields)?)?;
                (word, entry)
            };
            max_mask = DictionaryMask::new(max_mask.get().max(entry.in_dict.get()));

            let tag_count = usize::try_from(features.tag_count.get())
                .map_err(|_| invalid_data("Too many tag levels in feature file"))?;
            entry.set_num_tags(tag_count);
            for level in entry.levels_mut() {
                read_line(&mut input, &mut line)?;
                let mut fields = line.split_ascii_whitespace();
                let tag_count = count(next_field(&mut fields)?)?;
                for _ in 0..tag_count {
                    level
                        .tags
                        .push(strings.encode_str(next_field(&mut fields)?)?);
                    level
                        .tag_in_dicts
                        .push(read_mask(next_field(&mut fields)?)?);
                }
            }

            features.vocabulary.entry(word).or_insert(entry);
        }
        read_line(&mut input, &mut line)?;
        if !line.is_empty() {
            return Err(invalid_data(format!(
                "Expected empty line in feature file, but instead got '{line}'",
            )));
        }
        features.dictionary_count =
            DictionaryCount::new((u8::BITS - max_mask.get().leading_zeros()) as u8);

        while read_line(&mut input, &mut line)? {
            let id = strings.encode_str(&line)?;
            {
                let mut fields = line.split_ascii_whitespace();
                if fields.next() == Some("T") {
                    let level = parse_unsigned(next_field(&mut fields)?.as_bytes())?;
                    let count = level
                        .checked_add(1)
                        .ok_or_else(|| invalid_data("Too many tag levels in feature file"))?;
                    features.tag_count = features.tag_count.max(TagCount::new(count));
                }
            }

            let mut examples = Examples::default();
            read_line(&mut input, &mut line)?;
            for field in line.split_ascii_whitespace() {
                examples.tags.push(strings.encode_str(field)?);
            }
            read_line(&mut input, &mut line)?;
            let feature_count = count(&line)?;
            for _ in 0..feature_count {
                read_line(&mut input, &mut line)?;
                name.clear();
                strings.encode_str_into(&line, &mut name)?;
                examples.classifier.map_feature(&name);
            }
            while read_line(&mut input, &mut line)? && !line.is_empty() {
                let mut fields = line.split_ascii_whitespace();
                let label = ClassLabel::new(parse_integer(next_field(&mut fields)?.as_bytes())?);
                for field in fields {
                    let id = parse_unsigned(field.as_bytes())?;
                    examples.features.push(FeatureId::new(id));
                }
                examples.finish_row(label);
            }
            features.examples.entry(id).or_insert(examples);
        }

        Ok(features)
    }

    pub(super) fn open_output(&mut self, path: &Path) -> io::Result<()> {
        self.output = Some(BufWriter::new(open_output(path)?));
        Ok(())
    }

    pub(super) fn close_output(&mut self) -> io::Result<()> {
        if let Some(mut output) = self.output.take() {
            output.flush()?;
        }
        Ok(())
    }

    pub(super) fn write_vocabulary(&mut self, strings: &StringUtil) -> io::Result<()> {
        let Some(output) = &mut self.output else {
            return Ok(());
        };
        writeln!(output, "{}", self.tag_count)?;
        writeln!(output, "{}", self.vocabulary.len())?;
        for (word, entry) in &self.vocabulary {
            strings.write_text(output, word)?;
            writeln!(output, " {}", entry.in_dict.get())?;
            for level in 0..usize::try_from(self.tag_count.get()).unwrap_or(0) {
                if let Some(level) = entry.levels().get(level) {
                    write!(output, "{}", level.tags.len())?;
                    for (tag, mask) in level.tags.iter().zip(&level.tag_in_dicts) {
                        output.write_all(b" ")?;
                        strings.write_text(output, tag)?;
                        write!(output, " {}", mask.get())?;
                    }
                    output.write_all(b"\n")?;
                } else {
                    output.write_all(b"0\n")?;
                }
            }
        }
        output.write_all(b"\n")
    }

    pub(super) fn write_examples(
        &mut self,
        strings: &StringUtil,
        id: &[CharacterId],
        examples: &Examples,
    ) -> io::Result<()> {
        let Some(output) = &mut self.output else {
            return Ok(());
        };
        if examples.labels.is_empty() {
            return Ok(());
        }

        strings.write_text(output, id)?;
        output.write_all(b"\n")?;
        for (index, tag) in examples.tags.iter().enumerate() {
            if index != 0 {
                output.write_all(b" ")?;
            }
            strings.write_text(output, tag)?;
        }
        writeln!(
            output,
            "\n{}",
            examples.classifier.old_feature_names().len()
        )?;
        for name in examples.classifier.old_feature_names() {
            strings.write_text(output, name)?;
            output.write_all(b"\n")?;
        }
        for (row, label) in examples.rows().zip(&examples.labels) {
            write!(output, "{label}")?;
            for feature in row {
                write!(output, " {feature}")?;
            }
            output.write_all(b"\n")?;
        }
        output.write_all(b"\n")
    }
}

fn read_line(input: &mut impl BufRead, line: &mut String) -> io::Result<bool> {
    line.clear();
    let read = input.read_line(line)?;
    if line.ends_with('\n') {
        line.pop();
    }
    Ok(read != 0)
}

fn next_field<'a>(fields: &mut SplitAsciiWhitespace<'a>) -> io::Result<&'a str> {
    fields
        .next()
        .ok_or_else(|| invalid_data("Missing field in feature file"))
}

fn count(value: &str) -> io::Result<usize> {
    usize::try_from(parse_unsigned(value.as_bytes())?)
        .map_err(|_| invalid_data("Count in feature file is too large"))
}

fn read_mask(value: &str) -> io::Result<DictionaryMask> {
    parse_byte_bits(value.as_bytes()).map(DictionaryMask::new)
}
