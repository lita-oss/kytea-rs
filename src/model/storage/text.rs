use super::super::dictionary::DictionaryIndex;
use super::super::{
    Classifier, Dictionary, DictionaryCount, DictionaryEntryId, DictionaryId, DictionaryMask,
    DictionaryStateId, FeatureLookup, FeatureWeight, LanguageModel, LanguageModelOrder,
    LogProbability, ModelData, ModelEntry, ProbEntry, TranslationWeight, VocabularySize,
    WeightDictionary, WeightMultiplier, count, invalid,
};
use super::{NEG_INFINITY, tag_levels};

use crate::config::{parse_byte_bits, parse_float, parse_integer, parse_unsigned};
use crate::linear::{Bias, Cost, Solver, Tolerance};
use crate::text::write_decimal_with_precision;
use crate::{
    BeamWidth, CharacterId, ClassLabel, Config, CorpusFormat, DebugLevel, DictionaryOrder,
    NgramOrder, NgramWindow, StringUtil, TagCount, TagLevel, TagLimit, Text,
};

use std::io::{self, BufRead, Write};
use std::str;

impl ModelData {
    pub(crate) fn check_text_writable(&self) -> io::Result<()> {
        let models = self
            .segmenter
            .iter()
            .chain(self.global_models.iter().flatten())
            .chain(self.dictionary.iter().flat_map(|dictionary| {
                dictionary
                    .entries
                    .iter()
                    .flat_map(ModelEntry::levels)
                    .filter_map(|level| level.model.as_ref())
            }));
        for model in models {
            check_classifier(model)?;
        }
        Ok(())
    }
}

fn check_classifier(classifier: &Classifier) -> io::Result<()> {
    if classifier.labels().len() >= 2 && classifier.is_binary_only() {
        return Err(invalid(
            "cannot write a binary classifier as text because it has no named feature weights",
        ));
    }
    Ok(())
}

pub(super) fn read(
    src: &mut impl BufRead,
    config: &mut Config,
    strings: &mut StringUtil,
) -> io::Result<ModelData> {
    let mut line = Vec::new();
    config.set_bias(true);
    while read_line(src, &mut line)? && !line.is_empty() {
        let mut tokens = fields(&line);
        let name = next(&mut tokens)?;
        match name {
            b"-nows" => config.segment = false,
            b"-notags" => config.tag = false,
            b"-nobias" => config.set_bias(false),
            _ => apply_model_option(config, name, next(&mut tokens)?)?,
        }
    }
    read_line(src, &mut line)?;
    if line != b"characters" {
        return Err(invalid(format!(
            "Badly formatted file, expected 'characters', got '{}'",
            String::from_utf8_lossy(&line),
        )));
    }
    read_line(src, &mut line)?;
    strings.unserialize(&line)?;
    read_line(src, &mut line)?;

    let levels = tag_levels(config)?;
    let segmenter = read_classifier(src, strings, &mut line)?;
    let mut global_tags = Vec::with_capacity(levels.min(4096));
    let mut global_models = Vec::with_capacity(levels.min(4096));
    for _ in 0..levels {
        global_tags.push(read_word_list(src, strings, &mut line)?);
        global_models.push(read_classifier(src, strings, &mut line)?);
    }
    let dictionary = read_dictionary(src, strings, &mut line, |src, strings, line| {
        read_entry(src, strings, line, levels)
    })?;
    let subwords = read_dictionary(src, strings, &mut line, |src, strings, line| {
        read_prob_entry(src, strings, line, levels)
    })?;
    let mut language_models = Vec::with_capacity(levels.min(4096));
    for _ in 0..levels {
        language_models.push(read_language(src, strings, &mut line)?);
    }
    Ok(ModelData {
        segmenter,
        global_tags,
        global_models,
        dictionary,
        subwords,
        language_models,
    })
}

// Saved models use the upstream option names, independent of the executable CLI.
fn apply_model_option(config: &mut Config, name: &[u8], value: &[u8]) -> io::Result<()> {
    let bytes = value;
    let value = model_text(bytes)?;
    let unsigned = || parse_unsigned(bytes);
    let float = || parse_float(bytes);

    match name {
        b"-model" => config.model = value.into(),
        b"-full" => config.add_corpus(value, CorpusFormat::Full),
        b"-tok" => config.add_corpus(value, CorpusFormat::Tokenized),
        b"-part" => config.add_corpus(value, CorpusFormat::Partial),
        b"-conf" | b"-prob" => config.add_corpus(value, CorpusFormat::Probability),
        b"-dict" => config.add_dictionary(value),
        b"-subword" => config.add_subword_dictionary(value),
        b"-featout" => config.feature_output = value.into(),
        b"-feat" => config.feature_input = value.into(),
        b"-wordbound" => config.word_boundary = bytes.to_vec(),
        b"-tagbound" => config.tag_boundary = bytes.to_vec(),
        b"-elembound" => config.candidate_boundary = bytes.to_vec(),
        b"-unkbound" => config.unknown_boundary = bytes.to_vec(),
        b"-nobound" => config.no_boundary = bytes.to_vec(),
        b"-hasbound" => config.has_boundary = bytes.to_vec(),
        b"-skipbound" => config.skip_boundary = bytes.to_vec(),
        b"-wsconst" => config.segmentation_constraint = bytes.to_vec(),
        b"-unktag" => config.unknown_tag = bytes.to_vec(),
        b"-deftag" => config.default_tag = bytes.to_vec(),
        b"-debug" => config.debug = DebugLevel::new(unsigned()?),
        b"-in" => config.input_format = parse_format(bytes)?,
        b"-out" => config.set_output_format(parse_format(bytes)?),
        b"-encode" => config.encoding = value.parse()?,
        b"-global" | b"-notag" => {
            let level = unsigned()?.checked_sub(1).ok_or_else(|| {
                invalid(format!(
                    "Illegal setting {} for {} (must be 1 or greater)",
                    value,
                    String::from_utf8_lossy(name)
                ))
            })?;
            let level = count(level)?;
            if name == b"-global" {
                config.mark_global(TagLevel::new(level));
            } else {
                config.set_tag_enabled(TagLevel::new(level), false);
            }
        }
        b"-numtags" => config.num_tags = TagCount::new(unsigned()?),
        b"-tagmax" => config.tag_limit = TagLimit::new(unsigned()?),
        b"-unkbeam" => config.unknown_beam = BeamWidth::new(unsigned()?),
        b"-eps" => config.epsilon = Tolerance::new(float()?),
        b"-cost" => config.cost = Cost::new(float()?),
        b"-solver" => config.solver = Solver::new(parse_byte(bytes)?),
        b"-charw" => config.char_window = NgramWindow::new(parse_ngram_size(value)?),
        b"-charn" => config.char_order = NgramOrder::new(parse_ngram_size(value)?),
        b"-typew" => config.type_window = NgramWindow::new(parse_ngram_size(value)?),
        b"-typen" => config.type_order = NgramOrder::new(parse_ngram_size(value)?),
        b"-dictn" | b"-dicn" => {
            config.dictionary_order = DictionaryOrder::new(parse_ngram_size(value)?)
        }
        b"-unkn" => config.unknown_order = NgramOrder::new(parse_ngram_size(value)?),
        _ => {
            return Err(invalid(format!(
                "Unknown text-model option '{}'",
                String::from_utf8_lossy(name)
            )));
        }
    }
    Ok(())
}

fn parse_format(value: &[u8]) -> io::Result<CorpusFormat> {
    Ok(match value {
        b"full" => CorpusFormat::Full,
        b"tags" => CorpusFormat::Tags,
        b"tok" => CorpusFormat::Tokenized,
        b"part" => CorpusFormat::Partial,
        b"conf" | b"prob" => CorpusFormat::Probability,
        b"eda" => CorpusFormat::Eda,
        b"raw" => CorpusFormat::Raw,
        _ => {
            return Err(invalid(format!(
                "Unsupported corpus IO format '{}'",
                String::from_utf8_lossy(value)
            )));
        }
    })
}

pub(super) fn write(
    dst: &mut impl Write,
    config: &Config,
    strings: &mut StringUtil,
    data: &ModelData,
) -> io::Result<()> {
    if !config.segment {
        writeln!(dst, "-nows")?;
    }
    if !config.tag {
        writeln!(dst, "-notags")?;
    }
    writeln!(dst, "-numtags {}", config.num_tags)?;
    if config.bias.get() < 0.0 {
        writeln!(dst, "-nobias")?;
    }
    writeln!(dst, "-charw {}", config.char_window)?;
    writeln!(dst, "-charn {}", config.char_order)?;
    writeln!(dst, "-typew {}", config.type_window)?;
    writeln!(dst, "-typen {}", config.type_order)?;
    writeln!(dst, "-dicn {}", config.dictionary_order)?;
    dst.write_all(b"-eps ")?;
    write_decimal_with_precision(dst, config.epsilon.get(), 6)?;
    writeln!(dst, "\n-solver {}\n\ncharacters", config.solver.get())?;
    dst.write_all(&strings.serialize())?;
    dst.write_all(b"\n\n")?;

    let levels = tag_levels(config)?;
    write_classifier(dst, strings, data.segmenter.as_ref())?;
    for level in 0..levels {
        let tags = data.global_tags.get(level).map_or(&[][..], Vec::as_slice);
        write_word_list(dst, strings, tags)?;
        write_classifier(
            dst,
            strings,
            data.global_models.get(level).and_then(Option::as_ref),
        )?;
    }
    write_dictionary(
        dst,
        strings,
        data.dictionary.as_ref(),
        |dst, strings, entry| write_entry(dst, strings, entry, levels),
    )?;
    write_dictionary(
        dst,
        strings,
        data.subwords.as_ref(),
        |dst, strings, entry| write_prob_entry(dst, strings, entry, levels),
    )?;
    for level in 0..levels {
        write_language(
            dst,
            strings,
            data.language_models.get(level).and_then(Option::as_ref),
        )?;
    }
    Ok(())
}

fn model_text(bytes: &[u8]) -> io::Result<&str> {
    str::from_utf8(bytes).map_err(|e| invalid(format!("Invalid UTF-8 in text model: {e}")))
}

fn parse_byte(value: &[u8]) -> io::Result<u8> {
    u8::try_from(parse_unsigned(value)?).map_err(|_| invalid("Model value exceeds one byte"))
}

fn parse_ngram_size(value: &str) -> io::Result<u8> {
    let size = value
        .parse::<i8>()
        .map_err(|_| invalid("Invalid model n-gram size"))?;
    // Negative legacy values disable the setting.
    Ok(u8::try_from(size).unwrap_or(0))
}

fn read_line(src: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    let len = src.read_until(b'\n', line)?;
    model_text(line)?;
    if line.last() == Some(&b'\n') {
        line.pop();
    }
    Ok(len != 0)
}

fn fields(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    line.split(u8::is_ascii_whitespace)
        .filter(|value| !value.is_empty())
}

fn next<'a>(fields: &mut impl Iterator<Item = &'a [u8]>) -> io::Result<&'a [u8]> {
    fields
        .next()
        .ok_or_else(|| invalid("Missing field in text model"))
}

fn read_count(src: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<usize> {
    read_line(src, line)?;
    count(parse_unsigned(line)?)
}

fn read_word_list(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
) -> io::Result<Vec<Text>> {
    read_line(src, line)?;
    fields(line).map(|word| strings.encode(word)).collect()
}

fn write_word_list(dst: &mut impl Write, strings: &StringUtil, words: &[Text]) -> io::Result<()> {
    for (index, word) in words.iter().enumerate() {
        if index != 0 {
            dst.write_all(b" ")?;
        }
        strings.write_text(dst, word)?;
    }
    dst.write_all(b"\n")
}

fn read_classifier(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
) -> io::Result<Option<Classifier>> {
    read_line(src, line)?;
    if line.is_empty() {
        return Ok(None);
    }

    let mut model = Classifier::default();
    let mut features = None;
    loop {
        {
            let mut fields = fields(line);
            match fields.next() {
                Some(b"w") => break,
                Some(b"solver_type") => {
                    let value = next(&mut fields)?;
                    let solver = str::from_utf8(value)
                        .ok()
                        .and_then(Solver::from_name)
                        .ok_or_else(|| invalid("Unknown solver type"))?;
                    model.set_solver(solver);
                }
                Some(b"nr_class") => {
                    model.set_class_count(count(parse_unsigned(next(&mut fields)?)?)?)?
                }
                Some(b"label") => {
                    for index in 0..model.labels().len() {
                        let label = ClassLabel::new(parse_integer(next(&mut fields)?)?);
                        model.set_label(index, label)?;
                    }
                }
                Some(b"nr_feature") => features = Some(count(parse_unsigned(next(&mut fields)?)?)?),
                Some(b"bias") => model.set_bias(Bias::new(parse_float(next(&mut fields)?)?)),
                Some(b"mult") => {
                    model.set_multiplier(WeightMultiplier::new(parse_float(next(&mut fields)?)?))
                }
                Some(name) => {
                    return Err(invalid(format!(
                        "Unknown text in model file '{}'",
                        String::from_utf8_lossy(name)
                    )));
                }
                None => {}
            }
        }
        if !read_line(src, line)? {
            return Err(invalid("Unexpected end of classifier header"));
        }
    }
    let features = features.ok_or_else(|| invalid("Missing classifier feature count"))?;
    let weights = model.weight_count();
    let rows = features
        .checked_add(usize::from(model.bias().get() >= 0.0))
        .ok_or_else(|| invalid("Classifier has too many feature rows"))?;
    let mut feature = Vec::new();
    for index in 0..rows {
        if index < features {
            read_line(src, line)?;
            feature.clear();
            strings.encode_str_into(model_text(line)?, &mut feature)?;
            model.map_feature(&feature);
        }
        read_line(src, line)?;
        let mut fields = fields(line);
        for _ in 0..weights {
            let weight = FeatureWeight::from_float(parse_float(next(&mut fields)?)?);
            model.push_weight(weight);
        }
    }
    if model.feature_count() != features {
        return Err(invalid("Classifier has duplicate feature names"));
    }
    read_line(src, line)?;
    if !line.is_empty() && line != b" " {
        return Err(invalid(format!(
            "Bad line when expecting end of file: '{}'",
            String::from_utf8_lossy(line),
        )));
    }
    model.freeze_features();
    model.set_lookup(read_lookup(src, strings, line)?);
    Ok(Some(model))
}

fn write_classifier(
    dst: &mut impl Write,
    strings: &StringUtil,
    model: Option<&Classifier>,
) -> io::Result<()> {
    let Some(model) = model.filter(|model| model.labels().len() >= 2) else {
        return dst.write_all(b"\n");
    };
    check_classifier(model)?;
    let solver = model
        .solver()
        .name()
        .ok_or_else(|| invalid("Unknown solver type"))?;
    writeln!(dst, "solver_type {solver}")?;
    writeln!(dst, "nr_class {}", model.labels().len())?;
    dst.write_all(b"label")?;
    for label in model.labels() {
        write!(dst, " {label}")?;
    }
    writeln!(dst, "\nnr_feature {}", model.feature_count())?;
    dst.write_all(b"bias ")?;
    write_decimal_with_precision(dst, model.bias().get(), 16)?;
    dst.write_all(b"\nmult ")?;
    write_decimal_with_precision(dst, model.multiplier().get(), 16)?;
    dst.write_all(b"\nw\n")?;

    let mut rows = model.weights().iter().copied();
    for name in model.feature_names().skip(1) {
        strings.write_text(dst, name)?;
        dst.write_all(b"\n")?;
        write_weight_row(dst, &mut rows, model.weight_count())?;
    }
    if model.bias().get() >= 0.0 {
        write_weight_row(dst, &mut rows, model.weight_count())?;
    }
    dst.write_all(b"\n")?;
    write_lookup(dst, strings, model.lookup())
}

fn write_weight_row(
    dst: &mut impl Write,
    rows: &mut impl Iterator<Item = FeatureWeight>,
    columns: usize,
) -> io::Result<()> {
    for _ in 0..columns {
        let weight = rows
            .next()
            .ok_or_else(|| invalid("Missing classifier weights"))?;
        write_weight(dst, weight)?;
        dst.write_all(b" ")?;
    }
    dst.write_all(b"\n")
}

#[cfg(not(feature = "unquantized"))]
fn write_weight(dst: &mut impl Write, weight: FeatureWeight) -> io::Result<()> {
    write!(dst, "{weight}")
}

#[cfg(feature = "unquantized")]
fn write_weight(dst: &mut impl Write, weight: FeatureWeight) -> io::Result<()> {
    write_decimal_with_precision(dst, weight.get(), 6)
}

fn read_weights(src: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<Vec<FeatureWeight>> {
    let mut weights = Vec::new();
    read_weights_into(src, line, &mut weights)?;
    Ok(weights)
}

fn read_weights_into(
    src: &mut impl BufRead,
    line: &mut Vec<u8>,
    weights: &mut Vec<FeatureWeight>,
) -> io::Result<()> {
    read_line(src, line)?;
    for value in fields(line) {
        weights.push(FeatureWeight::from_float(parse_float(value)?));
    }
    Ok(())
}

fn read_weight_dictionary(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
) -> io::Result<Option<WeightDictionary>> {
    let mut weights = Vec::new();
    let dictionary = read_dictionary(src, strings, line, |src, _, line| {
        let start = weights.len();
        read_weights_into(src, line, &mut weights)?;
        Ok(start..weights.len())
    })?;
    Ok(dictionary.map(|dictionary| WeightDictionary::new(dictionary, weights)))
}

fn write_weights(dst: &mut impl Write, weights: &[FeatureWeight]) -> io::Result<()> {
    for (index, &weight) in weights.iter().enumerate() {
        if index != 0 {
            dst.write_all(b" ")?;
        }
        write_weight(dst, weight)?;
    }
    dst.write_all(b"\n")
}

fn read_lookup(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
) -> io::Result<Option<FeatureLookup>> {
    read_line(src, line)?;
    if line.is_empty() {
        return Ok(None);
    }
    if line != b"lookup" {
        return Err(invalid(format!(
            "Poorly formatted model: expecting 'lookup' but got {}",
            String::from_utf8_lossy(line),
        )));
    }
    Ok(Some(FeatureLookup {
        char_dict: read_weight_dictionary(src, strings, line)?,
        type_dict: read_weight_dictionary(src, strings, line)?,
        self_dict: read_weight_dictionary(src, strings, line)?,
        dictionary_weights: read_weights(src, line)?,
        biases: read_weights(src, line)?,
        tag_dictionary_weights: read_weights(src, line)?,
        tag_unknown_weights: read_weights(src, line)?,
    }))
}

fn write_lookup(
    dst: &mut impl Write,
    strings: &StringUtil,
    lookup: Option<&FeatureLookup>,
) -> io::Result<()> {
    let Some(lookup) = lookup else {
        return dst.write_all(b"\n");
    };
    writeln!(dst, "lookup")?;
    for dictionary in [&lookup.char_dict, &lookup.type_dict, &lookup.self_dict] {
        let Some(dictionary) = dictionary else {
            dst.write_all(b"0\n0\n")?;
            continue;
        };
        write_dictionary(
            dst,
            strings,
            Some(dictionary.dictionary()),
            |dst, _, range| write_weights(dst, dictionary.weights(range)),
        )?;
    }
    for weights in [
        &lookup.dictionary_weights,
        &lookup.biases,
        &lookup.tag_dictionary_weights,
        &lookup.tag_unknown_weights,
    ] {
        write_weights(dst, weights)?;
    }
    Ok(())
}

fn read_dictionary<E, R: BufRead>(
    src: &mut R,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
    mut read_entry: impl FnMut(&mut R, &mut StringUtil, &mut Vec<u8>) -> io::Result<E>,
) -> io::Result<Option<Dictionary<E>>> {
    read_line(src, line)?;
    let num_dicts = DictionaryCount::new(parse_byte(line)?);
    let size = read_count(src, line)?;
    if size == 0 {
        return Ok(None);
    }
    let mut index = DictionaryIndex::default();
    index.reserve_states(size.min(4096))?;
    for _ in 0..size {
        read_line(src, line)?;
        let failure = DictionaryStateId::new(parse_unsigned(next(&mut fields(line))?)?);
        index.push_state(failure, |state| {
            if let Some((_, mut transitions)) = model_text(line)?.split_once(' ') {
                while !transitions.is_empty() {
                    let mut chars = transitions.chars();
                    let character = chars
                        .next()
                        .ok_or_else(|| invalid("Missing dictionary transition character"))?;
                    let (id, fields) = if let Some(fields) = chars.as_str().strip_prefix(' ') {
                        // A transition label is one scalar, including a literal space or tab.
                        let mut bytes = [0; 4];
                        (
                            strings.map_char(character.encode_utf8(&mut bytes).as_bytes())?,
                            fields,
                        )
                    } else if character == ' ' {
                        // The empty spelling for the null ID precedes the separator.
                        (CharacterId::NULL, chars.as_str())
                    } else {
                        return Err(invalid("Missing dictionary transition separator"));
                    };
                    let (target, rest) = fields.split_once(' ').unwrap_or((fields, ""));
                    let target = DictionaryStateId::new(parse_unsigned(target.as_bytes())?);
                    state.add_transition(id, target);
                    transitions = rest;
                }
            }
            state.sort_transitions();

            read_line(src, line)?;
            for value in fields(line) {
                state.add_output(DictionaryEntryId::new(parse_unsigned(value)?));
            }
            read_line(src, line)?;
            let [branch] = line.as_slice() else {
                return Err(invalid("Badly formed model (branch indicator not found)"));
            };
            Ok(*branch == b'b')
        })?;
    }
    let size = read_count(src, line)?;
    let mut entries = Vec::with_capacity(size.min(4096));
    for _ in 0..size {
        entries.push(read_entry(src, strings, line)?);
    }
    Ok(Some(Dictionary::from_index(index, entries, num_dicts)))
}

fn write_dictionary<E, W: Write>(
    dst: &mut W,
    strings: &StringUtil,
    dictionary: Option<&Dictionary<E>>,
    mut write_entry: impl FnMut(&mut W, &StringUtil, &E) -> io::Result<()>,
) -> io::Result<()> {
    let Some(dictionary) = dictionary else {
        return dst.write_all(b"0\n0\n");
    };
    writeln!(dst, "{}", dictionary.num_dicts)?;
    let states = dictionary.states();
    writeln!(dst, "{}", states.len())?;
    if states.len() == 0 {
        return Ok(());
    }

    for state in states {
        write!(dst, "{}", state.failure)?;
        for &(character, next) in state.transitions {
            dst.write_all(b" ")?;
            strings.write_char(dst, character)?;
            write!(dst, " {next}")?;
        }
        dst.write_all(b"\n")?;
        write_number_list(dst, state.outputs, |dst, &id| write!(dst, "{id}"))?;
        dst.write_all(if state.branch { b"b\n" } else { b"n\n" })?;
    }
    writeln!(dst, "{}", dictionary.entries.len())?;
    for entry in &dictionary.entries {
        write_entry(dst, strings, entry)?;
    }
    Ok(())
}

fn read_entry(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
    levels: usize,
) -> io::Result<ModelEntry> {
    read_line(src, line)?;
    let mut entry = ModelEntry::new(strings.encode(line)?);
    entry.set_num_tags(levels);
    for level in entry.levels_mut() {
        level.tags = read_word_list(src, strings, line)?;
        read_line(src, line)?;
        level.tag_in_dicts = fields(line)
            .map(|value| parse_byte_bits(value).map(DictionaryMask::new))
            .collect::<io::Result<_>>()?;
    }
    read_line(src, line)?;
    for value in fields(line) {
        if let Ok(bit) = u8::try_from(parse_unsigned(value)?) {
            entry.in_dict.insert(DictionaryId::new(bit));
        }
    }
    for level in entry.levels_mut() {
        level.model = read_classifier(src, strings, line)?;
        if level
            .model
            .as_ref()
            .is_some_and(|model| model.labels().len() > level.tags.len())
        {
            return Err(invalid("Model classes exceed available tag classes"));
        }
    }
    Ok(entry)
}

fn write_entry(
    dst: &mut impl Write,
    strings: &StringUtil,
    entry: &ModelEntry,
    levels: usize,
) -> io::Result<()> {
    strings.write_text(dst, &entry.word)?;
    dst.write_all(b"\n")?;
    for index in 0..levels {
        let Some(level) = entry.levels().get(index) else {
            dst.write_all(b"\n\n")?;
            continue;
        };
        write_word_list(dst, strings, &level.tags)?;
        write_number_list(dst, &level.tag_in_dicts, |dst, &mask| {
            write!(dst, "{}", mask.get())
        })?;
    }
    let bits = (0..8)
        .map(DictionaryId::new)
        .filter(|&id| entry.is_in_dict(id));
    write_number_list(dst, bits, |dst, bit| write!(dst, "{bit}"))?;
    for index in 0..levels {
        write_classifier(
            dst,
            strings,
            entry
                .levels()
                .get(index)
                .and_then(|level| level.model.as_ref()),
        )?;
    }
    Ok(())
}

fn read_prob_entry(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
    levels: usize,
) -> io::Result<ProbEntry> {
    read_line(src, line)?;
    let mut entry = ProbEntry::new(strings.encode(line)?);
    entry.set_num_tags(levels);
    for level in entry.levels_mut() {
        level.tags = read_word_list(src, strings, line)?;
    }
    for level in entry.levels_mut() {
        read_line(src, line)?;
        level.probabilities = fields(line)
            .map(|value| parse_float(value).map(TranslationWeight::new))
            .collect::<io::Result<_>>()?;
        if level.probabilities.len() != level.tags.len() {
            return Err(invalid(format!(
                "Non-matching probability and tag values {} != {}",
                level.probabilities.len(),
                level.tags.len(),
            )));
        }
    }
    Ok(entry)
}

fn write_prob_entry(
    dst: &mut impl Write,
    strings: &StringUtil,
    entry: &ProbEntry,
    levels: usize,
) -> io::Result<()> {
    strings.write_text(dst, &entry.word)?;
    dst.write_all(b"\n")?;
    for index in 0..levels {
        write_word_list(
            dst,
            strings,
            entry
                .levels()
                .get(index)
                .map_or(&[], |level| level.tags.as_slice()),
        )?;
    }
    for index in 0..levels {
        let probabilities = entry
            .levels()
            .get(index)
            .map_or(&[][..], |level| level.probabilities.as_slice());
        write_number_list(dst, probabilities, |dst, &p| {
            write_decimal_with_precision(dst, p.get(), 6)
        })?;
    }
    Ok(())
}

fn write_number_list<W: Write, T>(
    dst: &mut W,
    values: impl IntoIterator<Item = T>,
    mut write_value: impl FnMut(&mut W, T) -> io::Result<()>,
) -> io::Result<()> {
    for (index, value) in values.into_iter().enumerate() {
        if index != 0 {
            dst.write_all(b" ")?;
        }
        write_value(dst, value)?;
    }
    dst.write_all(b"\n")
}

fn read_language(
    src: &mut impl BufRead,
    strings: &mut StringUtil,
    line: &mut Vec<u8>,
) -> io::Result<Option<LanguageModel>> {
    read_line(src, line)?;
    if line.is_empty() {
        return Ok(None);
    }
    let mut model = {
        let mut values = fields(line);
        if next(&mut values)? != b"lmn" {
            return Err(invalid("Badly formatted first line in LM"));
        }
        LanguageModel::new(LanguageModelOrder::new(parse_unsigned(next(&mut values)?)?))
    };
    read_line(src, line)?;
    {
        let mut values = fields(line);
        if next(&mut values)? != b"lmvocab" {
            return Err(invalid("Badly formatted second line in LM"));
        }
        model.vocabulary_size = VocabularySize::new(parse_unsigned(next(&mut values)?)?);
    }

    let space = strings.map_char(b" ")?;
    let mut key = Vec::new();
    while read_line(src, line)? && !line.is_empty() {
        let mut values = line.split(|&byte| byte == b'\t');
        let probability = LogProbability::new(parse_float(next(&mut values)?)?);
        let encoded = next(&mut values)?;
        key.clear();
        if encoded != b"<NULL>" {
            strings.encode_str_into(model_text(encoded)?, &mut key)?;
        }
        for id in &mut key {
            if *id == space {
                *id = CharacterId::NULL;
            }
        }
        let fallback = values
            .next()
            .map(|value| parse_float(value).map(LogProbability::new))
            .transpose()?
            .filter(|&value| value != NEG_INFINITY);
        model.push_ngram(
            &key,
            (probability != NEG_INFINITY).then_some(probability),
            fallback,
        );
    }
    model.sort_ngrams();
    Ok(Some(model))
}

fn write_language(
    dst: &mut impl Write,
    strings: &mut StringUtil,
    model: Option<&LanguageModel>,
) -> io::Result<()> {
    let Some(model) = model else {
        return dst.write_all(b"\n");
    };
    writeln!(dst, "lmn {}", model.order)?;
    writeln!(dst, "lmvocab {}", model.vocabulary_size)?;

    let space = strings.map_char(b" ")?;
    for (key, probability, fallback) in model.ngrams() {
        write_decimal_with_precision(dst, probability.unwrap_or(NEG_INFINITY).get(), 6)?;
        dst.write_all(b"\t")?;
        if key.is_empty() {
            dst.write_all(b"<NULL>")?;
        } else {
            for &id in key {
                strings.write_char(dst, if id == CharacterId::NULL { space } else { id })?;
            }
        }
        if let Some(fallback) = fallback {
            dst.write_all(b"\t")?;
            write_decimal_with_precision(dst, fallback.get(), 6)?;
        }
        dst.write_all(b"\n")?;
    }
    dst.write_all(b"\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::Encoding;

    #[test]
    fn negative_legacy_ngram_settings_are_disabled() -> io::Result<()> {
        let mut config = Config::default();
        apply_model_option(&mut config, b"-charw", b"-128")?;
        apply_model_option(&mut config, b"-typen", b"-1")?;
        apply_model_option(&mut config, b"-unkn", b"-1")?;
        apply_model_option(&mut config, b"-dicn", b"127")?;

        assert_eq!(config.char_window.get(), 0);
        assert_eq!(config.type_order.get(), 0);
        assert_eq!(config.unknown_order.get(), 0);
        assert_eq!(config.dictionary_order.get(), 127);
        Ok(())
    }

    #[test]
    fn reads_signed_and_unsigned_spellings_of_dictionary_masks() -> io::Result<()> {
        let mut strings = StringUtil::new(Encoding::Utf8);
        let mut line = Vec::new();
        let mut input = b"word\ntag1 tag2\n-128 255\n7\n\n".as_slice();

        let entry = read_entry(&mut input, &mut strings, &mut line, 1)?;

        assert_eq!(
            entry.levels()[0].tag_in_dicts,
            [DictionaryMask::new(128), DictionaryMask::new(255)]
        );
        assert!(entry.is_in_dict(DictionaryId::new(7)));
        Ok(())
    }

    #[test]
    fn language_records_keep_first_values_and_score_padded_contexts() -> io::Result<()> {
        let mut input = &b"lmn 3\nlmvocab 4\n-4\ta\t-0.5\n-999\t<NULL>\t-2\n-1\t a\t-3\n-7\ta\t-8\n-2\t  a\n-0.25\ta \n\n"[..];
        let mut strings = StringUtil::new(Encoding::Utf8);
        let mut line = Vec::new();
        let model = read_language(&mut input, &mut strings, &mut line)?.unwrap();

        #[cfg(feature = "predict")]
        {
            let a = [strings.map_char(b"a")?];
            let b = [strings.map_char(b"b")?];

            assert_eq!(model.score(&a), LogProbability::new(-2.0));
            assert_eq!(model.score_single(&a, 0), LogProbability::new(-2.0));
            assert_eq!(model.score_single(&a, 1), LogProbability::new(-3.25));
            assert_eq!(
                model.score_single(&b, 0),
                LogProbability::new(-2.0 + 0.25_f64.ln()),
            );
        }

        let mut output = Vec::new();
        write_language(&mut output, &mut strings, Some(&model))?;
        assert_eq!(
            output,
            b"lmn 3\nlmvocab 4\n-999\t<NULL>\t-2\n-2\t  a\n-1\t a\t-3\n-4\ta\t-0.5\n-0.25\ta \n\n",
        );
        Ok(())
    }
}
#[test]
fn text_classifier_reads_the_solver_on_the_first_line() -> io::Result<()> {
    use crate::{Encoding, linear};

    for solver in [linear::L2_LOGISTIC, linear::CRAMMER_SINGER] {
        let name = solver.name().unwrap();
        let text = format!(
            "solver_type {name}\nnr_class 2\nlabel 1 -1\nnr_feature 1\nbias -1\nmult 1\nw\nX0猫\n2 \n\n\n"
        );
        let mut codec = StringUtil::new(Encoding::Utf8);
        let mut line = Vec::new();
        let classifier = read_classifier(&mut text.as_bytes(), &mut codec, &mut line)?.unwrap();

        assert_eq!(classifier.solver(), solver);
        assert_eq!(classifier.weight_count(), 1);
        assert_eq!(classifier.weights(), [FeatureWeight::from_float(2.0)]);
    }
    Ok(())
}
#[test]
fn text_dictionary_round_trips_literal_whitespace_and_null_transitions() -> io::Result<()> {
    use crate::Encoding;

    let mut codec = StringUtil::new(Encoding::Utf8);
    let mut null_word = codec.encode(b"ab")?;
    null_word.insert(1, CharacterId::NULL);
    let keys = [
        codec.encode(b"a b")?,
        codec.encode(b"a\tb")?,
        codec.encode_str("a猫b")?,
        null_word,
    ];
    let dictionary = Dictionary::build(
        keys.iter().cloned().zip([0u32, 1, 2, 3]).collect(),
        DictionaryCount::default(),
    )?;
    let mut bytes = Vec::new();
    write_dictionary(&mut bytes, &codec, Some(&dictionary), |dst, _, value| {
        writeln!(dst, "{value}")
    })?;

    let mut line = Vec::new();
    let restored = read_dictionary(
        &mut bytes.as_slice(),
        &mut codec,
        &mut line,
        |src, _, line| {
            read_line(src, line)?;
            parse_unsigned(line)
        },
    )?
    .unwrap();
    for (expected, key) in (0..).zip(&keys) {
        assert_eq!(restored.find(key), Some(&expected));
    }
    Ok(())
}
