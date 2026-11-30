use super::super::dictionary::DictionaryIndex;
use super::super::{
    Classifier, Dictionary, DictionaryCount, DictionaryEntryId, DictionaryMask, DictionaryStateId,
    FeatureLookup, FeatureWeight, LanguageModel, LanguageModelOrder, LogProbability, ModelData,
    ModelEntry, ProbEntry, TranslationWeight, VocabularySize, WeightDictionary, WeightMultiplier,
    count, invalid,
};
use super::{LEGACY_NGRAM_MAX, NEG_INFINITY, tag_levels};

use crate::linear::{Bias, Solver, Tolerance};
use crate::{
    CharacterId, ClassLabel, Config, DictionaryOrder, NgramOrder, NgramWindow, StringUtil,
    TagCount, Text,
};

use std::io::{self, BufRead, Write};

pub(super) fn read(
    src: &mut impl BufRead,
    config: &mut Config,
    util: &mut StringUtil,
) -> io::Result<ModelData> {
    let mut reader = Reader(src);
    config.segment &= reader.flag()?;
    config.tag &= reader.flag()?;
    config.num_tags = TagCount::new(reader.u32()?);
    config.char_window = NgramWindow::new(reader.ngram_size()?);
    config.char_order = NgramOrder::new(reader.ngram_size()?);
    config.type_window = NgramWindow::new(reader.ngram_size()?);
    config.type_order = NgramOrder::new(reader.ngram_size()?);
    config.dictionary_order = DictionaryOrder::new(reader.ngram_size()?);
    // The stored flag indicates that bias is disabled.
    config.set_bias(!reader.flag()?);
    config.epsilon = Tolerance::new(reader.f64()?);
    config.solver = Solver::new(reader.byte()?);
    let mut characters = Vec::new();
    reader.0.read_until(0, &mut characters)?;
    if characters.pop() != Some(0) {
        return Err(invalid("model character map is missing its terminator"));
    }
    util.unserialize(&characters)?;

    let num_tags = tag_levels(config)?;
    let mut data = ModelData {
        segmenter: reader.classifier()?,
        ..ModelData::default()
    };
    for _ in 0..num_tags {
        data.global_tags.push(reader.word_list()?);
        data.global_models.push(reader.classifier()?);
    }
    data.dictionary = reader.dictionary(|reader| reader.model_entry(num_tags))?;
    data.subwords = reader.dictionary(|reader| reader.prob_entry(num_tags))?;
    data.language_models = repeated(num_tags, || reader.language_model())?;
    Ok(data)
}

fn repeated<T>(count: usize, mut read: impl FnMut() -> io::Result<T>) -> io::Result<Vec<T>> {
    let mut values = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        values.push(read()?);
    }
    Ok(values)
}

struct Reader<'a, R>(&'a mut R);

impl<R: BufRead> Reader<'_, R> {
    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.0.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn byte(&mut self) -> io::Result<u8> {
        let [value] = self.array()?;
        Ok(value)
    }

    fn ngram_size(&mut self) -> io::Result<u8> {
        let size = self.byte()?;
        // Negative legacy values disable this feature.
        Ok(if size <= LEGACY_NGRAM_MAX { size } else { 0 })
    }

    fn flag(&mut self) -> io::Result<bool> {
        Ok(self.byte()? != 0)
    }

    fn u16(&mut self) -> io::Result<u16> {
        self.array().map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn i32(&mut self) -> io::Result<i32> {
        self.array().map(i32::from_le_bytes)
    }

    fn f64(&mut self) -> io::Result<f64> {
        self.array().map(f64::from_le_bytes)
    }

    #[cfg(not(feature = "unquantized"))]
    fn weight(&mut self) -> io::Result<FeatureWeight> {
        self.array()
            .map(|bytes| FeatureWeight::new(i16::from_le_bytes(bytes)))
    }

    #[cfg(feature = "unquantized")]
    fn weight(&mut self) -> io::Result<FeatureWeight> {
        self.f64().map(FeatureWeight::new)
    }

    fn list<T>(&mut self, mut read: impl FnMut(&mut Self) -> io::Result<T>) -> io::Result<Vec<T>> {
        repeated(count(self.u32()?)?, || read(self))
    }

    fn weights(&mut self) -> io::Result<Vec<FeatureWeight>> {
        self.list(Self::weight)
    }

    fn weight_dictionary(&mut self) -> io::Result<Option<WeightDictionary>> {
        let mut weights = Vec::new();
        let dictionary = self.dictionary(|reader| {
            let start = weights.len();
            for _ in 0..reader.u32()? {
                weights.push(reader.weight()?);
            }
            Ok(start..weights.len())
        })?;
        Ok(dictionary.map(|dictionary| WeightDictionary::new(dictionary, weights)))
    }

    fn text(&mut self) -> io::Result<Text> {
        self.list(|reader| reader.u16().map(CharacterId::new))
    }

    fn read_text_into(&mut self, text: &mut Text) -> io::Result<()> {
        let size = count(self.u32()?)?;
        text.clear();
        for _ in 0..size {
            text.push(CharacterId::new(self.u16()?));
        }
        Ok(())
    }

    fn word_list(&mut self) -> io::Result<Vec<Text>> {
        self.list(Self::text)
    }

    fn dictionary<E>(
        &mut self,
        read_entry: impl FnMut(&mut Self) -> io::Result<E>,
    ) -> io::Result<Option<Dictionary<E>>> {
        let num_dicts = DictionaryCount::new(self.byte()?);
        let size = count(self.u32()?)?;
        if size == 0 {
            return Ok(None);
        }
        let mut index = DictionaryIndex::default();
        index.reserve_states(size.min(4096))?;
        for _ in 0..size {
            let failure = DictionaryStateId::new(self.u32()?);
            index.push_state(failure, |state| {
                for _ in 0..self.u32()? {
                    let character = CharacterId::new(self.u16()?);
                    let target = DictionaryStateId::new(self.u32()?);
                    state.add_transition(character, target);
                }
                for _ in 0..self.u32()? {
                    state.add_output(DictionaryEntryId::new(self.u32()?));
                }
                self.flag()
            })?;
        }

        let entries = self.list(read_entry)?;
        Ok(Some(Dictionary::from_index(index, entries, num_dicts)))
    }

    fn lookup(&mut self) -> io::Result<Option<FeatureLookup>> {
        if !self.flag()? {
            return Ok(None);
        }

        Ok(Some(FeatureLookup {
            char_dict: self.weight_dictionary()?,
            type_dict: self.weight_dictionary()?,
            self_dict: self.weight_dictionary()?,
            dictionary_weights: self.weights()?,
            biases: self.weights()?,
            tag_dictionary_weights: self.weights()?,
            tag_unknown_weights: self.weights()?,
        }))
    }

    fn classifier(&mut self) -> io::Result<Option<Classifier>> {
        let num_classes = count(self.i32()?)?;
        if num_classes == 0 {
            return Ok(None);
        }

        let mut model = Classifier::default();
        model.mark_binary_only();
        model.set_solver(Solver::new(self.byte()?));
        model.set_labels(repeated(num_classes, || self.i32().map(ClassLabel::new))?)?;
        model.set_bias(Bias::new(if self.flag()? { 1.0 } else { -1.0 }));
        model.set_multiplier(WeightMultiplier::new(self.f64()?));
        model.set_lookup(self.lookup()?);
        Ok(Some(model))
    }

    fn model_entry(&mut self, num_tags: usize) -> io::Result<ModelEntry> {
        let mut entry = ModelEntry::new(self.text()?);
        entry.set_num_tags(num_tags);
        for level in entry.levels_mut() {
            let tag_count = count(self.u32()?)?;
            level.tags.reserve_exact(tag_count.min(4096));
            level.tag_in_dicts.reserve_exact(tag_count.min(4096));
            for _ in 0..tag_count {
                level.tags.push(self.text()?);
                level.tag_in_dicts.push(DictionaryMask::new(self.byte()?));
            }
        }
        entry.in_dict = DictionaryMask::new(self.byte()?);
        for level in entry.levels_mut() {
            level.model = self.classifier()?;
        }
        Ok(entry)
    }

    fn prob_entry(&mut self, num_tags: usize) -> io::Result<ProbEntry> {
        let mut entry = ProbEntry::new(self.text()?);
        entry.set_num_tags(num_tags);
        for level in entry.levels_mut() {
            let tag_count = count(self.u32()?)?;
            level.tags.reserve_exact(tag_count.min(4096));
            level.probabilities.reserve_exact(tag_count.min(4096));
            for _ in 0..tag_count {
                level.tags.push(self.text()?);
                level
                    .probabilities
                    .push(TranslationWeight::new(self.f64()?));
            }
        }
        Ok(entry)
    }

    fn language_model(&mut self) -> io::Result<Option<LanguageModel>> {
        let order = self.u32()?;
        if order == 0 {
            return Ok(None);
        }

        let mut model = LanguageModel::new(LanguageModelOrder::new(order));
        model.vocabulary_size = VocabularySize::new(self.u32()?);
        let order = count(order)?;
        let mut key = Vec::new();
        for _ in 0..self.u32()? {
            self.read_text_into(&mut key)?;
            let probability = LogProbability::new(self.f64()?);
            let fallback = if key.len() != order {
                LogProbability::new(self.f64()?)
            } else {
                NEG_INFINITY
            };
            model.push_ngram(
                &key,
                (probability != NEG_INFINITY).then_some(probability),
                (fallback != NEG_INFINITY).then_some(fallback),
            );
        }
        model.sort_ngrams();
        Ok(Some(model))
    }
}

pub(super) fn write(
    dst: &mut impl Write,
    config: &Config,
    util: &StringUtil,
    data: &ModelData,
) -> io::Result<()> {
    let mut writer = Writer(dst);

    writer.flag(config.segment)?;
    writer.flag(config.tag)?;
    let num_tags = tag_levels(config)?;
    writer.u32(config.num_tags.get())?;
    writer.byte(config.char_window.get())?;
    writer.byte(config.char_order.get())?;
    writer.byte(config.type_window.get())?;
    writer.byte(config.type_order.get())?;
    writer.byte(config.dictionary_order.get())?;
    writer.flag(config.bias.get() < 0.0)?;
    writer.f64(config.epsilon.get())?;
    writer.byte(config.solver.get())?;
    writer.0.write_all(&util.serialize())?;
    writer.byte(0)?;

    writer.classifier(data.segmenter.as_ref())?;
    for level in 0..num_tags {
        writer.word_list(data.global_tags.get(level).map_or(&[], Vec::as_slice))?;
        writer.classifier(data.global_models.get(level).and_then(Option::as_ref))?;
    }
    writer.dictionary(data.dictionary.as_ref(), |writer, entry| {
        writer.model_entry(entry, num_tags)
    })?;
    writer.dictionary(data.subwords.as_ref(), |writer, entry| {
        writer.prob_entry(entry, num_tags)
    })?;
    for level in 0..num_tags {
        writer.language_model(data.language_models.get(level).and_then(Option::as_ref))?;
    }
    Ok(())
}

struct Writer<'a, W>(&'a mut W);

impl<W: Write> Writer<'_, W> {
    fn byte(&mut self, value: u8) -> io::Result<()> {
        self.0.write_all(&[value])
    }

    fn flag(&mut self, value: bool) -> io::Result<()> {
        self.byte(u8::from(value))
    }

    fn u16(&mut self, value: u16) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn u32(&mut self, value: u32) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn size(&mut self, size: usize) -> io::Result<()> {
        self.u32(u32::try_from(size).map_err(|_| invalid("too many model entries"))?)
    }

    fn i32(&mut self, value: i32) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn f64(&mut self, value: f64) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn weights(&mut self, weights: &[FeatureWeight]) -> io::Result<()> {
        self.size(weights.len())?;
        for weight in weights {
            self.0.write_all(&weight.get().to_le_bytes())?;
        }
        Ok(())
    }

    fn text(&mut self, values: &[CharacterId]) -> io::Result<()> {
        self.size(values.len())?;
        for &value in values {
            self.u16(value.get())?;
        }
        Ok(())
    }

    fn word_list(&mut self, words: &[Text]) -> io::Result<()> {
        self.size(words.len())?;
        for word in words {
            self.text(word)?;
        }
        Ok(())
    }

    fn dictionary<E>(
        &mut self,
        dictionary: Option<&Dictionary<E>>,
        mut write_entry: impl FnMut(&mut Self, &E) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(dictionary) = dictionary else {
            self.byte(0)?;
            return self.u32(0);
        };
        if dictionary.num_dicts.get() > 8 {
            return Err(invalid(
                "only eight dictionaries can be stored in a binary model",
            ));
        }

        self.byte(dictionary.num_dicts.get())?;
        let states = dictionary.states();
        self.size(states.len())?;
        for state in states {
            self.u32(state.failure.get())?;
            self.size(state.transitions.len())?;
            for &(character, target) in state.transitions {
                self.u16(character.get())?;
                self.u32(target.get())?;
            }
            self.size(state.outputs.len())?;
            for &entry in state.outputs {
                self.u32(entry.get())?;
            }
            self.flag(state.branch)?;
        }

        self.size(dictionary.entries.len())?;
        for entry in &dictionary.entries {
            write_entry(self, entry)?;
        }
        Ok(())
    }

    fn lookup(&mut self, lookup: Option<&FeatureLookup>) -> io::Result<()> {
        self.flag(lookup.is_some())?;
        if let Some(lookup) = lookup {
            for dictionary in [&lookup.char_dict, &lookup.type_dict, &lookup.self_dict] {
                let Some(dictionary) = dictionary else {
                    self.byte(0)?;
                    self.u32(0)?;
                    continue;
                };
                self.dictionary(Some(dictionary.dictionary()), |writer, range| {
                    writer.weights(dictionary.weights(range))
                })?;
            }
            self.weights(&lookup.dictionary_weights)?;
            self.weights(&lookup.biases)?;
            self.weights(&lookup.tag_dictionary_weights)?;
            self.weights(&lookup.tag_unknown_weights)?;
        }
        Ok(())
    }

    fn classifier(&mut self, model: Option<&Classifier>) -> io::Result<()> {
        let Some(model) = model.filter(|model| model.labels().len() >= 2) else {
            return self.i32(0);
        };

        self.i32(
            i32::try_from(model.labels().len())
                .map_err(|_| invalid("too many classifier classes"))?,
        )?;
        self.byte(model.solver().get())?;
        for &label in model.labels() {
            self.i32(label.get())?;
        }
        self.flag(model.bias().get() >= 0.0)?;
        self.f64(model.multiplier().get())?;
        self.lookup(model.lookup())
    }

    fn model_entry(&mut self, entry: &ModelEntry, num_tags: usize) -> io::Result<()> {
        self.text(&entry.word)?;
        for index in 0..num_tags {
            let Some(level) = entry.levels().get(index) else {
                self.u32(0)?;
                continue;
            };
            let tags = &level.tags;
            let membership = &level.tag_in_dicts;
            if tags.len() != membership.len() {
                return Err(invalid(
                    "tag count differs from dictionary membership count",
                ));
            }
            self.size(tags.len())?;
            for (tag, &membership) in tags.iter().zip(membership) {
                self.text(tag)?;
                self.byte(membership.get())?;
            }
        }
        self.byte(entry.in_dict.get())?;
        for index in 0..num_tags {
            self.classifier(
                entry
                    .levels()
                    .get(index)
                    .and_then(|level| level.model.as_ref()),
            )?;
        }
        Ok(())
    }

    fn prob_entry(&mut self, entry: &ProbEntry, num_tags: usize) -> io::Result<()> {
        self.text(&entry.word)?;
        for index in 0..num_tags {
            let Some(level) = entry.levels().get(index) else {
                self.u32(0)?;
                continue;
            };
            let tags = &level.tags;
            let probabilities = &level.probabilities;
            if tags.len() != probabilities.len() {
                return Err(invalid("tag count differs from probability count"));
            }
            self.size(tags.len())?;
            for (tag, &probability) in tags.iter().zip(probabilities) {
                self.text(tag)?;
                self.f64(probability.get())?;
            }
        }
        Ok(())
    }

    fn language_model(&mut self, model: Option<&LanguageModel>) -> io::Result<()> {
        let Some(model) = model else {
            return self.u32(0);
        };

        self.u32(model.order.get())?;
        self.u32(model.vocabulary_size.get())?;
        let ngrams = model.ngrams();
        self.size(ngrams.len())?;
        let order = count(model.order.get())?;
        for (key, probability, fallback) in ngrams {
            self.text(key)?;
            self.f64(probability.unwrap_or(NEG_INFINITY).get())?;
            if key.len() != order {
                self.f64(fallback.unwrap_or(NEG_INFINITY).get())?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::Encoding;
    use std::io::Cursor;

    #[test]
    fn binary_scalars_use_little_endian() -> io::Result<()> {
        let expected = [
            &[0x34, 0x12][..],
            &[0x78, 0x56, 0x34, 0x12],
            &[0xfc, 0xfc, 0xfd, 0xfe],
            &[0, 0, 0, 0, 0, 0, 0x04, 0xc0],
            &[1, 0, 0, 0],
            #[cfg(not(feature = "unquantized"))]
            &[0x02, 0x01],
            #[cfg(feature = "unquantized")]
            &[0, 0, 0, 0, 0, 0x20, 0x70, 0x40],
        ]
        .concat();

        let mut input = expected.as_slice();
        let mut reader = Reader(&mut input);
        assert_eq!(reader.u16()?, 0x1234);
        assert_eq!(reader.u32()?, 0x1234_5678);
        assert_eq!(reader.i32()?, -0x0102_0304);
        assert_eq!(reader.f64()?, -2.5);
        let weight = FeatureWeight::from_float(258.0);
        assert_eq!(reader.weights()?, [weight]);
        assert!(input.is_empty());

        let mut bytes = Vec::new();
        let mut writer = Writer(&mut bytes);
        writer.u16(0x1234)?;
        writer.u32(0x1234_5678)?;
        writer.i32(-0x0102_0304)?;
        writer.f64(-2.5)?;
        writer.weights(&[weight])?;
        assert_eq!(bytes, expected);
        Ok(())
    }

    #[test]
    fn reads_legacy_signed_ngram_bytes() -> io::Result<()> {
        let mut input = [0x7f, 0x80, 0xff].as_slice();
        let mut reader = Reader(&mut input);

        assert_eq!(reader.ngram_size()?, 127);
        assert_eq!(reader.ngram_size()?, 0);
        assert_eq!(reader.ngram_size()?, 0);
        assert!(input.is_empty());
        Ok(())
    }

    #[test]
    fn binary_configuration_preserves_the_saved_bias_setting() -> io::Result<()> {
        for enabled in [true, false] {
            let mut config = Config::default();
            config.set_bias(enabled);
            let mut strings = StringUtil::new(Encoding::Utf8);
            let mut bytes = Vec::new();
            ModelData::default().write(&mut bytes, &config, &mut strings)?;

            let mut loaded = Config::default();
            loaded.set_bias(!enabled);
            let model = ModelData::read(&mut bytes.as_slice(), &mut loaded, &mut strings)?;
            assert_eq!(loaded.bias(), Bias::new(if enabled { 1.0 } else { -1.0 }));

            let mut roundtrip = Vec::new();
            model.write(&mut roundtrip, &loaded, &mut strings)?;
            assert_eq!(roundtrip, bytes);
        }
        Ok(())
    }

    #[test]
    fn loaded_index_can_be_written_without_named_weights() -> io::Result<()> {
        #[cfg(not(feature = "unquantized"))]
        let (bytes, word, weights, bias) = (
            include_bytes!("../../../tests/models/kytea-rs/model.bin").as_slice(),
            "す",
            &[0.0, 0.0, 0.0, 0.0, -4327.0, -11486.0, 21648.0, 25053.0][..],
            2415.0,
        );
        #[cfg(feature = "unquantized")]
        let model = {
            let mut strings = StringUtil::new(Encoding::Utf8);
            let mut classifier = Classifier::default();
            classifier.set_class_count(2)?;
            classifier.set_label(0, ClassLabel::new(1))?;
            classifier.set_label(1, ClassLabel::new(-1))?;
            let word = strings.encode_str("abc")?;
            let dictionary = Dictionary::build(
                [(word, 0..2)].into_iter().collect(),
                DictionaryCount::default(),
            )?;
            classifier.set_lookup(Some(FeatureLookup {
                char_dict: Some(WeightDictionary::new(
                    dictionary,
                    [12.0, 34.0].map(FeatureWeight::from_float).into(),
                )),
                biases: vec![FeatureWeight::from_float(42.0)],
                ..FeatureLookup::default()
            }));

            let before = ModelData {
                segmenter: Some(classifier),
                ..ModelData::default()
            };
            let mut bytes = Vec::new();
            before.write(&mut bytes, &Config::default(), &mut strings)?;
            bytes
        };
        #[cfg(feature = "unquantized")]
        let (bytes, word, weights, bias) = (model.as_slice(), "abc", &[12.0, 34.0][..], 42.0);

        let mut config = Config::default();
        let mut strings = StringUtil::new(Encoding::Utf8);
        let mut after = ModelData::read(&mut Cursor::new(bytes), &mut config, &mut strings)?;
        assert_eq!(config.bias, Bias::new(1.0));
        let word = strings.encode_str(word)?;
        let classifier = after.segmenter.as_mut().expect("segmentation model");
        classifier.build_lookup(
            &mut strings,
            config.char_window,
            config.type_window,
            DictionaryCount::default(),
            config.dictionary_order,
        )?;
        let lookup = classifier.lookup().expect("lookup");
        assert_eq!(lookup.biases, [FeatureWeight::from_float(bias)]);
        let weights: Vec<_> = weights
            .iter()
            .copied()
            .map(FeatureWeight::from_float)
            .collect();
        assert_eq!(
            lookup
                .char_dict
                .as_ref()
                .and_then(|index| index.find(&word)),
            Some(weights.as_slice()),
        );

        let mut roundtrip = Vec::new();
        after.write(&mut roundtrip, &config, &mut strings)?;
        assert_eq!(bytes, roundtrip);
        Ok(())
    }
}
