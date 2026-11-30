use super::*;

use crate::corpus::Corpus;
use crate::linear::{DUAL_L2_SQUARED_HINGE, L2_LOGISTIC, Solver};
use crate::model::{FeatureLookup, FeatureWeight, WeightMultiplier};
use crate::{ClassLabel, Confidence, TagCount};

use std::collections::BTreeMap;
use std::thread;

#[cfg(feature = "train")]
#[test]
fn trains_and_reloads_binary_and_text_models() -> io::Result<()> {
    use crate::NgramWindow;

    use std::env;
    use std::fs;
    use std::io::Cursor;
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let directory = env::temp_dir().join(format!(
        "{}-test-{}-{}",
        env!("CARGO_PKG_NAME"),
        process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir(&directory)?;
    let directory = Scratch(directory);

    let training = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/models/corpus.txt");
    let cache = directory.0.join("features.txt");
    let text_model = directory.0.join("model.txt");
    let binary_model = directory.0.join("model.bin");

    let mut config = Config::default();
    config.model = text_model.clone();
    config.model_format = ModelFormat::TEXT;
    config.feature_output = cache.clone();
    config.char_window = NgramWindow::new(4);
    config.add_corpus(training, CorpusFormat::Full);
    config.mark_global(TagLevel::FIRST);
    let mut trainer = KyTea::new(config);
    trainer.train_model()?;
    assert!(!text_model.exists());
    trainer.write_model(&text_model)?;

    let mut config = Config::default();
    config.model = binary_model.clone();
    config.feature_input = cache;
    config.char_window = NgramWindow::new(4);
    config.mark_global(TagLevel::FIRST);
    KyTea::new(config).train()?;

    let input = "すもももももももものうち．\n\n";
    let expected = concat!(include_str!("../../tests/models/corpus.txt"), "\n");
    for model in [&text_model, &binary_model] {
        let mut config = Config::default();
        config.input_format = CorpusFormat::Raw;
        let mut kytea = KyTea::new(config);
        kytea.read_model(model)?;
        let mut output = Vec::new();
        kytea
            .tokenizer()
            .analyze_corpus(&mut Cursor::new(input.as_bytes()), &mut output)?;
        assert_eq!(output, expected.as_bytes(), "{}", model.display());

        let mut tokenizer = kytea.tokenizer();
        let sentence = tokenizer.tokenize(input.trim_end())?;
        let expected = [
            ("すもも", "名詞"),
            ("も", "助詞"),
            ("もも", "名詞"),
            ("も", "助詞"),
            ("もも", "名詞"),
            ("の", "助詞"),
            ("うち", "名詞"),
            ("．", "補助記号"),
        ];
        assert_eq!(sentence.word_count(), expected.len());
        for (word, (surface, tag)) in sentence.words().zip(expected) {
            let (name, _) = word
                .analysis
                .tag(TagLevel::FIRST)
                .expect("part-of-speech tag");
            assert_eq!(
                tokenizer.strings().decode(word.surface)?,
                surface.as_bytes()
            );
            assert_eq!(tokenizer.strings().decode(name)?, tag.as_bytes());
        }
    }

    let mut kytea = KyTea::default();
    #[cfg(not(feature = "unquantized"))]
    kytea.read_model_from(&mut include_bytes!("../../tests/models/kytea/model.bin").as_slice())?;
    #[cfg(feature = "unquantized")]
    kytea.read_model(&binary_model)?;
    let mut resaved = Vec::new();
    kytea.write_model_to(&mut resaved)?;
    let mut config = Config::default();
    config.input_format = CorpusFormat::Raw;
    let mut kytea = KyTea::new(config);
    kytea.read_model_from(&mut Cursor::new(resaved))?;

    let mut output = Vec::new();
    kytea.analyze_corpus(&mut Cursor::new(input.as_bytes()), &mut output)?;
    assert_eq!(output, expected.as_bytes());

    let output_path = directory.0.join("cannot-convert.txt");
    kytea.config_mut().model_format = ModelFormat::TEXT;
    let error = kytea.write_model(&output_path).unwrap_err();
    assert!(error.to_string().contains("no named feature weights"));
    assert!(!output_path.exists());
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn tagging_uses_the_full_character_and_type_windows() -> io::Result<()> {
    use crate::NgramOrder;

    for (char_window, type_window) in [(2, 0), (0, 2)] {
        let mut config = Config::default();
        config.segment = false;
        config.input_format = CorpusFormat::Tokenized;
        config.char_window = NgramWindow::new(char_window);
        config.type_window = NgramWindow::new(type_window);
        config.char_order = NgramOrder::new(1);
        config.type_order = NgramOrder::new(1);

        let mut kytea = KyTea::new(config);
        let corpus = Corpus::new(
            CorpusFormat::Full,
            CorpusOptions::default(),
            kytea.strings(),
        )?;
        let mut reader = corpus.reader("甲 左 中/A\nあ 左 中/B\n".as_bytes());
        let mut sentences = Vec::new();
        while let Some(sentence) = reader.read_sentence(kytea.strings())? {
            sentences.push(sentence);
        }
        kytea.train_from_sentences(&sentences)?;

        let mut output = Vec::new();
        kytea.analyze_corpus(&mut "甲 左 中\nあ 左 中\n".as_bytes(), &mut output)?;

        assert_eq!(
            output,
            "甲/UNK 左/UNK 中/A\nあ/UNK 左/UNK 中/B\n".as_bytes(),
            "character window {char_window}, type window {type_window}"
        );
    }
    Ok(())
}

fn model_for_normalized_dictionary_lookup() -> io::Result<KyTea> {
    let mut config = Config::default();
    config.segment = false;
    config.num_tags = TagCount::new(1);
    let mut source = KyTea::new(config);
    let word = source.strings().encode("１".as_bytes())?;
    let tag = source.strings().encode("名詞".as_bytes())?;
    let mut entry = ModelEntry::new(word.clone());
    entry.set_num_tags(1);
    let tags = entry.levels_mut().first_mut().expect("one tag level");
    tags.tags.push(tag);
    tags.tag_in_dicts.push(DictionaryMask::EMPTY);
    source.set_dictionary(Some(Dictionary::build(
        BTreeMap::from([(word, entry)]),
        DictionaryCount::default(),
    )?));
    let mut model = Vec::new();
    source.write_model_to(&mut model)?;

    let mut kytea = KyTea::default();
    kytea.read_model_from(&mut model.as_slice())?;
    kytea.config_mut().input_format = CorpusFormat::Tokenized;
    Ok(kytea)
}

#[test]
fn loaded_model_tags_a_word_using_its_normalized_form() -> io::Result<()> {
    let kytea = model_for_normalized_dictionary_lookup()?;
    let mut output = Vec::new();
    kytea
        .tokenizer()
        .analyze_corpus(&mut b"1\n".as_slice(), &mut output)?;

    assert_eq!(output, "1/名詞\n".as_bytes());
    Ok(())
}

#[test]
fn tokenizers_share_loaded_model_and_isolate_new_characters() -> io::Result<()> {
    #[cfg(not(feature = "unquantized"))]
    let (mut kytea, known, tagged, unknown_tags) = {
        let mut kytea = KyTea::default();
        kytea.config_mut().segment = false;
        kytea.config_mut().input_format = CorpusFormat::Tokenized;
        kytea.read_model_from(
            &mut include_bytes!("../../tests/models/kytea-rs/model.bin").as_slice(),
        )?;
        (kytea, "すもも", "すもも/名詞/すもも", "/補助記号/補助記号")
    };
    #[cfg(feature = "unquantized")]
    let (mut kytea, known, tagged, unknown_tags) = (
        model_for_normalized_dictionary_lookup()?,
        "1",
        "1/名詞",
        "/補助記号",
    );
    kytea.config_mut().default_tag = "補助記号".as_bytes().to_vec();

    let check = |unknown: &str| -> io::Result<CharacterId> {
        let mut tokenizer = kytea.tokenizer();
        let id = tokenizer.strings().map_char(unknown.as_bytes())?;

        let input = format!("{known} {unknown}\n");
        let expected = format!("{tagged} {unknown}{unknown_tags}\n");
        let mut output = Vec::new();
        tokenizer.analyze_corpus(&mut input.as_bytes(), &mut output)?;

        assert_eq!(output, expected.as_bytes());
        assert_eq!(tokenizer.strings().decode(&[id])?, unknown.as_bytes());
        Ok(id)
    };

    let (first, second) = thread::scope(|scope| {
        let first = scope.spawn(|| check("😺"));
        let second = scope.spawn(|| check("🦊"));
        (first.join().unwrap(), second.join().unwrap())
    });

    let first = first?;
    assert_eq!(first, second?);
    assert_eq!(first, check("🦉")?);
    Ok(())
}

fn classifier_with_lookup(
    labels: &[i32],
    solver: Solver,
    lookup: FeatureLookup,
) -> io::Result<Classifier> {
    let mut classifier = Classifier::default();
    classifier.set_solver(solver);
    classifier.set_class_count(labels.len())?;
    for (index, &label) in labels.iter().enumerate() {
        classifier.set_label(index, ClassLabel::new(label))?;
    }
    classifier.set_multiplier(WeightMultiplier::new(1.0));
    classifier.set_lookup(Some(lookup));
    Ok(classifier)
}

fn weight(value: i16) -> FeatureWeight {
    #[cfg(feature = "unquantized")]
    let value = f64::from(value);
    FeatureWeight::new(value)
}

#[test]
fn tagging_keeps_the_context_of_words_after_an_existing_tag() -> io::Result<()> {
    let level = TagLevel::new(1);
    let mut kytea = KyTea::default();
    let first_tag = kytea.strings().encode_str("形状詞")?;
    let second_tag = kytea.strings().encode_str("名詞")?;
    kytea.data.global_tags = vec![vec![], vec![first_tag.clone(), second_tag.clone()]];
    let model = classifier_with_lookup(
        &[2, 1],
        DUAL_L2_SQUARED_HINGE,
        FeatureLookup {
            tag_dictionary_weights: [-8, 0, 8, 0].map(weight).into(),
            ..FeatureLookup::default()
        },
    )?;
    kytea.data.global_models = vec![None, Some(model)];

    let mut entries = BTreeMap::new();
    for (word, matching_level) in [("私", false), ("猫", true)] {
        let word = kytea.strings().encode(word.as_bytes())?;
        let mut entry = ModelEntry::new(word.clone());
        entry.in_dict = DictionaryMask::new(1);
        entry.set_num_tags(2);
        let [first, second] = entry.levels_mut() else {
            unreachable!();
        };
        first.tags.push(first_tag.clone());
        first.tag_in_dicts.push(DictionaryMask::new(1));
        second.tags = vec![first_tag.clone(), second_tag.clone()];
        second.tag_in_dicts = if matching_level {
            vec![DictionaryMask::EMPTY, DictionaryMask::new(1)]
        } else {
            vec![DictionaryMask::new(1), DictionaryMask::EMPTY]
        };
        entries.insert(word, entry);
    }
    kytea.set_dictionary(Some(Dictionary::build(entries, DictionaryCount::new(1))?));

    let corpus = Corpus::new(
        CorpusFormat::Full,
        CorpusOptions::default(),
        kytea.strings(),
    )?;
    let mut input = "私//代名詞 猫\n".as_bytes();
    let mut sentence = corpus.read_sentence(&mut input, kytea.strings())?.unwrap();
    kytea.tag(&mut sentence, level)?;

    let mut words = sentence.words();
    let (fixed, _) = words.next().unwrap().analysis.tag(level).unwrap();
    let (predicted, score) = words.next().unwrap().analysis.tag(level).unwrap();
    assert_eq!(kytea.strings().decode(fixed)?, "代名詞".as_bytes());
    assert_eq!(predicted.as_slice(), second_tag.as_slice());
    assert!(score.get() > 0.0);
    Ok(())
}

#[test]
fn one_global_tag_survives_model_reload() -> io::Result<()> {
    for format in [ModelFormat::BINARY, ModelFormat::TEXT] {
        let mut source = KyTea::default();
        source.config.segment = false;
        source.config.num_tags = TagCount::new(1);
        source.config.model_format = format;
        source.data.global_tags = vec![vec![source.strings().encode_str("名詞")?]];
        let mut model = Vec::new();
        source.write_model_to(&mut model)?;

        let mut kytea = KyTea::default();
        kytea.read_model_from(&mut model.as_slice())?;
        kytea.config.input_format = CorpusFormat::Tokenized;
        let mut input = "猫 犬\n".as_bytes();
        let mut output = Vec::new();
        kytea.analyze_corpus(&mut input, &mut output)?;
        assert_eq!(output, "猫/名詞 犬/名詞\n".as_bytes());
    }
    Ok(())
}

#[test]
fn probabilistic_segmentation_keeps_non_boundary_confidence() -> io::Result<()> {
    let mut kytea = KyTea::default();
    kytea.config.input_format = CorpusFormat::Raw;
    kytea.config.set_output_format(CorpusFormat::Partial);
    kytea.set_segmenter(Some(classifier_with_lookup(
        &[1, -1],
        L2_LOGISTIC,
        FeatureLookup {
            biases: vec![weight(-2)],
            ..FeatureLookup::default()
        },
    )?));

    let mut tokenizer = kytea.tokenizer();
    let mut sentence = tokenizer.tokenize("甲乙")?;
    let confidence = sentence.ws_confs[0];
    assert!((-1.0..-0.5).contains(&confidence.get()));
    tokenizer.segment(&mut sentence)?;
    assert_eq!(sentence.word_count(), 1);
    assert_eq!(sentence.ws_confs, [confidence]);

    let mut output = Vec::new();
    tokenizer.analyze_corpus(&mut "甲乙\n".as_bytes(), &mut output)?;
    assert_eq!(output, "甲-乙\n".as_bytes());
    Ok(())
}

#[test]
fn large_probabilistic_tag_logits_produce_finite_confidences() -> io::Result<()> {
    let mut kytea = KyTea::default();
    let mut model = classifier_with_lookup(
        &[2, 1],
        L2_LOGISTIC,
        FeatureLookup {
            biases: vec![weight(1)],
            ..FeatureLookup::default()
        },
    )?;
    model.set_multiplier(WeightMultiplier::new(1000.0));
    kytea.data.global_models = vec![Some(model)];
    kytea.data.global_tags = vec![vec![
        kytea.strings().encode_str("形状詞")?,
        kytea.strings().encode_str("名詞")?,
    ]];
    let corpus = Corpus::new(
        CorpusFormat::Tokenized,
        CorpusOptions::default(),
        kytea.strings(),
    )?;
    let mut sentence = corpus
        .read_sentence(&mut "猫\n".as_bytes(), kytea.strings())?
        .unwrap();

    kytea.tag(&mut sentence, TagLevel::FIRST)?;

    let word = sentence.words().next().unwrap();
    let [first, second] = word.analysis.candidates(TagLevel::FIRST) else {
        unreachable!();
    };
    assert_eq!(first.0.as_slice(), kytea.data.global_tags[0][1]);
    assert_eq!(first.1, Confidence::new(1.0));
    assert_eq!(second.1, Confidence::ZERO);
    Ok(())
}
