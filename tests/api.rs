#[cfg(all(feature = "train", feature = "predict"))]
use kytea_rs::{Confidence, Config, KyTea, StringUtil, TagLevel};
use kytea_rs::{Sentence, Word};

#[cfg(all(feature = "train", feature = "predict"))]
use std::io;
use std::io::ErrorKind;

#[cfg(all(feature = "train", feature = "predict"))]
fn tagged_word(strings: &mut StringUtil, surface: &str, tag: &str) -> io::Result<Word> {
    let surface = strings.encode_str(surface)?;
    let norm = strings.normalize(&surface)?;
    let tag = strings.encode_tag(tag.as_bytes())?;
    let mut word = Word::new(surface, norm);
    word.analysis
        .set_tag(TagLevel::FIRST, (tag, Confidence::new(100.0)))?;
    Ok(word)
}

#[cfg(all(feature = "train", feature = "predict"))]
#[test]
fn trains_and_predicts_from_caller_built_sentences() -> io::Result<()> {
    let mut config = Config::default();
    config.mark_global(TagLevel::FIRST);
    let mut kytea = KyTea::new(config);
    let training: &[&[(&str, &str)]] = &[
        &[("猫", "名詞"), ("が", "助詞"), ("好き", "形状詞")],
        &[
            ("私", "代名詞"),
            ("は", "助詞"),
            ("猫", "名詞"),
            ("が", "助詞"),
            ("好き", "形状詞"),
        ],
        &[("猫", "名詞"), ("が", "助詞"), ("見える", "動詞")],
    ];
    let sentences = training
        .iter()
        .map(|words| {
            let words = words
                .iter()
                .map(|&(surface, tag)| tagged_word(kytea.strings(), surface, tag))
                .collect::<io::Result<Vec<_>>>()?;
            Sentence::from_words(words)
        })
        .collect::<io::Result<Vec<_>>>()?;

    assert_eq!(
        sentences[0].ws_confs,
        [100.0, 100.0, -100.0].map(Confidence::new)
    );
    kytea.train_from_sentences(&sentences)?;
    assert!(kytea.config().model.is_empty());

    let level = TagLevel::FIRST;
    assert!(kytea.segmenter().is_some());
    assert!(kytea.global_classifier(level).is_some());
    assert_eq!(kytea.global_tags(level).len(), 5);
    let word = sentences[0].words().next().unwrap();
    assert_eq!(
        kytea
            .strings_ref()
            .decode(&kytea.dictionary().unwrap().find(word.norm).unwrap().word)?,
        "猫".as_bytes(),
    );

    let mut tokenizer = kytea.tokenizer();
    let surface = tokenizer.strings().encode_str("猫が好き")?;
    let norm = tokenizer.strings().normalize(&surface)?;
    let mut prediction = Sentence::new(surface, norm);
    tokenizer.analyze_sentence(&mut prediction)?;

    let output = prediction
        .words()
        .map(|word| {
            let (tag, _) = word.analysis.tag(level).unwrap();
            let strings = tokenizer.strings();
            Ok((strings.decode(word.surface)?, strings.decode(tag)?))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let expected = [("猫", "名詞"), ("が", "助詞"), ("好き", "形状詞")]
        .map(|(surface, tag)| (surface.as_bytes().to_vec(), tag.as_bytes().to_vec()));
    assert_eq!(output, expected);

    let error = kytea.train_from_sentences(&[]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(kytea.tokenizer().tokenize("猫が好き")?, prediction);

    let mut model = Vec::new();
    kytea.write_model_to(&mut model)?;
    let mut loaded = KyTea::default();
    loaded.read_model_from(&mut model.as_slice())?;
    assert_eq!(loaded.tokenizer().tokenize("猫が好き")?, prediction);
    Ok(())
}

#[test]
fn rejects_words_with_invalid_character_counts() {
    let id = kytea_rs::CharacterId::new(1);
    for word in [Word::new(vec![], vec![]), Word::new(vec![id], vec![])] {
        let error = Sentence::from_words([word]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
    }
}
