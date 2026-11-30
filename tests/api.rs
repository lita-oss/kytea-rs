#[cfg(all(feature = "train", feature = "predict"))]
use kytea_rs::corpus::Corpus;
#[cfg(all(feature = "train", feature = "predict"))]
use kytea_rs::{
    Confidence, Config, CorpusFormat, CorpusOptions, KyTea, NgramWindow, StringUtil, TagLevel,
};
use kytea_rs::{Sentence, Word};

#[cfg(all(feature = "train", feature = "predict"))]
use std::io;
use std::io::ErrorKind;

#[cfg(all(feature = "train", feature = "predict"))]
fn tagged_word(strings: &mut StringUtil, annotated: &str) -> io::Result<Word> {
    let mut fields = annotated.split('/');
    let surface = strings.encode_str(fields.next().unwrap())?;
    let norm = strings.normalize(&surface)?;
    let mut word = Word::new(surface, norm);
    for (level, tag) in fields.enumerate() {
        let tag = strings.encode_tag(tag.as_bytes())?;
        word.analysis
            .set_tag(TagLevel::new(level), (tag, Confidence::new(100.0)))?;
    }
    Ok(word)
}

#[cfg(all(feature = "train", feature = "predict"))]
#[test]
fn trains_and_predicts_from_caller_built_sentences() -> io::Result<()> {
    fn write_sentence(strings: &mut StringUtil, sentence: &Sentence) -> io::Result<Vec<u8>> {
        let mut corpus = Corpus::new(CorpusFormat::Full, CorpusOptions::default(), strings)?;
        let mut output = Vec::new();
        corpus.write_sentence(&mut output, strings, sentence, Confidence::ZERO)?;
        Ok(output)
    }

    let annotated = include_str!("models/corpus.txt");
    let input = "すもももももももものうち．";
    let mut config = Config::default();
    config.char_window = NgramWindow::new(4);
    config.mark_global(TagLevel::FIRST);
    let mut kytea = KyTea::new(config);
    let sentences = annotated
        .lines()
        .map(|line| {
            let words = line
                .split_ascii_whitespace()
                .map(|word| tagged_word(kytea.strings(), word))
                .collect::<io::Result<Vec<_>>>()?;
            Sentence::from_words(words)
        })
        .collect::<io::Result<Vec<_>>>()?;

    assert_eq!(
        sentences[0].ws_confs,
        [
            -100.0, -100.0, 100.0, 100.0, -100.0, 100.0, 100.0, -100.0, 100.0, 100.0, -100.0, 100.0
        ]
        .map(Confidence::new)
    );
    kytea.train_from_sentences(&sentences)?;
    assert!(kytea.config().model.is_empty());

    let level = TagLevel::FIRST;
    assert!(kytea.segmenter().is_some());
    assert!(kytea.global_classifier(level).is_some());
    assert_eq!(kytea.global_tags(level).len(), 3);
    let word = sentences[0].words().next().unwrap();
    assert_eq!(
        kytea
            .strings_ref()
            .decode(&kytea.dictionary().unwrap().find(word.norm).unwrap().word)?,
        "すもも".as_bytes(),
    );

    let mut tokenizer = kytea.tokenizer();
    let surface = tokenizer.strings().encode_str(input)?;
    let norm = tokenizer.strings().normalize(&surface)?;
    let mut prediction = Sentence::new(surface, norm);
    tokenizer.analyze_sentence(&mut prediction)?;

    let output = write_sentence(tokenizer.strings(), &prediction)?;
    assert_eq!(output, annotated.as_bytes());

    #[cfg(not(feature = "unquantized"))]
    {
        let mut original = KyTea::default();
        original.read_model_from(&mut include_bytes!("models/kytea/model.bin").as_slice())?;
        let mut tokenizer = original.tokenizer();
        let reference = tokenizer.tokenize(input)?;
        assert_eq!(output, write_sentence(tokenizer.strings(), &reference)?);
    }

    let error = kytea.train_from_sentences(&[]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(kytea.tokenizer().tokenize(input)?, prediction);

    let mut model = Vec::new();
    kytea.write_model_to(&mut model)?;
    let mut loaded = KyTea::default();
    loaded.read_model_from(&mut model.as_slice())?;
    assert_eq!(loaded.tokenizer().tokenize(input)?, prediction);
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
