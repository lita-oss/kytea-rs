//! Analyzes a prepared sentence and prints the tag candidates and their scores.
//!
//! Run with `cargo run --example api_example -- data/model.bin`.

use kytea_rs::text::write_decimal_with_precision;
use kytea_rs::{Config, KyTea, Sentence};

use std::env;
use std::io::{self, Write as _};
use std::path::PathBuf;

fn main() -> io::Result<()> {
    let mut config = Config::default();
    let path = env::args_os()
        .nth(1)
        .map_or_else(|| config.model_path().to_owned(), PathBuf::from);
    let mut kytea = KyTea::new(config);
    kytea.read_model(path)?;

    let mut tokenizer = kytea.tokenizer();
    let surface = tokenizer
        .strings()
        .encode("これはテストです。".as_bytes())?;
    let normalized = tokenizer.strings().normalize(&surface)?;
    let mut sentence = Sentence::new(surface, normalized);

    tokenizer.analyze_sentence(&mut sentence)?;

    let strings = tokenizer.strings();
    let mut out = io::stdout().lock();
    for word in sentence.words() {
        strings.write_text(&mut out, word.surface)?;
        for tags in word.analysis.tags() {
            out.write_all(b"\t")?;
            for (tag, score) in tags {
                out.write_all(b" ")?;
                strings.write_text(&mut out, tag)?;
                out.write_all(b"/")?;
                write_decimal_with_precision(&mut out, score.get(), 6)?;
            }
        }
        writeln!(out)?;
    }
    writeln!(out)
}
