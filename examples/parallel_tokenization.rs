//! Tokenizes three sentences on OS threads that share one KyTea model.
//!
//! Run with `cargo run --release --example parallel_tokenization -- data/model.bin`.

use kytea_rs::{Config, KyTea};

use std::env;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::thread;

fn main() -> io::Result<()> {
    let mut config = Config::default();
    let path = env::args_os()
        .nth(1)
        .map_or_else(|| config.model_path().to_owned(), PathBuf::from);
    let mut kytea = KyTea::new(config);
    kytea.read_model(path)?;

    let kytea = &kytea;
    let inputs = [
        "これはテストです。",
        "猫が窓辺で眠っています。",
        "東京で電車に乗ります。",
    ];

    let results = thread::scope(|scope| {
        let workers = inputs.map(|input| {
            thread::Builder::new().spawn_scoped(scope, move || tokenize(kytea, input))
        });
        workers.map(|worker| {
            worker?
                .join()
                .map_err(|_| io::Error::other("Tokenization worker panicked"))?
        })
    });

    let mut out = io::stdout().lock();
    for result in results {
        out.write_all(&result?)?;
    }
    out.flush()
}

fn tokenize(kytea: &KyTea, input: &str) -> io::Result<Vec<u8>> {
    let mut tokenizer = kytea.tokenizer();
    let sentence = tokenizer.tokenize(input)?;

    let strings = tokenizer.strings();
    let mut line = Vec::with_capacity(input.len());
    for (index, word) in sentence.words().enumerate() {
        if index != 0 {
            line.push(b' ');
        }
        strings.write_text(&mut line, word.surface)?;
    }
    line.push(b'\n');
    Ok(line)
}
