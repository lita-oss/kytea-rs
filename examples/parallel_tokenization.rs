//! Tokenizes three sentences on OS threads that share one KyTea model.
//!
//! Run with `cargo run --release --example parallel_tokenization` to use
//! `tests/models/kytea-rs/model.bin`.
//! With `unquantized`, pass a compatible model path after `--` or set `KYTEA_MODEL`.

use kytea_rs::{Config, KyTea};

use std::env;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::thread;

fn main() -> io::Result<()> {
    let mut config = Config::default();
    let path = match env::args_os().nth(1) {
        Some(path) => PathBuf::from(path),
        #[cfg(not(feature = "unquantized"))]
        None if env::var_os("KYTEA_MODEL").is_none() => PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/models/kytea-rs/model.bin",
        )),
        None => config.model_path().to_owned(),
    };
    let mut kytea = KyTea::new(config);
    kytea.read_model(path)?;

    let kytea = &kytea;
    let inputs = [
        "すもももももももものうち．",
        "すももももものうち．",
        "もものうち．",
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
