#![cfg(any(feature = "train", feature = "predict"))]

#[cfg(feature = "predict")]
use std::env;
#[cfg(feature = "predict")]
use std::fs;
use std::io;
#[cfg(feature = "predict")]
use std::path::PathBuf;
#[cfg(feature = "predict")]
use std::process;
use std::process::Command;

#[cfg(feature = "predict")]
const KYTEA: &str = env!("CARGO_BIN_EXE_kytea");
#[cfg(feature = "train")]
const TRAIN_KYTEA: &str = env!("CARGO_BIN_EXE_train-kytea");

#[cfg(feature = "predict")]
struct Scratch(PathBuf);

#[cfg(feature = "predict")]
impl Scratch {
    fn new(case: &str) -> io::Result<Self> {
        let path = env::temp_dir().join(format!(
            "{}-cli-{}-{case}",
            env!("CARGO_PKG_NAME"),
            process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

#[cfg(feature = "predict")]
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn displays_help_and_version_with_short_and_long_options() -> io::Result<()> {
    for (binary, name, option) in [
        #[cfg(feature = "predict")]
        (KYTEA, "kytea", "-i, --input-format"),
        #[cfg(feature = "train")]
        (TRAIN_KYTEA, "train-kytea", "-f, --full"),
    ] {
        for flag in ["-h", "--help"] {
            let output = Command::new(binary).arg(flag).output()?;

            assert!(output.status.success(), "{name} {flag}");
            let help = String::from_utf8_lossy(&output.stdout);
            assert!(help.contains("Usage:"), "{name} {flag}: {help}");
            assert!(help.contains(option), "{name} {flag}: {help}");
            assert!(help.contains("-m, --model"), "{name} {flag}: {help}");
        }

        for flag in ["-V", "--version"] {
            let output = Command::new(binary).arg(flag).output()?;

            assert!(output.status.success(), "{name} {flag}");
            assert_eq!(output.stdout, format!("{name} 0.4.8\n").as_bytes());
        }
    }
    Ok(())
}

#[cfg(feature = "predict")]
#[test]
fn rejects_legacy_single_dash_long_option() -> io::Result<()> {
    let output = Command::new(KYTEA).arg("-nows").output()?;

    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("unexpected argument"), "{error}");
    Ok(())
}

#[cfg(feature = "train")]
#[test]
fn rejects_out_of_range_unsigned_training_options() -> io::Result<()> {
    for (option, value) in [
        ("--char-window", "-1"),
        ("--char-window", "128"),
        ("--num-tags", "-1"),
        ("--solver", "-1"),
    ] {
        let output = Command::new(TRAIN_KYTEA)
            .arg(format!("{option}={value}"))
            .output()?;

        assert_eq!(output.status.code(), Some(2), "{option}={value}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(option), "{error}");
    }
    Ok(())
}

#[cfg(all(feature = "train", feature = "predict"))]
#[test]
fn trains_and_analyzes_with_short_and_long_options() -> io::Result<()> {
    let directory = Scratch::new("valid")?;

    let training = directory.0.join("training.txt");
    let model = directory.0.join("model.txt");
    let input = directory.0.join("input.txt");
    let output = directory.0.join("output.txt");

    fs::write(&training, include_str!("models/corpus.txt").trim_end())?;
    fs::write(
        &input,
        "すもももももももものうち．\n\nすもももももももものうち．",
    )?;

    let trained = Command::new(TRAIN_KYTEA)
        .arg("-f")
        .arg(&training)
        .args([
            "-e",
            "UTF-8",
            "--global",
            "1",
            "--debug",
            "0",
            "--num-tags",
            "1",
            "--solver",
            "1",
            "--char-window",
            "4",
            "--cost",
            "1",
            "--epsilon",
            "0.1",
            "--text-model",
        ])
        .arg("--model")
        .arg(&model)
        .output()?;

    assert!(
        trained.status.success(),
        "{}",
        String::from_utf8_lossy(&trained.stderr)
    );
    let model_header = fs::read_to_string(&model)?;
    assert!(
        model_header
            .lines()
            .next()
            .is_some_and(|line| line.ends_with(" T utf8"))
    );

    let analyzed = Command::new(KYTEA)
        .arg("-m")
        .arg(&model)
        .args([
            "-i",
            "raw",
            "--output-format",
            "full",
            "--tag-limit",
            "3",
            "--unknown-beam",
            "50",
        ])
        .arg(&input)
        .arg(&output)
        .output()?;

    assert!(
        analyzed.status.success(),
        "{}",
        String::from_utf8_lossy(&analyzed.stderr)
    );
    assert!(analyzed.stdout.is_empty());
    assert_eq!(
        fs::read_to_string(output)?,
        concat!(
            include_str!("models/corpus.txt"),
            "\n",
            include_str!("models/corpus.txt"),
        )
    );
    Ok(())
}

#[cfg(all(feature = "predict", not(feature = "unquantized")))]
#[test]
fn analyzes_with_models_from_both_implementations() -> io::Result<()> {
    let directory = Scratch::new("model-fixtures")?;
    let input = directory.0.join("input.txt");
    fs::write(&input, "すもももももももものうち．")?;

    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models");
    for producer in ["kytea", "kytea-rs"] {
        for file in ["model.bin", "model.txt"] {
            let model = models.join(producer).join(file);
            let output = Command::new(KYTEA)
                .arg("--model")
                .arg(&model)
                .arg(&input)
                .output()?;

            assert!(
                output.status.success(),
                "{}: {}",
                model.display(),
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                output.stdout,
                include_bytes!("models/corpus.txt"),
                "{}",
                model.display()
            );
        }
    }
    Ok(())
}

#[test]
fn rejects_explicit_legacy_encoding_options() -> io::Result<()> {
    for binary in [
        #[cfg(feature = "predict")]
        KYTEA,
        #[cfg(feature = "train")]
        TRAIN_KYTEA,
    ] {
        for (flag, name, encoding) in [
            ("-e", "sjis", "Shift_JIS"),
            ("--encoding", "SHIFT_JIS", "Shift_JIS"),
            ("--encode", "Shift-JIS", "Shift_JIS"),
            ("-e", "euc", "EUC-JP"),
            ("--encoding", "EUC-JP", "EUC-JP"),
        ] {
            let output = Command::new(binary).args([flag, name]).output()?;

            assert_eq!(output.status.code(), Some(2), "{binary} {flag} {name}");
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(
                error.contains(&format!("{encoding} encoding is no longer supported")),
                "{error}"
            );
            assert!(error.contains("UTF-8 only"), "{error}");
        }
    }
    Ok(())
}

#[cfg(feature = "predict")]
#[test]
fn rejects_non_utf8_model_headers_before_reading_payload() -> io::Result<()> {
    let directory = Scratch::new("model-encoding")?;
    let model = directory.0.join("model");
    let version = if cfg!(feature = "unquantized") {
        "0.4.0NQ"
    } else {
        "0.4.0"
    };

    for format in ["B", "T"] {
        for (name, encoding) in [("sjis", "Shift_JIS"), ("euc", "EUC-JP")] {
            fs::write(&model, format!("KyTea {version} {format} {name}\n"))?;
            let output = Command::new(KYTEA).arg("--model").arg(&model).output()?;

            assert_eq!(output.status.code(), Some(1), "{format} {name}");
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(
                error.contains(&format!("{encoding} encoding is no longer supported")),
                "{error}"
            );
            assert!(error.contains("UTF-8 only"), "{error}");
        }
    }
    Ok(())
}

#[cfg(all(feature = "train", feature = "predict"))]
#[test]
fn rejects_legacy_corpus_bytes_in_training_and_analysis() -> io::Result<()> {
    let directory = Scratch::new("corpus-encoding")?;
    let model = directory.0.join("model.bin");

    #[cfg(not(feature = "unquantized"))]
    fs::copy(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/models/kytea-rs/model.bin"
        ),
        &model,
    )?;
    #[cfg(feature = "unquantized")]
    {
        let training = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/models/corpus.txt");
        let output = Command::new(TRAIN_KYTEA)
            .args(["--debug", "0", "--full", training, "--model"])
            .arg(&model)
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let saved_model = fs::read(&model)?;

    let corpus = directory.0.join("invalid.txt");
    let cases: [(&str, &[u8]); 2] = [("Shift_JIS", b"\x82\xa0\n"), ("EUC-JP", b"\xa4\xa2")];
    for (encoding, bytes) in cases {
        fs::write(&corpus, bytes)?;
        let trained = Command::new(TRAIN_KYTEA)
            .args(["--debug", "0", "--full"])
            .arg(&corpus)
            .arg("--model")
            .arg(&model)
            .output()?;
        assert_eq!(fs::read(&model)?, saved_model, "{encoding}");
        let analyzed = Command::new(KYTEA)
            .arg("--model")
            .arg(&model)
            .arg(&corpus)
            .output()?;

        for output in [trained, analyzed] {
            assert_eq!(output.status.code(), Some(1), "{encoding}");
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(error.contains("UTF-8"), "{encoding}: {error}");
        }
    }
    Ok(())
}
