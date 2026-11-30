# kytea-rs

[![crates.io](https://img.shields.io/crates/v/kytea-rs.svg)](https://crates.io/crates/kytea-rs)
[![docs.rs](https://img.shields.io/docsrs/kytea-rs.svg)](https://docs.rs/kytea-rs)

This project, KyTea.rs, originally started as the Rust port of [KyTea](https://github.com/neubig/kytea).

# Usage

You can use KyTea through either executable binaries and the importable Rust library.

## As binary

The binaries are compatible with the UTF-8 model and corpus formats used by [KyTea](https://www.phontron.com/kytea/).

### Installation

#### Prebuilt binaries

Download and extract the prebuilt archive for your platform from [GitHub Releases](https://github.com/lita-oss/kytea-rs/releases).
Copy the `kytea` and `train-kytea` executables to a directory already on your `PATH`.

If `$HOME/.local/bin` is on your `PATH`, run these commands from the directory
containing the extracted executables.

```sh
mkdir -p "$HOME/.local/bin"
cp kytea train-kytea "$HOME/.local/bin/"
export PATH="$HOME/.local/bin:$PATH"
```

#### Build from source

With Git and Cargo installed, build and install both binaries.

```sh
git clone https://github.com/lita-oss/kytea-rs.git
cd kytea-rs
cargo install --locked --path .
```

### Training

Create a small annotated corpus and train a model.

```sh
printf '%s\n' '犬/名詞 が/助詞 走る/動詞' '鳥/名詞 が/助詞 飛ぶ/動詞' > sample.full
train-kytea --full sample.full --model sample.model
```

Run `train-kytea --help` for all training options.

### Prediction

Use the model to segment and tag a sentence.

```sh
printf '%s\n' '鳥が飛ぶ' | kytea --model sample.model
```

Run `kytea --help` for all prediction options.

## As library

The library is compatible with the UTF-8 model and corpus formats used by KyTea.

Add `kytea-rs` to your `Cargo.toml`.

```toml
[dependencies]
kytea-rs = "0.1"
```

### Training

Run this program as `src/main.rs` to create a sample corpus and save a trained model to `sample.model`.

```rust
use kytea_rs::{Config, CorpusFormat, KyTea};

use std::fs;

fn main() {
    let annotated = "犬/名詞 が/助詞 走る/動詞\n鳥/名詞 が/助詞 飛ぶ/動詞\n";
    fs::write("sample.full", annotated).unwrap();

    let mut config = Config::default();
    config.add_corpus("sample.full", CorpusFormat::Full);
    config.model = "sample.model".into();

    KyTea::new(config).train().unwrap();
}
```

### Prediction

Run this program as `src/main.rs` to load `sample.model` and print each word with its first tag, when available.

```rust
use kytea_rs::{KyTea, TagLevel};

fn main() {
    let mut kytea = KyTea::default();
    kytea.read_model("sample.model").unwrap();

    let mut tokenizer = kytea.tokenizer();
    let sentence = tokenizer.tokenize("鳥が飛ぶ").unwrap();
    let strings = tokenizer.strings();

    for word in sentence.words() {
        let surface = String::from_utf8(strings.decode(word.surface).unwrap()).unwrap();
        if let Some((tag, _)) = word.analysis.tag(TagLevel::FIRST) {
            let tag = String::from_utf8(strings.decode(tag).unwrap()).unwrap();
            println!("{surface}\t{tag}");
        } else {
            println!("{surface}");
        }
    }
}
```

For more usage examples and the API reference, see [docs.rs](https://docs.rs/kytea-rs/latest/kytea_rs/).

# Test

We have tests against the minimal models that can parse the sentence `すもももももももものうち．`.

The KyTea models, located at `tests/models/kytea`, were trained as

```sh
train-kytea -full ./tests/models/corpus.txt -charw 4 -model ./tests/models/kytea/model.bin
train-kytea -full ./tests/models/corpus.txt -charw 4 -modtext -model ./tests/models/kytea/model.txt
```

while the KyTea.rs models in `tests/models/kytea-rs` as

```sh
train-kytea --full ./tests/models/corpus.txt --char-window 4 --model ./tests/models/kytea-rs/model.bin
train-kytea --full ./tests/models/corpus.txt --char-window 4 --text-model --model ./tests/models/kytea-rs/model.txt
```

# License

The KyTea code is a Rust port licensed under Apache License 2.0.
Copyright 2009-2020, KyTea Development Team. [Apache license text](LICENSE-APACHE)

The LIBLINEAR code in `src/linear/` is a Rust port of the implementation
bundled with KyTea and is licensed under the BSD 3-Clause License.
[LIBLINEAR copyright notice and license text](LICENSE-BSD)
