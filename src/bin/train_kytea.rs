mod common;

use common::{flag, option, path_option};

use kytea_rs::linear::{Cost, Solver, Tolerance};
use kytea_rs::{
    CorpusFormat, DebugLevel, DictionaryOrder, KyTea, ModelFormat, NgramOrder, NgramWindow,
    TagLevel,
};

use clap::builder::{StringValueParser, TypedValueParser as _};
use clap::{ArgAction, Command, value_parser};

use std::path::PathBuf;
use std::process::ExitCode;

const CORPUS_OPTIONS: [(&str, CorpusFormat); 4] = [
    ("full", CorpusFormat::Full),
    ("tokenized", CorpusFormat::Tokenized),
    ("partial", CorpusFormat::Partial),
    ("probability", CorpusFormat::Probability),
];

fn main() -> ExitCode {
    let mut args = command().get_matches();
    let mut config = common::config(&mut args, DebugLevel::PROGRESS);

    // Corpus order determines the order of training examples across formats.
    let mut corpora = Vec::new();
    for (name, format) in CORPUS_OPTIONS {
        if let Some(indices) = args.indices_of(name) {
            let indices: Vec<_> = indices.collect();
            if let Some(paths) = args.remove_many::<PathBuf>(name) {
                corpora.extend(
                    indices
                        .into_iter()
                        .zip(paths)
                        .map(|(index, path)| (index, path, format)),
                );
            }
        }
    }
    corpora.sort_unstable_by_key(|(index, _, _)| *index);
    for (_, path, format) in corpora {
        config.add_corpus(path, format);
    }

    if let Some(paths) = args.remove_many::<PathBuf>("dictionary") {
        for path in paths {
            config.add_dictionary(path);
        }
    }
    if let Some(paths) = args.remove_many::<PathBuf>("subword") {
        for path in paths {
            config.add_subword_dictionary(path);
        }
    }
    if let Some(levels) = args.remove_many::<TagLevel>("global") {
        for level in levels {
            config.mark_global(level);
        }
    }
    if args.get_flag("text-model") {
        config.model_format = ModelFormat::TEXT;
    }
    config.set_bias(!args.get_flag("no-bias"));

    config.feature_input = args.remove_one("feature-input").unwrap_or_default();
    config.feature_output = args.remove_one("feature-output").unwrap_or_default();
    config.epsilon = args.remove_one("epsilon").unwrap_or(config.epsilon);
    config.cost = args.remove_one("cost").unwrap_or(config.cost);
    config.solver = args.remove_one("solver").unwrap_or(config.solver);

    config.char_window = args.remove_one("char-window").unwrap_or(config.char_window);
    config.char_order = args.remove_one("char-order").unwrap_or(config.char_order);
    config.type_window = args.remove_one("type-window").unwrap_or(config.type_window);
    config.type_order = args.remove_one("type-order").unwrap_or(config.type_order);
    config.dictionary_order = args
        .remove_one("dictionary-order")
        .unwrap_or(config.dictionary_order);
    config.unknown_order = args
        .remove_one("unknown-order")
        .unwrap_or(config.unknown_order);

    common::finish(KyTea::new(config).train())
}

fn command() -> Command {
    // Larger values cannot be represented by the signed bytes in existing models.
    let model_size = value_parser!(u8).range(..=127);

    common::command(
        "train-kytea",
        "Train a KyTea model",
        "Path for the trained model",
    )
    .after_help(
        "Corpus and dictionary options can be repeated. Training reads corpora in the order given.",
    )
    .args(
        [
            path_option("full", "CORPUS", "Fully annotated training corpus").short('f'),
            path_option(
                "tokenized",
                "CORPUS",
                "Tokenized training corpus without tags",
            )
            .short('t')
            .alias("tok"),
            path_option("partial", "CORPUS", "Partially annotated training corpus")
                .short('p')
                .alias("part"),
            path_option(
                "probability",
                "CORPUS",
                "Training corpus annotated with confidences",
            )
            .short('P')
            .aliases(["prob", "conf"]),
            path_option(
                "dictionary",
                "FILE",
                "Dictionary with one annotated word per line",
            )
            .short('d')
            .alias("dict"),
            path_option(
                "subword",
                "FILE",
                "Subword dictionary for unknown-word pronunciation",
            ),
        ]
        .map(|arg| arg.action(ArgAction::Append)),
    )
    .arg(
        option(
            "global",
            "LEVEL",
            "Train a global model for this tag level (one-based, repeatable)",
        )
        .short('g')
        .action(ArgAction::Append)
        .value_parser(
            value_parser!(u32)
                .range(1..)
                .map(|level| TagLevel::new(level.saturating_sub(1) as usize)),
        ),
    )
    .arg(flag("text-model", "Write a text model (default: binary)").alias("modtext"))
    .arg(
        path_option(
            "feature-input",
            "FILE",
            "Read training features produced by --feature-output",
        )
        .alias("feat"),
    )
    .arg(
        path_option(
            "feature-output",
            "FILE",
            "Write the features used for training",
        )
        .alias("featout"),
    )
    .next_help_heading("Classifier options")
    .arg(
        option("solver", "ID", "LIBLINEAR solver 0 through 7 (default: 1)")
            .value_parser(value_parser!(u8).range(0..=7).map(Solver::new)),
    )
    .arg(
        option("cost", "VALUE", "Classifier cost (default: 1)")
            .value_parser(StringValueParser::new().try_map(|value| value.parse().map(Cost::new)))
            .allow_negative_numbers(true),
    )
    .arg(
        option("epsilon", "VALUE", "Classifier stopping tolerance")
            .alias("eps")
            .value_parser(
                StringValueParser::new().try_map(|value| value.parse().map(Tolerance::new)),
            )
            .allow_negative_numbers(true),
    )
    .arg(flag("no-bias", "Omit the classifier bias feature").alias("nobias"))
    .args([
        option(
            "char-window",
            "SIZE",
            "Character feature window (default: 3)",
        )
        .alias("charw")
        .value_parser(model_size.map(NgramWindow::new)),
        option(
            "char-order",
            "ORDER",
            "Maximum character n-gram order (default: 3)",
        )
        .alias("charn")
        .value_parser(model_size.map(NgramOrder::new)),
        option(
            "type-window",
            "SIZE",
            "Character type feature window (default: 3)",
        )
        .alias("typew")
        .value_parser(model_size.map(NgramWindow::new)),
        option(
            "type-order",
            "ORDER",
            "Maximum character type n-gram order (default: 3)",
        )
        .alias("typen")
        .value_parser(model_size.map(NgramOrder::new)),
        option(
            "dictionary-order",
            "SIZE",
            "Group longer dictionary words with this length (default: 4)",
        )
        .aliases(["dictn", "dicn"])
        .value_parser(model_size.map(DictionaryOrder::new)),
        option(
            "unknown-order",
            "ORDER",
            "Unknown-word language model n-gram order (default: 3)",
        )
        .alias("unkn")
        .value_parser(model_size.map(NgramOrder::new)),
    ])
}
