mod common;

use common::{flag, option};

use kytea_rs::{BeamWidth, CorpusFormat, DebugLevel, KyTea, TagLevel, TagLimit};

use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
use clap::{Arg, ArgAction, Command, value_parser};

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = command().get_matches();
    let mut config = common::config(&mut args, DebugLevel::SILENT);

    if let Some(format) = args.remove_one("input-format") {
        config.input_format = format;
    }
    if let Some(format) = args.remove_one("output-format") {
        config.set_output_format(format);
    }
    config.estimate_unknown = !args.get_flag("no-unknown");
    if let Some(levels) = args.remove_many::<TagLevel>("skip-tag") {
        for level in levels {
            config.set_tag_enabled(level, false);
        }
    }
    config.tag_limit = args.remove_one("tag-limit").unwrap_or(config.tag_limit);
    config.unknown_beam = args
        .remove_one("unknown-beam")
        .unwrap_or(config.unknown_beam);

    common::set_text(&mut args, "default-tag", &mut config.default_tag);
    common::set_text(&mut args, "unknown-tag", &mut config.unknown_tag);
    common::set_text(
        &mut args,
        "segmentation-constraint",
        &mut config.segmentation_constraint,
    );

    let paths = ["input", "output"]
        .into_iter()
        .filter_map(|name| args.remove_one::<PathBuf>(name))
        .collect();
    config.set_arguments(paths);

    common::finish(KyTea::new(config).analyze())
}

fn command() -> Command {
    common::command(
        "kytea",
        "Segment text into words and estimate tags",
        "Model to use for analysis",
    )
    .args([
        option(
            "input-format",
            "FORMAT",
            "Input corpus format (raw with segmentation, tokenized otherwise)",
        )
        .short('i')
        .alias("in")
        .value_parser(corpus_format(false)),
        option(
            "output-format",
            "FORMAT",
            "Output corpus format (default: full)",
        )
        .short('o')
        .alias("out")
        .value_parser(corpus_format(true)),
        flag(
            "no-unknown",
            "Disable unknown-word pronunciation estimation",
        )
        .alias("nounk"),
        option(
            "skip-tag",
            "LEVEL",
            "Skip this tag level (one-based, repeatable)",
        )
        .alias("notag")
        .action(ArgAction::Append)
        .value_parser(
            value_parser!(u32)
                .range(1..)
                .map(|level| TagLevel::new(level.saturating_sub(1) as usize)),
        ),
        option(
            "tag-limit",
            "COUNT",
            "Maximum candidates per tag (default: 3, 0 for no limit)",
        )
        .alias("tagmax")
        .value_parser(value_parser!(u32).map(TagLimit::new)),
        option(
            "unknown-beam",
            "WIDTH",
            "Unknown-word search beam (default: 50, 0 for full search)",
        )
        .alias("unkbeam")
        .value_parser(value_parser!(u32).map(BeamWidth::new)),
        option(
            "default-tag",
            "TEXT",
            "Tag for words without candidates (default: UNK)",
        )
        .alias("deftag"),
        option(
            "unknown-tag",
            "TEXT",
            "Marker to append to words absent from the dictionary",
        )
        .alias("unktag"),
        option(
            "segmentation-constraint",
            "TYPES",
            "Keep these adjacent character types together (such as D for digits)",
        )
        .alias("wsconst"),
    ])
    .arg(
        Arg::new("input")
            .value_name("INPUT")
            .index(1)
            .value_parser(value_parser!(PathBuf))
            .help("Input file (defaults to standard input)"),
    )
    .arg(
        Arg::new("output")
            .value_name("OUTPUT")
            .index(2)
            .value_parser(value_parser!(PathBuf))
            .help("Output file (defaults to standard output)"),
    )
}

fn corpus_format(allow_eda: bool) -> impl TypedValueParser<Value = CorpusFormat> {
    let formats = [
        PossibleValue::new("raw"),
        PossibleValue::new("full"),
        PossibleValue::new("tags"),
        PossibleValue::new("tokenized").alias("tok"),
        PossibleValue::new("partial").alias("part"),
        PossibleValue::new("probability").aliases(["prob", "conf"]),
    ];
    let eda = allow_eda.then(|| PossibleValue::new("eda"));
    PossibleValuesParser::new(formats.into_iter().chain(eda)).try_map(|value| {
        match value.as_str() {
            "raw" => Ok(CorpusFormat::Raw),
            "full" => Ok(CorpusFormat::Full),
            "tags" => Ok(CorpusFormat::Tags),
            "tokenized" | "tok" => Ok(CorpusFormat::Tokenized),
            "partial" | "part" => Ok(CorpusFormat::Partial),
            "probability" | "prob" | "conf" => Ok(CorpusFormat::Probability),
            "eda" => Ok(CorpusFormat::Eda),
            _ => Err("unsupported corpus format"),
        }
    })
}
