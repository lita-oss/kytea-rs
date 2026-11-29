use kytea_rs::{Config, DebugLevel, Encoding, TagCount};

use clap::builder::TypedValueParser as _;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};

use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

pub(super) fn command(
    name: &'static str,
    about: &'static str,
    model_help: &'static str,
) -> Command {
    Command::new(name)
        .about(about)
        .version("0.4.8")
        .args_override_self(true)
        .arg(path_option("model", "MODEL", model_help).short('m'))
        .arg(
            option("encoding", "ENCODING", "Text encoding (UTF-8 only)")
                .short('e')
                .alias("encode")
                .value_parser(value_parser!(Encoding)),
        )
        .arg(
            option("debug", "LEVEL", "Diagnostic detail (0 is silent)")
                .value_parser(value_parser!(u32).map(DebugLevel::new)),
        )
        .arg(
            option("num-tags", "COUNT", "Number of tag levels")
                .alias("numtags")
                .value_parser(value_parser!(u32).map(TagCount::new)),
        )
        .arg(flag("no-segmentation", "Disable word segmentation").alias("nows"))
        .arg(flag("no-tags", "Disable tagging").alias("notags"))
        .next_help_heading("Corpus delimiters")
        .args([
            text_option("word-boundary", "Separator between words").alias("wordbound"),
            text_option("tag-boundary", "Separator before a tag").alias("tagbound"),
            text_option("candidate-boundary", "Separator between tag candidates")
                .alias("elembound"),
            text_option("unknown-boundary", "Marker for an unannotated boundary").alias("unkbound"),
            text_option("no-boundary", "Marker for the absence of a word boundary")
                .alias("nobound"),
            text_option("has-boundary", "Marker for a word boundary").alias("hasbound"),
            text_option("skip-boundary", "Marker for a skipped boundary").alias("skipbound"),
        ])
        .next_help_heading(None)
}

pub(super) fn option(name: &'static str, value: &'static str, help: &'static str) -> Arg {
    Arg::new(name).long(name).value_name(value).help(help)
}

pub(super) fn flag(name: &'static str, help: &'static str) -> Arg {
    Arg::new(name)
        .long(name)
        .action(ArgAction::SetTrue)
        .help(help)
}

pub(super) fn path_option(name: &'static str, value: &'static str, help: &'static str) -> Arg {
    option(name, value, help).value_parser(value_parser!(PathBuf))
}

fn text_option(name: &'static str, help: &'static str) -> Arg {
    option(name, "TEXT", help)
}

pub(super) fn config(args: &mut ArgMatches, debug_default: DebugLevel) -> Config {
    let mut config = Config::default();
    config.model = args.remove_one("model").unwrap_or_default();
    config.encoding = args.remove_one("encoding").unwrap_or_default();
    config.debug = args.remove_one("debug").unwrap_or(debug_default);
    config.segment = !args.get_flag("no-segmentation");
    config.tag = !args.get_flag("no-tags");
    config.num_tags = args.remove_one("num-tags").unwrap_or(config.num_tags);
    for (name, setting) in [
        ("word-boundary", &mut config.word_boundary),
        ("tag-boundary", &mut config.tag_boundary),
        ("candidate-boundary", &mut config.candidate_boundary),
        ("unknown-boundary", &mut config.unknown_boundary),
        ("no-boundary", &mut config.no_boundary),
        ("has-boundary", &mut config.has_boundary),
        ("skip-boundary", &mut config.skip_boundary),
    ] {
        set_text(args, name, setting);
    }
    config
}

pub(super) fn set_text(args: &mut ArgMatches, name: &str, setting: &mut Vec<u8>) {
    if let Some(value) = args.remove_one::<String>(name) {
        *setting = value.into_bytes();
    }
}

pub(super) fn finish(result: io::Result<()>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("KyTea error: {error}");
            ExitCode::FAILURE
        }
    }
}
