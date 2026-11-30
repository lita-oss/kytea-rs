use super::{LogProbability, ModelData, count, invalid};

use crate::{Config, ModelFormat, StringUtil};

use std::io::{self, BufRead, Write};

mod binary;
mod text;

#[cfg(not(feature = "unquantized"))]
const VERSION: &str = "0.4.0";
#[cfg(feature = "unquantized")]
const VERSION: &str = "0.4.0NQ";

const NEG_INFINITY: LogProbability = LogProbability::new(-999.0);
const LEGACY_NGRAM_MAX: u8 = i8::MAX as u8;

fn tag_levels(config: &Config) -> io::Result<usize> {
    count(config.num_tags.get())
}

impl ModelData {
    pub(crate) fn check_ngram_settings(config: &Config) -> io::Result<()> {
        for (name, size) in [
            ("character n-gram window", config.char_window.get()),
            ("character n-gram order", config.char_order.get()),
            ("character type n-gram window", config.type_window.get()),
            ("character type n-gram order", config.type_order.get()),
            ("dictionary order", config.dictionary_order.get()),
        ] {
            if size > LEGACY_NGRAM_MAX {
                return Err(invalid(format!(
                    "Model {name} must be at most {LEGACY_NGRAM_MAX}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn check_character_table(format: ModelFormat, util: &StringUtil) -> io::Result<()> {
        match format {
            ModelFormat::BINARY if util.contains_char('\0') => Err(invalid(
                "the binary model character table cannot contain NUL",
            )),
            ModelFormat::TEXT if util.contains_char('\n') => Err(invalid(
                "the text model character table cannot contain a newline",
            )),
            _ => Ok(()),
        }
    }

    pub(crate) fn check_binary_writable(&self, config: &Config) -> io::Result<()> {
        if self
            .language_models
            .iter()
            .take(tag_levels(config)?)
            .flatten()
            .any(|model| model.order.get() == 0)
        {
            return Err(invalid(
                "a zero-order language model cannot be stored in a binary model",
            ));
        }
        Ok(())
    }

    pub(crate) fn read(
        src: &mut impl BufRead,
        config: &mut Config,
        util: &mut StringUtil,
    ) -> io::Result<Self> {
        let mut header = String::new();
        src.read_line(&mut header)?;
        let mut fields = header.split_ascii_whitespace();

        let [Some("KyTea"), Some(version), Some(format), Some(encoding)] =
            [fields.next(), fields.next(), fields.next(), fields.next()]
        else {
            return Err(invalid("badly formed model header"));
        };

        let encoding = encoding.parse()?;
        if version != VERSION {
            return Err(invalid(format!(
                "incompatible model version (expected {VERSION}, found {version})"
            )));
        }
        config.encoding = encoding;
        *util = StringUtil::new(encoding);

        match format {
            "B" => binary::read(src, config, util),
            "T" => text::read(src, config, util),
            _ => Err(invalid("illegal model format")),
        }
    }

    pub(crate) fn write(
        &self,
        dst: &mut impl Write,
        config: &Config,
        util: &mut StringUtil,
    ) -> io::Result<()> {
        let format = config.model_format;
        Self::check_ngram_settings(config)?;
        Self::check_character_table(format, util)?;
        if format == ModelFormat::BINARY {
            self.check_binary_writable(config)?;
        }
        match format {
            ModelFormat::BINARY | ModelFormat::TEXT => writeln!(
                dst,
                "KyTea {VERSION} {} {}",
                char::from(format.get()),
                util.encoding().name()
            )?,
            _ => return Err(invalid("illegal model format")),
        }
        match format {
            ModelFormat::BINARY => binary::write(dst, config, util, self),
            _ => text::write(dst, config, util, self),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::model::{LanguageModel, LanguageModelOrder};
    use crate::{Encoding, NgramWindow, TagCount};

    #[cfg(not(feature = "unquantized"))]
    #[test]
    fn reads_models_from_both_implementations() -> io::Result<()> {
        use std::fs::File;
        use std::io::BufReader;
        use std::path::Path;

        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/models");
        for producer in ["kytea", "kytea-rs"] {
            for file in ["model.bin", "model.txt"] {
                let path = models.join(producer).join(file);
                let mut input = BufReader::new(File::open(&path)?);
                let mut config = Config::default();
                let mut strings = StringUtil::new(Encoding::Utf8);
                let model = ModelData::read(&mut input, &mut config, &mut strings)
                    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

                assert_eq!(
                    config.char_window,
                    NgramWindow::new(4),
                    "{}",
                    path.display()
                );
                assert_eq!(config.num_tags, TagCount::new(2), "{}", path.display());
                assert!(model.segmenter.is_some(), "{}", path.display());

                let word = strings.encode_str("すもも")?;
                let entry = model
                    .dictionary
                    .as_ref()
                    .and_then(|dict| dict.find(&word))
                    .unwrap_or_else(|| panic!("{}: missing すもも", path.display()));
                let [pos, reading] = entry.levels() else {
                    panic!("{}: expected two tag levels", path.display());
                };
                assert_eq!(
                    pos.tags,
                    [strings.encode_str("名詞")?],
                    "{}",
                    path.display()
                );
                assert_eq!(reading.tags, [word], "{}", path.display());
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_ngram_settings_outside_the_legacy_storage_range() {
        for format in [ModelFormat::BINARY, ModelFormat::TEXT] {
            let mut config = Config::default();
            config.model_format = format;
            config.char_window = NgramWindow::new(128);
            let mut util = StringUtil::new(Encoding::Utf8);
            let mut bytes = Vec::new();

            let error = ModelData::default()
                .write(&mut bytes, &config, &mut util)
                .unwrap_err();

            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("n-gram window"));
            assert!(bytes.is_empty());
        }
    }

    #[test]
    fn rejects_character_table_delimiters_before_writing_a_model() {
        for (format, delimiter) in [(ModelFormat::BINARY, "\0"), (ModelFormat::TEXT, "\n")] {
            let mut config = Config::default();
            config.model_format = format;
            let mut util = StringUtil::new(Encoding::Utf8);
            util.encode_str(delimiter).unwrap();
            let mut bytes = Vec::new();

            let error = ModelData::default()
                .write(&mut bytes, &config, &mut util)
                .expect_err("delimiter was written into the character table");

            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("character table"), "{error}");
            assert!(bytes.is_empty());
        }
    }

    #[test]
    fn binary_format_reserves_zero_for_an_absent_language_model() -> io::Result<()> {
        let mut config = Config::default();
        config.num_tags = TagCount::new(1);
        let mut util = StringUtil::new(Encoding::Utf8);
        let model = ModelData {
            language_models: vec![Some(LanguageModel::new(LanguageModelOrder::new(0)))],
            ..ModelData::default()
        };
        let mut bytes = Vec::new();

        let error = model
            .write(&mut bytes, &config, &mut util)
            .expect_err("zero-order language model was written");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("zero-order"));
        assert!(bytes.is_empty());

        config.model_format = ModelFormat::TEXT;
        model.write(&mut bytes, &config, &mut util)?;
        let text = ModelData::read(&mut bytes.as_slice(), &mut config, &mut util)?;
        assert_eq!(text.language_models[0].as_ref().unwrap().order.get(), 0);
        Ok(())
    }

    #[test]
    fn rejects_non_utf8_model_encodings_before_reading_payload() {
        for format in ['B', 'T'] {
            for encoding in ["sjis", "Shift_JIS", "euc", "EUC-JP"] {
                let header = format!("KyTea {VERSION} {format} {encoding}\n");
                let mut input = header.as_bytes();
                let mut config = Config::default();
                let mut util = StringUtil::new(Encoding::Utf8);

                let error = ModelData::read(&mut input, &mut config, &mut util)
                    .expect_err("legacy model encoding was accepted");
                assert_eq!(error.kind(), io::ErrorKind::Unsupported, "{header}");
                assert!(error.to_string().contains("UTF-8"), "{error}");
            }
        }
    }

    #[test]
    fn rejects_invalid_utf8_in_model_text() {
        let header = format!("KyTea {VERSION} T utf8");
        let invalid_header = [header.as_bytes(), b" \x82\xa0\n"].concat();
        #[cfg(not(feature = "unquantized"))]
        let invalid_body = {
            let mut model = include_bytes!("../../../tests/models/kytea/model.txt").to_vec();
            let field = b"solver_type L2R_L2LOSS_SVC_DUAL";
            let start = model
                .windows(field.len())
                .position(|bytes| bytes == field)
                .expect("model contains the segmentation classifier solver");
            let value = start + b"solver_type ".len();
            model[value..value + 2].copy_from_slice(b"\x82\xa0");
            model
        };
        #[cfg(feature = "unquantized")]
        let invalid_body = [
            header.as_bytes(),
            b"\n-numtags 0\n\ncharacters\nKTHRDO\n\x82\xa0\n",
        ]
        .concat();

        for model in [&invalid_header, &invalid_body] {
            let mut config = Config::default();
            let mut util = StringUtil::new(Encoding::Utf8);

            let error = ModelData::read(&mut model.as_slice(), &mut config, &mut util)
                .expect_err("invalid model text was accepted");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("UTF-8"), "{error}");
        }
    }

    #[test]
    fn rejects_invalid_utf8_binary_character_map() {
        let mut config = Config::default();
        let mut util = StringUtil::new(Encoding::Utf8);
        #[cfg(not(feature = "unquantized"))]
        let mut model = include_bytes!("../../../tests/models/kytea/model.bin").to_vec();
        #[cfg(feature = "unquantized")]
        let mut model = {
            let mut model = Vec::new();
            ModelData::default()
                .write(&mut model, &config, &mut util)
                .unwrap();
            model
        };

        let start = model
            .windows(7)
            .position(|bytes| matches!(bytes, b"KTHRDO\0" | b"KTHRDO "))
            .expect("model contains the reserved character map");
        model[start..start + 2].copy_from_slice(b"\x82\xa0");

        let error = ModelData::read(&mut model.as_slice(), &mut config, &mut util)
            .expect_err("invalid binary character map was accepted");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("UTF-8"), "{error}");
    }

    #[test]
    fn rejects_non_utf8_saved_encoding_option() {
        let model = format!("KyTea {VERSION} T utf8\n-encode sjis\n");
        let mut input = model.as_bytes();
        let mut config = Config::default();
        let mut util = StringUtil::new(Encoding::Utf8);

        let error = ModelData::read(&mut input, &mut config, &mut util)
            .expect_err("legacy model encoding option was accepted");
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        assert!(error.to_string().contains("UTF-8"), "{error}");
    }
}
