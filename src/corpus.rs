//! Readers and writers for KyTea's corpus formats.
//!
//! A final input line can end at EOF without a newline. A final probability
//! record can also omit trailing confidence lines that would contain no scores.

use crate::text::{
    Sentence, StringUtil, TagText, Text, WordAnalysis, parse_decimal, write_decimal,
};
use crate::{CharacterId, Confidence, TagCount, TagLevel, invalid_data as invalid};

use std::io::{self, BufRead, Write};
use std::iter;
use std::num::NonZeroUsize;
use std::ops::RangeInclusive;
use std::slice;
use std::str;

const BOUNDARY: Confidence = Confidence::new(100.0);
const NO_BOUNDARY: Confidence = Confidence::new(-100.0);

/// The annotation used in a KyTea input or output corpus.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CorpusFormat {
    Raw,
    Full,
    Partial,
    Probability,
    Tokenized,
    #[default]
    Default,
    Eda,
    Tags,
}

/// Delimiters and tag settings for one UTF-8 corpus stream.
#[derive(Clone, Copy, Debug)]
pub struct CorpusOptions<'a> {
    pub word_bound: &'a [u8],
    pub tag_bound: &'a [u8],
    pub elem_bound: &'a [u8],
    pub unk_bound: &'a [u8],
    pub no_bound: &'a [u8],
    pub has_bound: &'a [u8],
    pub skip_bound: &'a [u8],
    pub escape: &'a [u8],
    pub unknown_tag: &'a [u8],
    /// The number of tag levels described by a probability record.
    pub num_tags: TagCount,
    /// Whether each probability tag level has a confidence line. Omitted entries default to true.
    pub do_tag: &'a [bool],
}

impl Default for CorpusOptions<'_> {
    fn default() -> Self {
        Self {
            word_bound: b" ",
            tag_bound: b"/",
            elem_bound: b"&",
            unk_bound: b" ",
            no_bound: b"-",
            has_bound: b"|",
            skip_bound: b"?",
            escape: b"\\",
            unknown_tag: b"",
            num_tags: TagCount::new(0),
            do_tag: &[],
        }
    }
}

/// Reads or writes one corpus format using a KyTea character table.
#[derive(Debug)]
pub struct Corpus<'a> {
    format: Format,
    unknown_tag: &'a str,
    num_tags: TagCount,
    do_tag: &'a [bool],
}

/// Reads a corpus stream, reusing the buffers needed to parse each sentence.
pub struct CorpusReader<'a, R> {
    corpus: &'a Corpus<'a>,
    input: R,
    line: String,
    encoded: Text,
}

#[derive(Debug)]
enum Format {
    Raw,
    Full(Full),
    Partial(Partial),
    Probability(Full, ScoreDelimiters),
    Tokenized(CharacterId),
    Eda(SentenceId),
    Tags(Full),
}

#[derive(Debug)]
struct SentenceId(u32);

impl SentenceId {
    const fn new(id: u32) -> Self {
        Self(id)
    }

    const fn get(&self) -> u32 {
        self.0
    }

    fn increment(&mut self) {
        self.0 = self.0.wrapping_add(1);
    }
}

#[derive(Clone, Copy, Debug)]
struct Full {
    word_bound: CharacterId,
    tag_bound: CharacterId,
    elem_bound: CharacterId,
    escape: CharacterId,
}

#[derive(Clone, Copy, Debug)]
struct ScoreDelimiters {
    word: char,
    candidate: char,
}

#[derive(Clone, Copy, Debug)]
struct Partial {
    unk_bound: CharacterId,
    skip_bound: CharacterId,
    no_bound: CharacterId,
    has_bound: CharacterId,
    tag_bound: CharacterId,
    elem_bound: CharacterId,
    escape: CharacterId,
}

impl Corpus<'_> {
    /// Binds a corpus format and its delimiters to a character table.
    pub fn new<'a>(
        format: CorpusFormat,
        options: CorpusOptions<'a>,
        util: &mut StringUtil,
    ) -> io::Result<Corpus<'a>> {
        let unknown_tag = str::from_utf8(options.unknown_tag)
            .map_err(|error| invalid(format!("Invalid UTF-8 in unknown tag: {error}")))?;
        let mut full = || -> io::Result<Full> {
            Ok(Full {
                word_bound: util.map_char(options.word_bound)?,
                tag_bound: util.map_char(options.tag_bound)?,
                elem_bound: util.map_char(options.elem_bound)?,
                escape: util.map_char(options.escape)?,
            })
        };

        let format = match format {
            CorpusFormat::Raw => Format::Raw,
            CorpusFormat::Full => Format::Full(full()?),
            CorpusFormat::Tags => Format::Tags(full()?),
            CorpusFormat::Tokenized => Format::Tokenized(util.map_char(options.word_bound)?),
            CorpusFormat::Partial => Format::Partial(Partial {
                unk_bound: util.map_char(options.unk_bound)?,
                skip_bound: util.map_char(options.skip_bound)?,
                no_bound: util.map_char(options.no_bound)?,
                has_bound: util.map_char(options.has_bound)?,
                tag_bound: util.map_char(options.tag_bound)?,
                elem_bound: util.map_char(options.elem_bound)?,
                escape: util.map_char(options.escape)?,
            }),
            CorpusFormat::Probability => Format::Probability(
                full()?,
                ScoreDelimiters {
                    word: score_delimiter(options.word_bound)?,
                    candidate: score_delimiter(options.elem_bound)?,
                },
            ),
            CorpusFormat::Eda => Format::Eda(SentenceId::new(0)),
            CorpusFormat::Default => return Err(invalid("Illegal corpus format")),
        };

        Ok(Corpus {
            format,
            unknown_tag,
            num_tags: options.num_tags,
            do_tag: options.do_tag,
        })
    }

    /// Reads one UTF-8 sentence.
    ///
    /// Invalid UTF-8 returns an error. A final line can end at EOF.
    pub fn read_sentence<R: BufRead>(
        &self,
        input: &mut R,
        util: &mut StringUtil,
    ) -> io::Result<Option<Sentence>> {
        self.reader(input).read_sentence(util)
    }

    /// Creates a reader that reuses its parsing buffers across sentences.
    pub fn reader<R: BufRead>(&self, input: R) -> CorpusReader<'_, R> {
        CorpusReader {
            corpus: self,
            input,
            line: String::new(),
            encoded: Text::new(),
        }
    }

    /// Writes one sentence in the selected corpus format.
    ///
    /// The caller controls when buffered output is flushed.
    pub fn write_sentence<W: Write>(
        &mut self,
        output: &mut W,
        util: &StringUtil,
        sentence: &Sentence,
        confidence: Confidence,
    ) -> io::Result<()> {
        match self.format {
            Format::Raw => {
                util.write_text(output, sentence.surface())?;
                output.write_all(b"\n")
            }
            Format::Full(bounds) => {
                bounds.write(output, util, sentence, self.unknown_tag, true, false)
            }
            Format::Tags(bounds) => {
                bounds.write(output, util, sentence, self.unknown_tag, false, false)
            }
            Format::Tokenized(word_bound) => {
                write_tokenized(output, util, sentence, word_bound, self.unknown_tag)
            }
            Format::Partial(bounds) => {
                bounds.write(output, util, sentence, self.unknown_tag, confidence)
            }
            Format::Probability(bounds, _) => {
                bounds.write(output, util, sentence, self.unknown_tag, true, true)?;
                self.write_confidences(output, util, sentence, bounds)
            }
            Format::Eda(ref mut id) => write_eda(output, util, sentence, id),
        }
    }

    fn read_confidences(
        &self,
        input: &mut impl BufRead,
        line: &mut String,
        sentence: &mut Sentence,
        delimiters: ScoreDelimiters,
    ) -> io::Result<()> {
        let expected = sentence.ws_confs.len();
        if !read_line(input, line)? && expected != 0 {
            return Err(invalid(
                "Missing word-boundary confidences in a probability file",
            ));
        }
        // Older writers could also include an explicit terminal boundary.
        let scores = read_scores(
            line,
            delimiters.word,
            expected..=expected.saturating_add(1),
            "WS",
        )?;
        for (score, token) in scores.zip(&mut sentence.ws_confs) {
            // The annotation line supplies the signs for the stored magnitudes.
            let magnitude = parse_decimal(score.as_bytes())?;
            *token = Confidence::new(magnitude.copysign(token.get()));
        }

        let expected = sentence.word_count();
        for level in self.enabled_tag_levels() {
            if !read_line(input, line)? && expected != 0 {
                return Err(invalid("Missing tag confidences in a probability file"));
            }
            let fields = read_scores(line, delimiters.word, expected..=expected, "PE")?;
            for (field, word) in fields.zip(sentence.words_mut()) {
                let Some(tags) = word
                    .analysis
                    .existing_candidates_mut(level)
                    .filter(|tags| !tags.is_empty())
                else {
                    continue;
                };

                let mut scores = field.split(delimiters.candidate);
                for tag in tags {
                    let score = scores.next().ok_or_else(|| {
                        invalid("Missing candidate confidence in a probability file")
                    })?;
                    tag.1 = Confidence::new(parse_decimal(score.as_bytes())?);
                }
                if scores.next().is_some() {
                    return Err(invalid("Extra candidate confidence in a probability file"));
                }
            }
        }

        if read_line(input, line)? && !line.is_empty() {
            return Err(invalid(
                "Badly formatted probability file (no white-space between sentences)",
            ));
        }
        Ok(())
    }

    fn write_confidences(
        &self,
        output: &mut impl Write,
        util: &StringUtil,
        sentence: &Sentence,
        bounds: Full,
    ) -> io::Result<()> {
        let boundaries = sentence.surface().len().saturating_sub(1);
        for (index, score) in sentence.ws_confs.iter().take(boundaries).enumerate() {
            if index != 0 {
                util.write_char(output, bounds.word_bound)?;
            }
            write_decimal(output, score.get().abs())?;
        }
        output.write_all(b"\n")?;

        for level in self.enabled_tag_levels() {
            for (index, word) in sentence.words().enumerate() {
                if index != 0 {
                    util.write_char(output, bounds.word_bound)?;
                }
                if let Some((first, rest)) = word.analysis.candidates(level).split_first() {
                    write_decimal(output, first.1.get())?;
                    for tag in rest {
                        util.write_char(output, bounds.elem_bound)?;
                        write_decimal(output, tag.1.get())?;
                    }
                } else {
                    output.write_all(b"0")?;
                }
            }
            output.write_all(b"\n")?;
        }
        output.write_all(b"\n")
    }

    fn enabled_tag_levels(&self) -> impl Iterator<Item = TagLevel> + '_ {
        (0..self.num_tags.get() as usize)
            .filter(|&level| self.do_tag.get(level).copied().unwrap_or(true))
            .map(TagLevel::new)
    }
}

impl<R: BufRead> CorpusReader<'_, R> {
    /// Reads the next UTF-8 sentence.
    ///
    /// Invalid UTF-8 returns an error. A final line can end at EOF.
    pub fn read_sentence(&mut self, util: &mut StringUtil) -> io::Result<Option<Sentence>> {
        let mut sentence = Sentence::default();
        Ok(self
            .read_sentence_into(util, &mut sentence)?
            .then_some(sentence))
    }

    /// Reads the next UTF-8 sentence using the destination's existing storage.
    ///
    /// Returns `true` after replacing the destination. At the end of input it returns
    /// `false` and leaves the destination unchanged. A parsing error can leave an
    /// incomplete sentence in the destination.
    pub fn read_sentence_into(
        &mut self,
        util: &mut StringUtil,
        sentence: &mut Sentence,
    ) -> io::Result<bool> {
        if matches!(self.corpus.format, Format::Eda(_)) {
            return Err(invalid(
                "Using EDA format for input is not currently supported",
            ));
        }
        if !read_line(&mut self.input, &mut self.line)? {
            return Ok(false);
        }

        sentence.clear();
        match self.corpus.format {
            Format::Raw => sentence.set_raw(&self.line, util)?,
            Format::Tokenized(word_bound) => {
                read_tokenized(self.encoded_line(util)?, word_bound, util, sentence)?;
            }
            Format::Full(bounds) | Format::Tags(bounds) => {
                bounds.read(self.encoded_line(util)?, util, sentence)?;
            }
            Format::Partial(bounds) => {
                bounds.read(self.encoded_line(util)?, util, sentence)?;
            }
            Format::Probability(bounds, delimiters) => {
                bounds.read(self.encoded_line(util)?, util, sentence)?;
                self.corpus.read_confidences(
                    &mut self.input,
                    &mut self.line,
                    sentence,
                    delimiters,
                )?;
            }
            Format::Eda(_) => {
                return Err(invalid(
                    "Using EDA format for input is not currently supported",
                ));
            }
        }
        Ok(true)
    }

    fn encoded_line(&mut self, util: &mut StringUtil) -> io::Result<&[CharacterId]> {
        self.encoded.clear();
        util.encode_str_into(&self.line, &mut self.encoded)?;
        Ok(&self.encoded)
    }
}

fn read_line(input: &mut impl BufRead, line: &mut String) -> io::Result<bool> {
    line.clear();
    let read = input.read_line(line)?;
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(read != 0)
}

fn read_tokenized(
    text: &[CharacterId],
    word_bound: CharacterId,
    util: &mut StringUtil,
    sentence: &mut Sentence,
) -> io::Result<()> {
    for word in text
        .split(|&id| id == word_bound)
        .filter(|word| !word.is_empty())
    {
        sentence.surface.extend_from_slice(word);
        finish_segmented_word(sentence, word.len(), WordAnalysis::default(), util)?;
    }
    sentence.ws_confs.pop();
    Ok(())
}

fn finish_segmented_word(
    sentence: &mut Sentence,
    len: usize,
    analysis: WordAnalysis,
    util: &mut StringUtil,
) -> io::Result<()> {
    sentence
        .ws_confs
        .extend(iter::repeat_n(NO_BOUNDARY, len.saturating_sub(1)));
    sentence.ws_confs.push(BOUNDARY);
    sentence.finish_word(analysis, util)
}

fn write_tokenized(
    output: &mut impl Write,
    util: &StringUtil,
    sentence: &Sentence,
    word_bound: CharacterId,
    unknown_tag: &str,
) -> io::Result<()> {
    for (index, word) in sentence.words().enumerate() {
        if index != 0 {
            util.write_char(output, word_bound)?;
        }
        util.write_text(output, word.surface)?;
        if word.analysis.unknown {
            output.write_all(unknown_tag.as_bytes())?;
        }
    }
    output.write_all(b"\n")
}

impl Full {
    fn read(
        self,
        mut text: &[CharacterId],
        util: &mut StringUtil,
        sentence: &mut Sentence,
    ) -> io::Result<()> {
        while let Some((&first, remaining)) = text.split_first() {
            if first == self.word_bound {
                text = remaining;
                continue;
            }

            let start = sentence.surface.len();
            while let Some((&id, tail)) = text.split_first() {
                if id == self.word_bound || id == self.tag_bound {
                    break;
                }
                if id == self.elem_bound {
                    return Err(invalid("Illegal tag separator in word position"));
                }
                let (id, tail) = take_escaped(id, tail, self.escape)?;
                sentence.surface.push(id);
                text = tail;
            }

            // This loop only appends characters to the sentence.
            let len = sentence.surface.len() - start;
            if len == 0 {
                return Err(invalid("Empty word"));
            }
            let mut analysis = WordAnalysis::default();
            text = read_tags(
                text,
                &mut analysis,
                self.word_bound,
                self.tag_bound,
                self.elem_bound,
                self.escape,
            )?;
            finish_segmented_word(sentence, len, analysis, util)?;
        }

        sentence.ws_confs.pop();
        Ok(())
    }

    fn write(
        self,
        output: &mut impl Write,
        util: &StringUtil,
        sentence: &Sentence,
        unknown_tag: &str,
        print_words: bool,
        all_tags: bool,
    ) -> io::Result<()> {
        let bounds = self.tag_delimiters();
        for (index, word) in sentence.words().enumerate() {
            if index != 0 {
                util.write_char(output, self.word_bound)?;
            }
            if print_words {
                write_escaped_text(output, util, word.surface, &bounds, self.escape)?;
            }

            self.write_tag_levels(output, util, word.analysis, print_words, all_tags, None)?;
            if word.analysis.unknown {
                output.write_all(unknown_tag.as_bytes())?;
            }
        }
        output.write_all(b"\n")
    }

    fn tag_delimiters(self) -> [CharacterId; 3] {
        [self.word_bound, self.tag_bound, self.elem_bound]
    }

    fn write_tag_levels(
        self,
        output: &mut impl Write,
        util: &StringUtil,
        analysis: &WordAnalysis,
        after_word: bool,
        all_tags: bool,
        threshold: Option<Confidence>,
    ) -> io::Result<()> {
        let bounds = self.tag_delimiters();
        let mut separators = usize::from(after_word);
        for tags in analysis.tags() {
            let mut tags = tags
                .iter()
                .filter(|tag| threshold.is_none_or(|confidence| tag.1 > confidence));
            if let Some((tag, _)) = tags.next() {
                for _ in 0..separators {
                    util.write_char(output, self.tag_bound)?;
                }
                write_escaped_text(output, util, tag, &bounds, self.escape)?;
                if all_tags {
                    for (tag, _) in tags {
                        util.write_char(output, self.elem_bound)?;
                        write_escaped_text(output, util, tag, &bounds, self.escape)?;
                    }
                }
                separators = 0;
            }
            // At most one separator is counted per level, plus one after a surface word.
            separators += 1;
        }
        Ok(())
    }
}

impl Partial {
    fn surface_delimiters(self) -> [CharacterId; 6] {
        [
            self.unk_bound,
            self.skip_bound,
            self.no_bound,
            self.has_bound,
            self.tag_bound,
            self.elem_bound,
        ]
    }

    fn read(
        self,
        mut text: &[CharacterId],
        util: &mut StringUtil,
        sentence: &mut Sentence,
    ) -> io::Result<()> {
        let bounds = self.surface_delimiters();
        while !text.is_empty() {
            let mut analysis = WordAnalysis::default();
            while let Some((&id, tail)) = text.split_first() {
                if bounds.contains(&id) {
                    return Err(misplaced_char(util, id)?);
                }
                let (id, tail) = take_escaped(id, tail, self.escape)?;
                sentence.surface.push(id);
                text = tail;
                let Some((&boundary, tail)) = text.split_first() else {
                    break;
                };
                if boundary == self.tag_bound || boundary == self.has_bound {
                    break;
                }
                if boundary == self.unk_bound || boundary == self.skip_bound {
                    sentence.ws_confs.push(Confidence::ZERO);
                    analysis.is_certain = false;
                } else if boundary == self.no_bound {
                    sentence.ws_confs.push(NO_BOUNDARY);
                } else {
                    return Err(misplaced_char(util, boundary)?);
                }

                text = tail;
            }

            text = read_tags(
                text,
                &mut analysis,
                self.has_bound,
                self.tag_bound,
                self.elem_bound,
                self.escape,
            )?;
            if let Some((_, tail)) = text.split_first() {
                sentence.ws_confs.push(BOUNDARY);
                text = tail;
            }
            sentence.finish_word(analysis, util)?;
        }
        Ok(())
    }

    fn write(
        self,
        output: &mut impl Write,
        util: &StringUtil,
        sentence: &Sentence,
        unknown_tag: &str,
        confidence: Confidence,
    ) -> io::Result<()> {
        let bounds = self.surface_delimiters();
        let tags = Full {
            word_bound: self.has_bound,
            tag_bound: self.tag_bound,
            elem_bound: self.elem_bound,
            escape: self.escape,
        };
        let mut scores = sentence.ws_confs.iter().copied();
        for word in sentence.words() {
            let mut separator = self.unk_bound;
            let mut word_chars = word.surface.iter().peekable();
            while let Some(&id) = word_chars.next() {
                write_escaped_text(output, util, slice::from_ref(&id), &bounds, self.escape)?;
                separator = match scores.next() {
                    Some(score) if score > confidence => self.has_bound,
                    Some(score) if score.get() < -confidence.get() => self.no_bound,
                    Some(_) => self.unk_bound,
                    None => self.skip_bound,
                };
                if word_chars.peek().is_some() {
                    util.write_char(output, separator)?;
                }
            }

            tags.write_tag_levels(output, util, word.analysis, true, true, Some(confidence))?;
            if word.analysis.unknown {
                output.write_all(unknown_tag.as_bytes())?;
            }
            if separator != self.skip_bound {
                util.write_char(output, separator)?;
            }
        }
        output.write_all(b"\n")
    }
}

fn read_tags<'a>(
    mut text: &'a [CharacterId],
    analysis: &mut WordAnalysis,
    word_bound: CharacterId,
    tag_bound: CharacterId,
    elem_bound: CharacterId,
    escape: CharacterId,
) -> io::Result<&'a [CharacterId]> {
    let mut tag_number = None::<NonZeroUsize>;
    while let Some((&id, remaining)) = text.split_first() {
        if id == word_bound {
            break;
        }
        if id == tag_bound {
            tag_number = Some(match tag_number {
                Some(number) => number
                    .checked_add(1)
                    .ok_or_else(|| invalid("Too many tag levels"))?,
                None => NonZeroUsize::MIN,
            });
        }

        let mut tag = TagText::default();
        text = remaining;
        while let Some((&id, remaining)) = text.split_first() {
            if [word_bound, tag_bound, elem_bound].contains(&id) {
                break;
            }
            let (id, remaining) = take_escaped(id, remaining, escape)?;
            tag.push(id);
            text = remaining;
        }
        if !tag.is_empty() {
            let number = tag_number.ok_or_else(|| invalid("Missing tag level delimiter"))?;
            // Tag numbers start at one and tag levels start at zero.
            let level = TagLevel::new(number.get() - 1);
            analysis.add_tag(level, (tag, BOUNDARY))?;
        }
    }
    Ok(text)
}

fn take_escaped(
    id: CharacterId,
    rest: &[CharacterId],
    escape: CharacterId,
) -> io::Result<(CharacterId, &[CharacterId])> {
    if id == escape {
        let (&escaped, remaining) = rest
            .split_first()
            .ok_or_else(|| invalid("Illegal trailing escape character"))?;
        Ok((escaped, remaining))
    } else {
        Ok((id, rest))
    }
}

fn misplaced_char(util: &StringUtil, id: CharacterId) -> io::Result<io::Error> {
    let bytes = util.decode(&[id])?;
    Ok(invalid(format!(
        "Misplaced character '{}'",
        String::from_utf8_lossy(&bytes)
    )))
}

fn write_escaped_text(
    output: &mut impl Write,
    util: &StringUtil,
    text: &[CharacterId],
    bounds: &[CharacterId],
    escape: CharacterId,
) -> io::Result<()> {
    for &id in text {
        if id == escape || bounds.contains(&id) {
            util.write_char(output, escape)?;
        }
        util.write_char(output, id)?;
    }
    Ok(())
}

fn score_delimiter(bytes: &[u8]) -> io::Result<char> {
    let mut chars = str::from_utf8(bytes)
        .map_err(|error| invalid(format!("Invalid UTF-8 in probability delimiter: {error}")))?
        .chars();
    match (chars.next(), chars.next()) {
        (Some(delimiter), None) => Ok(delimiter),
        _ => Err(invalid(
            "Expected one UTF-8 character as a probability delimiter",
        )),
    }
}

fn read_scores<'a>(
    line: &'a str,
    delimiter: char,
    expected: RangeInclusive<usize>,
    name: &str,
) -> io::Result<impl Iterator<Item = &'a str>> {
    let tokens = line
        .split(move |c| c == delimiter || matches!(c, '\t'..='\r' | ' '))
        .filter(|token| !token.is_empty());
    let count = tokens.clone().count();
    if !expected.contains(&count) {
        return Err(invalid(format!(
            "Bad number of {name} confidences in a probability file"
        )));
    }
    Ok(tokens.take(*expected.start()))
}

fn write_eda(
    output: &mut impl Write,
    util: &StringUtil,
    sentence: &Sentence,
    id: &mut SentenceId,
) -> io::Result<()> {
    id.increment();
    writeln!(output, "ID={}", id.get())?;
    for (index, word) in sentence.words().enumerate() {
        // Index is bounded by the isize-sized allocation that stores the words.
        write!(output, "{} {} ", index + 1, index + 2)?;
        util.write_text(output, word.surface)?;
        output.write_all(b" ")?;
        if let Some(tag) = word.analysis.tag(TagLevel::FIRST) {
            util.write_text(output, &tag.0)?;
        } else {
            output.write_all(b"UNK")?;
        }
        output.write_all(b" 0\n")?;
    }
    output.write_all(b"\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_final_sentence_without_a_newline() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions {
            num_tags: TagCount::new(1),
            ..CorpusOptions::default()
        };
        for (format, text) in [
            (CorpusFormat::Raw, "猫が好き"),
            (CorpusFormat::Full, "猫/名詞 が/助詞 好き/形状詞"),
            (CorpusFormat::Partial, "猫/名詞|が/助詞|好-き/形状詞"),
            (
                CorpusFormat::Probability,
                "猫/名詞 が/助詞 好き/形状詞\n1 1 1\n1 1 1",
            ),
            (CorpusFormat::Tokenized, "猫 が 好き"),
            (CorpusFormat::Tags, "猫/名詞 が/助詞 好き/形状詞"),
        ] {
            let corpus = Corpus::new(format, options, &mut util).unwrap();
            let terminated = format!("{text}\n");
            let expected = corpus
                .read_sentence(&mut terminated.as_bytes(), &mut util)
                .unwrap()
                .unwrap();

            let mut reader = corpus.reader(text.as_bytes());
            assert_eq!(
                reader.read_sentence(&mut util).unwrap(),
                Some(expected),
                "{format:?}"
            );
            assert_eq!(reader.read_sentence(&mut util).unwrap(), None, "{format:?}");
        }
    }

    #[test]
    fn full_annotation_preserves_word_escapes_and_tag_levels() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions::default();
        let corpus = Corpus::new(CorpusFormat::Full, options, &mut util).unwrap();
        let mut reader = corpus.reader("  a\\&b//X&Y  c/D\n猫/名詞\nunterminated".as_bytes());
        let mut sentence = Sentence::default();

        assert!(reader.read_sentence_into(&mut util, &mut sentence).unwrap());

        assert_eq!(sentence.word_count(), 2);
        assert_eq!(sentence.ws_confs, [NO_BOUNDARY, NO_BOUNDARY, BOUNDARY]);
        assert_eq!(util.decode(sentence.surface()).unwrap(), b"a&bc");
        let first = sentence.words().next().unwrap().analysis;
        assert!(first.candidates(TagLevel::FIRST).is_empty());
        assert_eq!(
            util.decode(&first.candidates(TagLevel::new(1))[0].0)
                .unwrap(),
            b"X"
        );
        assert_eq!(
            util.decode(&first.candidates(TagLevel::new(1))[1].0)
                .unwrap(),
            b"Y"
        );
        let mut writer = Corpus::new(CorpusFormat::Full, options, &mut util).unwrap();
        let mut output = Vec::new();
        writer
            .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
            .unwrap();
        assert_eq!(output, b"a\\&b//X c/D\n");

        assert!(reader.read_sentence_into(&mut util, &mut sentence).unwrap());
        assert_eq!(sentence.word_count(), 1);
        assert!(sentence.ws_confs.is_empty());
        assert_eq!(util.decode(sentence.surface()).unwrap(), "猫".as_bytes());
        let word = sentence.words().next().unwrap();
        let (tag, _) = word.analysis.tag(TagLevel::FIRST).unwrap();
        assert_eq!(util.decode(tag).unwrap(), "名詞".as_bytes());

        assert!(reader.read_sentence_into(&mut util, &mut sentence).unwrap());
        assert_eq!(util.decode(sentence.surface()).unwrap(), b"unterminated");
        assert!(!reader.read_sentence_into(&mut util, &mut sentence).unwrap());
        assert_eq!(util.decode(sentence.surface()).unwrap(), b"unterminated");
    }

    #[test]
    fn partial_annotation_tracks_unknown_and_certain_boundaries() {
        let mut util = StringUtil::new(Default::default());
        let mut corpus =
            Corpus::new(CorpusFormat::Partial, CorpusOptions::default(), &mut util).unwrap();
        let mut input = &b"a?b-c/X|d-e//Y\n"[..];
        let sentence = corpus
            .read_sentence(&mut input, &mut util)
            .unwrap()
            .unwrap();

        assert_eq!(
            sentence.ws_confs,
            [Confidence::ZERO, NO_BOUNDARY, BOUNDARY, NO_BOUNDARY]
        );
        let mut words = sentence.words();
        assert!(!words.next().unwrap().analysis.is_certain);
        let second = words.next().unwrap().analysis;
        assert!(second.is_certain);
        assert_eq!(
            util.decode(&second.tag(TagLevel::new(1)).unwrap().0)
                .unwrap(),
            b"Y"
        );

        let mut output = Vec::new();
        corpus
            .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
            .unwrap();
        assert_eq!(output, b"a b-c/X|d-e//Y\n");
    }

    #[test]
    fn partial_annotation_retains_a_trailing_boundary() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions::default();
        let mut corpus = Corpus::new(CorpusFormat::Partial, options, &mut util).unwrap();
        let line = b"a/X|b/Y|\n";
        let mut input = line.as_slice();
        let sentence = corpus
            .read_sentence(&mut input, &mut util)
            .unwrap()
            .unwrap();

        assert_eq!(sentence.ws_confs, [BOUNDARY, BOUNDARY]);

        let mut output = Vec::new();
        corpus
            .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
            .unwrap();
        assert_eq!(output, line);
    }

    #[test]
    fn probability_round_trips_boundary_signs_and_candidate_confidences() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions {
            num_tags: TagCount::new(1),
            ..CorpusOptions::default()
        };
        let mut corpus = Corpus::new(CorpusFormat::Probability, options, &mut util).unwrap();
        let mut input = &b"ab/X&Y c/Z\n-0.5 1 100\n0.3&0.8 0.6\n\n"[..];
        let sentence = corpus
            .read_sentence(&mut input, &mut util)
            .unwrap()
            .unwrap();

        assert_eq!(sentence.ws_confs, [-0.5, 1.0].map(Confidence::new));
        let first = sentence.words().next().unwrap().analysis;
        assert_eq!(first.candidates(TagLevel::FIRST)[0].1, Confidence::new(0.3));
        assert_eq!(first.candidates(TagLevel::FIRST)[1].1, Confidence::new(0.8));

        let mut output = Vec::new();
        corpus
            .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
            .unwrap();
        assert_eq!(output, b"ab/X&Y c/Z\n0.5 1\n0.3&0.8 0.6\n\n");
        let decoded = corpus
            .read_sentence(&mut output.as_slice(), &mut util)
            .unwrap();
        assert_eq!(decoded, Some(sentence));
    }

    #[test]
    fn probability_reads_custom_delimiters_and_final_scores_at_eof() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions {
            word_bound: "・".as_bytes(),
            elem_bound: "＆".as_bytes(),
            num_tags: TagCount::new(2),
            do_tag: &[false, true],
            ..CorpusOptions::default()
        };
        let mut corpus = Corpus::new(CorpusFormat::Probability, options, &mut util).unwrap();
        let mut input = "ab//X＆Y・c//Z\r\n0.5・1\r\n0.3＆0.8・0.6".as_bytes();
        let sentence = corpus
            .read_sentence(&mut input, &mut util)
            .unwrap()
            .unwrap();

        let mut output = Vec::new();
        corpus
            .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
            .unwrap();
        assert_eq!(
            output,
            "ab//X＆Y・c//Z\n0.5・1\n0.3＆0.8・0.6\n\n".as_bytes()
        );
    }

    #[test]
    fn probability_accepts_empty_confidence_lines_at_eof() {
        let mut util = StringUtil::new(Default::default());
        for (levels, terminated, at_eof) in [(0, "猫\n\n\n", "猫"), (2, "\n\n\n\n\n", "\n")] {
            let options = CorpusOptions {
                num_tags: TagCount::new(levels),
                ..CorpusOptions::default()
            };
            let corpus = Corpus::new(CorpusFormat::Probability, options, &mut util).unwrap();
            let expected = corpus
                .read_sentence(&mut terminated.as_bytes(), &mut util)
                .unwrap()
                .unwrap();

            let mut reader = corpus.reader(at_eof.as_bytes());
            assert_eq!(reader.read_sentence(&mut util).unwrap(), Some(expected));
            assert_eq!(reader.read_sentence(&mut util).unwrap(), None);
        }
    }

    #[test]
    fn probability_rejects_missing_or_extra_confidences() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions {
            num_tags: TagCount::new(1),
            ..CorpusOptions::default()
        };
        let corpus = Corpus::new(CorpusFormat::Probability, options, &mut util).unwrap();

        for (line, expected) in [
            ("a/X&Y\n\n0.6\n\n", "Missing candidate confidence"),
            ("a/X&Y\n\n0.6&0.3&0.1\n\n", "Extra candidate confidence"),
            ("a/X&Y\n\n", "Missing tag confidences"),
            ("猫/名詞 が/助詞", "Missing word-boundary confidences"),
            ("猫/名詞", "Missing tag confidences"),
        ] {
            let error = corpus
                .read_sentence(&mut line.as_bytes(), &mut util)
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains(expected), "{line:?}: {error}");
        }
    }

    #[test]
    fn annotated_writers_escape_surface_and_tag_delimiters() {
        let mut util = StringUtil::new(Default::default());
        for (format, line) in [
            (CorpusFormat::Full, concat!(r"a\&b//X\/Y\&Z\\W\ Q", "\n")),
            (
                CorpusFormat::Partial,
                concat!(r"a-\|-\\//X\|Y\/Z\&W\\", "\n"),
            ),
        ] {
            let mut corpus = Corpus::new(format, CorpusOptions::default(), &mut util).unwrap();
            let sentence = corpus
                .read_sentence(&mut line.as_bytes(), &mut util)
                .unwrap()
                .unwrap();
            let mut output = Vec::new();
            corpus
                .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
                .unwrap();
            assert_eq!(output, line.as_bytes(), "{format:?}");
        }
    }

    #[test]
    fn partial_prints_the_first_retained_candidate_as_a_tag() {
        let mut util = StringUtil::new(Default::default());
        let mut corpus =
            Corpus::new(CorpusFormat::Partial, CorpusOptions::default(), &mut util).unwrap();
        let mut sentence = corpus
            .read_sentence(&mut "a/X&Y\n".as_bytes(), &mut util)
            .unwrap()
            .unwrap();
        let word = sentence.words_mut().next().unwrap();
        let tags = word
            .analysis
            .existing_candidates_mut(TagLevel::FIRST)
            .unwrap();
        tags.first_mut().unwrap().1 = Confidence::ZERO;

        let mut output = Vec::new();
        corpus
            .write_sentence(&mut output, &util, &sentence, Confidence::ZERO)
            .unwrap();
        assert_eq!(output, b"a/Y\n");
    }

    #[test]
    fn full_annotation_rejects_a_trailing_escape() {
        let mut util = StringUtil::new(Default::default());
        let corpus = Corpus::new(CorpusFormat::Full, CorpusOptions::default(), &mut util).unwrap();
        let error = corpus
            .read_sentence(&mut &b"abc\\\n"[..], &mut util)
            .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("trailing escape"));
    }

    #[test]
    fn rejects_non_utf8_corpus_lines() {
        // Both byte strings encode the character あ, the first in Shift_JIS
        // with a line ending and the second in EUC-JP without one.
        let lines = [&b"\x82\xa0\n"[..], &b"\xa4\xa2"[..]];
        let mut util = StringUtil::new(Default::default());

        for format in [
            CorpusFormat::Raw,
            CorpusFormat::Full,
            CorpusFormat::Partial,
            CorpusFormat::Probability,
            CorpusFormat::Tokenized,
            CorpusFormat::Tags,
        ] {
            let corpus = Corpus::new(format, CorpusOptions::default(), &mut util).unwrap();
            for mut line in lines {
                let error = corpus.read_sentence(&mut line, &mut util).unwrap_err();

                assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{format:?}");
                assert!(error.to_string().contains("UTF-8"), "{format:?}: {error}");
            }
        }
    }

    #[test]
    fn rejects_non_utf8_in_probability_confidences() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions {
            num_tags: TagCount::new(1),
            ..CorpusOptions::default()
        };
        let corpus = Corpus::new(CorpusFormat::Probability, options, &mut util).unwrap();
        let mut input = &b"ab/X c/Z\n-0.5 1\n0.3 0.6\x82\xa0\n\n"[..];

        let error = corpus.read_sentence(&mut input, &mut util).unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("UTF-8"));
    }

    #[test]
    fn rejects_non_utf8_unknown_tag() {
        let mut util = StringUtil::new(Default::default());
        let options = CorpusOptions {
            unknown_tag: b"\xa4\xa2",
            ..CorpusOptions::default()
        };

        let error = Corpus::new(CorpusFormat::Full, options, &mut util).unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("UTF-8 in unknown tag"));
    }
}
