#[cfg(feature = "predict")]
use super::descending_score;

#[cfg(feature = "predict")]
use crate::model::ModelData;
#[cfg(feature = "train")]
use crate::model::ModelEntry;
use crate::model::{Dictionary, LanguageModel, ProbEntry};
#[cfg(any(feature = "train", test))]
use crate::model::{DictionaryCount, LanguageModelOrder, TranslationWeight};
use crate::{CharacterId, Config, TagLevel, Text};
#[cfg(feature = "predict")]
use crate::{Confidence, StringUtil, Tag, TagText, WordAnalysis};
#[cfg(feature = "train")]
use crate::{DebugLevel, invalid_data};

#[cfg(any(feature = "train", test))]
use std::collections::BTreeMap;
use std::io;
use std::iter;

#[cfg(feature = "predict")]
pub(super) fn estimate(
    config: &Config,
    data: &ModelData,
    strings: &mut StringUtil,
    norm: &[CharacterId],
    analysis: &mut WordAnalysis,
    level: TagLevel,
) -> io::Result<()> {
    let Some(language) = data
        .language_models
        .get(level.get())
        .and_then(Option::as_ref)
    else {
        return Ok(());
    };
    if norm.len() > 256 {
        let start = norm.get(..20).unwrap_or(&[]);
        eprintln!(
            "WARNING: skipping pronunciation estimation for extremely long unknown word of length {} starting with '{}'",
            norm.len(),
            String::from_utf8_lossy(&strings.decode(start)?),
        );
        analysis.add_tag(level, (strings.encode_tag(b"<NULL>")?, Confidence::ZERO))?;
        return Ok(());
    }

    let Some(dictionary) = &data.subwords else {
        analysis.clear_tags(level);
        return Ok(());
    };
    let beam = config
        .unknown_beam
        .limit()
        .map(|width| width.get() as usize);
    let limit = config.tag_limit.limit().map(|limit| limit.get() as usize);
    let tags = analysis.candidates_mut(level)?;
    tags.clear();
    generate_candidates(dictionary, language, norm, level, beam, limit, tags);
    Ok(())
}

#[cfg(feature = "predict")]
#[derive(Clone, Copy)]
struct PathIndex {
    end: usize,
    index: usize,
}

#[cfg(feature = "predict")]
#[derive(Clone, Copy)]
struct Hypothesis<'a> {
    parent: Option<PathIndex>,
    tag: &'a [CharacterId],
    score: f64,
    sequence: usize,
}

#[cfg(feature = "predict")]
impl<'a> Hypothesis<'a> {
    fn reversed(self, stacks: &'a [Vec<Self>]) -> impl Iterator<Item = CharacterId> + 'a {
        iter::successors(Some(self), |path| {
            let parent = path.parent?;
            stacks.get(parent.end)?.get(parent.index).copied()
        })
        .flat_map(|path| path.tag.iter().rev().copied())
    }
}

#[cfg(feature = "predict")]
fn generate_candidates(
    dictionary: &Dictionary<ProbEntry>,
    language: &LanguageModel,
    word: &[CharacterId],
    level: TagLevel,
    beam: Option<usize>,
    limit: Option<usize>,
    output: &mut Vec<Tag>,
) {
    let mut stacks = vec![Vec::new(); word.len().saturating_add(1)];
    if let Some(first) = stacks.first_mut() {
        first.push(Hypothesis {
            parent: None,
            tag: &[],
            score: 0.0,
            sequence: 0,
        });
    }
    let context = (language.order.get() as usize).saturating_sub(1);
    let mut history = Text::new();
    let mut last = 0;
    for (index, entry) in dictionary.matches(word) {
        let end = index.saturating_add(1);
        let Some(start) = end.checked_sub(entry.word.len()) else {
            continue;
        };
        if end != last
            && let Some(width) = beam
            && let Some(previous) = stacks.get_mut(last).filter(|stack| stack.len() > width)
        {
            previous.sort_unstable_by(|a, b| {
                descending_score(a.score, b.score).then_with(|| a.sequence.cmp(&b.sequence))
            });
            previous.truncate(width);
        }
        last = end;

        let Some(entry) = entry.levels().get(level.get()) else {
            continue;
        };
        let Some((past, future)) = stacks.split_at_mut_checked(end) else {
            continue;
        };
        let Some((prior, next)) = past.get(start).zip(future.first_mut()) else {
            continue;
        };
        for (tag, &probability) in entry.tags.iter().zip(&entry.probabilities) {
            for (index, &prefix) in prior.iter().enumerate() {
                history.clear();
                history.extend(prefix.reversed(past).take(context));
                history.reverse();
                let start_tag = history.len();
                history.extend_from_slice(tag);

                let mut score = prefix.score + probability.get();
                for position in start_tag..history.len() {
                    score += language.score_single(&history, position).get();
                }
                next.push(Hypothesis {
                    parent: Some(PathIndex { end: start, index }),
                    tag,
                    score,
                    sequence: next.len(),
                });
            }
        }
    }
    let mut candidates = stacks.pop().unwrap_or_default();
    for candidate in &mut candidates {
        history.clear();
        history.extend(candidate.reversed(&stacks).take(context));
        history.reverse();
        candidate.score += language.score_single(&history, history.len()).get();
    }
    candidates
        .retain(|candidate| !candidate.score.is_nan() && candidate.score != f64::NEG_INFINITY);
    let maximum = candidates
        .iter()
        .map(|candidate| candidate.score)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for candidate in &mut candidates {
        candidate.score = if candidate.score == maximum {
            1.0
        } else {
            (candidate.score - maximum).exp()
        };
        total += candidate.score;
    }

    // Distinct subword paths can spell the same pronunciation. Sum their
    // probabilities before ranking and applying the candidate limit.
    candidates.sort_unstable_by(|a, b| a.reversed(&stacks).cmp(b.reversed(&stacks)));
    candidates.dedup_by(|next, first| {
        if next.reversed(&stacks).eq(first.reversed(&stacks)) {
            first.score += next.score;
            true
        } else {
            false
        }
    });

    let mut other = Text::new();
    candidates.sort_unstable_by(|a, b| {
        descending_score(a.score, b.score).then_with(|| {
            history.clear();
            history.extend(a.reversed(&stacks));
            other.clear();
            other.extend(b.reversed(&stacks));
            history.iter().rev().cmp(other.iter().rev())
        })
    });
    let limit = limit.unwrap_or(candidates.len());
    output.extend(candidates.into_iter().take(limit).map(|candidate| {
        let mut tag: TagText = candidate.reversed(&stacks).collect();
        tag.reverse();
        (tag, Confidence::new(candidate.score / total))
    }));
}

#[cfg(feature = "train")]
pub(super) fn train(
    config: &Config,
    dictionary: &Dictionary<ModelEntry>,
    subwords: &mut Dictionary<ProbEntry>,
    level: TagLevel,
) -> io::Result<Option<LanguageModel>> {
    if config.debug >= DebugLevel::PROGRESS {
        eprintln!(" Aligning pronunciation strings");
    }
    let mut tag_entries = BTreeMap::new();
    let mut corpus = Vec::new();
    let mut aligner = Aligner::default();
    for entry in &dictionary.entries {
        let Some(tags) = entry.levels().get(level.get()).map(|entry| &entry.tags) else {
            continue;
        };
        for tag in tags {
            let Some(alignment) = aligner.align(subwords, &entry.word, tag, level) else {
                continue;
            };
            corpus.push(tag.as_slice());
            for pair in alignment.windows(2) {
                let [start, end] = pair else {
                    continue;
                };
                let Some(surface) = entry.word.get(start.surface..end.surface) else {
                    continue;
                };
                let Some(subtag) = tag.get(start.pronunciation..end.pronunciation) else {
                    continue;
                };
                if let Some(subword) = subwords.find_mut(surface) {
                    subword.increment_probability(subtag, level)?;
                }

                let next = tag_entries.len();
                tag_entries.entry(subtag).or_insert(next);
            }
        }
    }
    if tag_entries.is_empty() {
        eprintln!(" No words found! Aborting unknown model for level {level}");
        return Ok(None);
    }
    if config.debug >= DebugLevel::PROGRESS {
        eprintln!(" Building index");
    }
    let mut tag_occurrences = vec![0.0; tag_entries.len()];
    let tag_dictionary = Dictionary::build_borrowed(tag_entries, DictionaryCount::default())?;

    if config.debug >= DebugLevel::PROGRESS {
        eprintln!(" Calculating alpha");
    }
    let mut tag_counts = BTreeMap::<Text, TagCounts>::new();
    let mut numerator_counts = Vec::new();
    for entry in &subwords.entries {
        let Some(entry) = entry.levels().get(level.get()) else {
            continue;
        };
        for (index, tag) in entry.tags.iter().enumerate() {
            if !tag_counts.contains_key(tag.as_slice()) {
                tag_counts.insert(tag.clone(), TagCounts::default());
            }
            let Some(counts) = tag_counts.get_mut(tag.as_slice()) else {
                continue;
            };
            let total = entry
                .probabilities
                .get(index)
                .copied()
                .map_or(0, |weight| weight.get() as u32);
            counts.distinct.add(1);
            counts.total.add(total);
            collect_counts(&mut numerator_counts, total as usize);
        }
    }
    let mut denominator_counts = Vec::new();
    for counts in tag_counts.values() {
        let unique = counts.distinct.get() as usize;
        let total = counts.total;
        if denominator_counts.len() < unique {
            denominator_counts.resize_with(unique, Vec::new);
        }
        if let Some(counts) = unique
            .checked_sub(1)
            .and_then(|index| denominator_counts.get_mut(index))
        {
            collect_counts(counts, total.get() as usize);
        }
    }
    let alpha = fit_alpha(config, &numerator_counts, &denominator_counts).get();

    for pronunciation in &corpus {
        for (_, &index) in tag_dictionary.matches(pronunciation) {
            if let Some(count) = tag_occurrences.get_mut(index) {
                *count += 1.0;
            }
        }
    }

    for entry in &mut subwords.entries {
        let Some(entry) = entry.levels_mut().get_mut(level.get()) else {
            continue;
        };
        entry
            .probabilities
            .resize(entry.tags.len(), TranslationWeight::new(0.0));
        for (tag, probability) in entry.tags.iter().zip(&mut entry.probabilities) {
            let counts = tag_counts.get(tag.as_slice()).copied().unwrap_or_default();
            let total = f64::from(counts.total.get());
            let distinct = f64::from(counts.distinct.get());
            let original = probability.get();
            let mut adjusted = (original + alpha) / (total + alpha * distinct);
            if let Some(&count) = tag_dictionary
                .find(tag)
                .and_then(|&index| tag_occurrences.get(index))
            {
                adjusted *= total / count;
            } else if original != 0.0 {
                return Err(invalid_data(
                    "FATAL: Numerator found but denominator not in TM calculation",
                ));
            }
            *probability = TranslationWeight::new(adjusted.ln());
        }
    }

    if config.debug >= DebugLevel::PROGRESS {
        eprintln!(" Calculating LM");
    }
    let order = LanguageModelOrder::new(u32::from(config.unknown_order.get()));
    let mut language = LanguageModel::new(order);
    language.train(&corpus);
    Ok(Some(language))
}

#[cfg(feature = "train")]
#[derive(Clone, Copy)]
struct AlignmentPoint {
    surface: usize,
    pronunciation: usize,
}

#[cfg(feature = "train")]
#[derive(Clone, Copy)]
struct Alignment {
    point: AlignmentPoint,
    parent: Option<usize>,
}

#[cfg(feature = "train")]
#[derive(Default)]
struct Aligner {
    layers: Vec<std::ops::Range<usize>>,
    paths: Vec<Alignment>,
    seen: Vec<usize>,
    points: Vec<AlignmentPoint>,
}

#[cfg(feature = "train")]
impl Aligner {
    fn align(
        &mut self,
        dictionary: &Dictionary<ProbEntry>,
        word: &[CharacterId],
        tag: &[CharacterId],
        level: TagLevel,
    ) -> Option<&[AlignmentPoint]> {
        let Self {
            layers,
            paths,
            seen,
            points,
        } = self;
        layers.clear();
        layers.resize(word.len().saturating_add(1), 0..0);
        *layers.first_mut()? = 0..1;
        paths.clear();
        paths.push(Alignment {
            point: AlignmentPoint {
                surface: 0,
                pronunciation: 0,
            },
            parent: None,
        });
        seen.clear();
        seen.resize(tag.len().saturating_add(1), usize::MAX);
        for (index, entry) in dictionary.matches(word) {
            let end = index.saturating_add(1);
            let Some(start) = end.checked_sub(entry.word.len()) else {
                continue;
            };
            let Some(tags) = entry.levels().get(level.get()).map(|entry| &entry.tags) else {
                continue;
            };
            let Some(prior) = layers.get(start).cloned().filter(|range| !range.is_empty()) else {
                continue;
            };
            let next = layers.get_mut(end)?;
            if next.start == next.end {
                *next = paths.len()..paths.len();
            }
            for index in prior {
                let tag_start = paths.get(index)?.point.pronunciation;
                for subtag in tags {
                    let tag_end = tag_start.saturating_add(subtag.len());
                    if let Some(last) = seen.get_mut(tag_end)
                        && *last != end
                        && tag.get(tag_start..tag_end) == Some(subtag)
                    {
                        *last = end;
                        paths.push(Alignment {
                            point: AlignmentPoint {
                                surface: end,
                                pronunciation: tag_end,
                            },
                            parent: Some(index),
                        });
                        // Dictionary matches advance in surface order, so this layer stays contiguous.
                        next.end = paths.len();
                    }
                }
            }
        }
        let last = paths
            .get(layers.pop()?)?
            .iter()
            .find(|path| path.point.pronunciation == tag.len())?;
        points.clear();
        points.extend(
            iter::successors(Some(last), |path| paths.get(path.parent?)).map(|path| path.point),
        );
        points.reverse();
        Some(points)
    }
}

#[cfg(feature = "train")]
#[derive(Clone, Copy, Default)]
struct OccurrenceCount(u32);

#[cfg(feature = "train")]
impl OccurrenceCount {
    const fn new(value: u32) -> Self {
        Self(value)
    }

    const fn get(self) -> u32 {
        self.0
    }

    fn add(&mut self, count: u32) {
        self.0 = self.0.wrapping_add(count);
    }
}

#[cfg(feature = "train")]
#[derive(Clone, Copy, Default)]
struct TagCounts {
    distinct: OccurrenceCount,
    total: OccurrenceCount,
}

#[cfg(feature = "train")]
fn collect_counts(counts: &mut Vec<OccurrenceCount>, length: usize) {
    counts.resize(counts.len().max(length), OccurrenceCount::new(0));
    for count in counts.iter_mut().take(length) {
        count.add(1);
    }
}

#[cfg(feature = "train")]
struct Concentration(f64);

#[cfg(feature = "train")]
impl Concentration {
    const fn new(value: f64) -> Self {
        Self(value)
    }

    const fn get(self) -> f64 {
        self.0
    }
}

#[cfg(feature = "train")]
fn fit_alpha(
    config: &Config,
    numerator: &[OccurrenceCount],
    denominator: &[Vec<OccurrenceCount>],
) -> Concentration {
    let mut alpha = 0.0001;
    for _ in 0..1_000 {
        let mut first = 0.0;
        let mut second = 0.0;
        for (index, &count) in numerator.iter().enumerate() {
            let divisor = alpha + index as f64;
            first += f64::from(count.get()) / divisor;
            second -= f64::from(count.get()) / divisor / divisor;
        }
        for (index, counts) in denominator.iter().enumerate() {
            let unique = (index as u32).wrapping_add(1);
            for (index, &count) in counts.iter().enumerate() {
                let divisor = f64::from(unique) * alpha + index as f64;
                first -= f64::from(count.get().wrapping_mul(unique)) / divisor;
                second += f64::from(count.get().wrapping_mul(unique).wrapping_mul(unique))
                    / divisor
                    / divisor;
            }
        }
        let change = -first / second;
        if !change.is_finite() || change.abs() <= 0.0000001 {
            break;
        }
        let next = alpha + change;
        if next <= 0.0 {
            break;
        }
        if next > 100.0 {
            alpha = 1.0;
            if config.debug >= DebugLevel::PROGRESS {
                eprintln!("WARNING: Alpha maximization exploded, reverting to alpha={alpha}");
            }
            break;
        }
        alpha = next;
    }
    Concentration::new(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(ids: &[u16]) -> Text {
        ids.iter().copied().map(CharacterId::new).collect()
    }

    fn subword(word: Text, tags: Vec<Text>, probabilities: Vec<f64>) -> (Text, ProbEntry) {
        let mut entry = ProbEntry::new(word.clone());
        entry.set_num_tags(1);
        let level = entry.levels_mut().first_mut().unwrap();
        level.probabilities = probabilities
            .into_iter()
            .map(TranslationWeight::new)
            .collect();
        level.tags = tags;
        (word, entry)
    }

    #[cfg(feature = "predict")]
    #[test]
    fn pronunciation_beam_keeps_the_first_tied_prefix() {
        let entries = BTreeMap::from([
            subword(text(&[1]), vec![text(&[7]), text(&[8])], vec![0.0, 0.0]),
            subword(text(&[2]), vec![text(&[9])], vec![0.0]),
            subword(text(&[1, 2]), vec![text(&[10])], vec![0.0]),
        ]);
        let dictionary = Dictionary::build(entries, DictionaryCount::default()).unwrap();
        let language = LanguageModel::new(LanguageModelOrder::new(2));
        let mut result = Vec::new();

        generate_candidates(
            &dictionary,
            &language,
            &text(&[1, 2]),
            TagLevel::FIRST,
            Some(1),
            None,
            &mut result,
        );

        assert_eq!(
            result
                .iter()
                .map(|(tag, _)| tag.as_slice())
                .collect::<Vec<_>>(),
            [text(&[10]).as_slice(), text(&[7, 9]).as_slice()]
        );
        let total: f64 = result.iter().map(|(_, confidence)| confidence.get()).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[cfg(feature = "predict")]
    #[test]
    fn compatible_subword_paths_contribute_to_one_pronunciation() -> io::Result<()> {
        let entries = BTreeMap::from([
            subword(text(&[1]), vec![text(&[7])], vec![0.0]),
            subword(text(&[2]), vec![text(&[8])], vec![0.0]),
            subword(
                text(&[1, 2]),
                vec![text(&[7, 8]), text(&[9, 10]), text(&[11, 12])],
                vec![0.0, 0.0, f64::NEG_INFINITY],
            ),
        ]);
        let dictionary = Dictionary::build(entries, DictionaryCount::default())?;
        let language = LanguageModel::new(LanguageModelOrder::new(2));
        let mut result = Vec::new();

        generate_candidates(
            &dictionary,
            &language,
            &text(&[1, 2]),
            TagLevel::FIRST,
            None,
            None,
            &mut result,
        );

        let [(first, confidence), (second, remainder)] = result.as_slice() else {
            panic!("expected two unique pronunciations, got {result:?}");
        };
        assert_eq!(first.as_slice(), text(&[7, 8]));
        assert_eq!(second.as_slice(), text(&[9, 10]));
        assert!((confidence.get() - 2.0 / 3.0).abs() < 1e-12);
        assert!((remainder.get() - 1.0 / 3.0).abs() < 1e-12);
        Ok(())
    }

    #[cfg(feature = "train")]
    #[test]
    fn training_has_finite_probability_for_a_unique_pronunciation() -> io::Result<()> {
        let word = text(&[1]);
        let tag = text(&[7]);
        let mut entry = ModelEntry::new(word.clone());
        entry.set_num_tags(1);
        entry
            .levels_mut()
            .first_mut()
            .unwrap()
            .tags
            .push(tag.clone());
        let dictionary = Dictionary::build(
            BTreeMap::from([(word.clone(), entry)]),
            DictionaryCount::default(),
        )?;
        let mut subwords = Dictionary::build(
            BTreeMap::from([subword(word, vec![tag], Vec::new())]),
            DictionaryCount::default(),
        )?;

        let language = train(
            &Config::default(),
            &dictionary,
            &mut subwords,
            TagLevel::FIRST,
        )?;

        assert!(language.is_some());
        assert_eq!(
            subwords.entries[0].levels()[0].probabilities,
            [TranslationWeight::new(0.0)]
        );
        Ok(())
    }
}
