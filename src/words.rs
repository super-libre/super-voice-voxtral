// SPDX-License-Identifier: GPL-3.0-only
//! Per-word confidence: what a transcript's words score, by the contract's
//! `token_min` recipe (`stack-patches/confidence-design/contract-draft.md`).
//!
//! A word's score is the probability of its least likely token, under the
//! model's softmax as it decoded greedily. Tokens that are only punctuation
//! or whitespace are left out, unless every token of the word is. The
//! probabilities come from the decoder (`voxtral::decode::score_logits`),
//! computed on the device: only a few numbers a token are read back.
//!
//! The words must line up with the text the response carries, which the
//! backend edits after decoding: [`crate::inference`]'s clean-up deletes
//! quote artifacts and whitespace, and [`crate::vocabulary`] respells terms.
//! So every character of the text carries the tokens it came from, through
//! each edit, and a word takes the tokens of its characters. A word an edit
//! merged takes the tokens of every word it came from: the minimum of
//! theirs.

use std::ops::Range;

use serde::Serialize;

use crate::voxtral::decode::TokenScore;

/// What a request asks for, its `options.words`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordsMode {
    /// No words: the default, and what previews get.
    #[default]
    None,
    /// Words with their scores.
    Scores,
    /// Words with their scores and the model's other guesses.
    Alternatives,
}

impl WordsMode {
    /// `options.words`; anything unknown asks for nothing, as an old backend
    /// would treat it.
    pub fn parse(value: Option<&str>) -> Self {
        match value {
            Some("scores") => Self::Scores,
            Some("alternatives") => Self::Alternatives,
            _ => Self::None,
        }
    }
}

/// One word of a response.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Word {
    pub text: String,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternatives: Option<Vec<Alternative>>,
}

/// Another guess for a word.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Alternative {
    pub text: String,
    pub score: f32,
}

/// The most alternatives a word carries.
const MAX_ALTERNATIVES: usize = 5;

/// A decoded token, as words are built from it.
#[derive(Clone, Debug)]
pub struct ScoredToken {
    /// Its probability.
    pub prob: f32,
    /// Whether its text is only punctuation or whitespace.
    pub punctuation: bool,
    /// The likeliest tokens at its position other than itself, as text, with
    /// their probabilities, likeliest first.
    pub alternatives: Vec<(String, f32)>,
}

/// A text whose every character knows the tokens it came from.
#[derive(Clone, Debug)]
pub struct Scored {
    pub text: String,
    /// One entry a character of `text`: the indices of its tokens.
    origins: Vec<Vec<usize>>,
    tokens: Vec<ScoredToken>,
}

impl Scored {
    /// The text of `pieces`, each token's own text in decode order (see
    /// [`token_texts`]), with each token's scores.
    pub fn from_pieces(pieces: &[String], tokens: Vec<ScoredToken>) -> Self {
        let mut text = String::new();
        let mut origins = Vec::new();
        for (index, piece) in pieces.iter().enumerate() {
            for c in piece.chars() {
                text.push(c);
                origins.push(vec![index]);
            }
        }
        Self {
            text,
            origins,
            tokens,
        }
    }

    /// The texts of `parts`, one after another with a space between each two,
    /// every character keeping its tokens: a transcript made in pieces, see
    /// [`crate::inference::Transcript::joined`].
    pub fn joined(parts: Vec<Self>) -> Self {
        let mut text = String::new();
        let mut origins = Vec::new();
        let mut tokens = Vec::new();
        for part in parts {
            if !text.is_empty() {
                text.push(' ');
                origins.push(Vec::new());
            }
            let offset = tokens.len();
            text.push_str(&part.text);
            origins.extend(
                part.origins
                    .into_iter()
                    .map(|of| of.into_iter().map(|index| index + offset).collect()),
            );
            tokens.extend(part.tokens);
        }
        Self {
            text,
            origins,
            tokens,
        }
    }

    /// The same characters after an edit that only deleted some, `edited`:
    /// the clean-up of [`crate::inference`]. `None` when `edited` is not
    /// what deleting characters from this text gives, apart from whitespace.
    pub fn after_deletions(&self, edited: &str) -> Option<Self> {
        let source: Vec<char> = self.text.chars().collect();
        let mut at = 0;
        let mut origins = Vec::with_capacity(edited.len());
        for c in edited.chars() {
            if c.is_whitespace() {
                origins.push(Vec::new());
                continue;
            }
            while at < source.len() && source[at] != c {
                at += 1;
            }
            if at == source.len() {
                return None;
            }
            origins.push(self.origins[at].clone());
            at += 1;
        }
        Some(Self {
            text: edited.to_string(),
            origins,
            tokens: self.tokens.clone(),
        })
    }

    /// The text after replacements, `edited`: each of `edits` replaced the
    /// bytes `.0` of this text with the bytes `.1` of `edited`, in order, and
    /// everything between them is unchanged. A replaced span's characters
    /// take the tokens of all it replaced.
    pub fn after_replacements(&self, edited: &str, edits: &[(Range<usize>, Range<usize>)]) -> Self {
        let byte_char = |text: &str, byte: usize| text[..byte].chars().count();
        let mut origins = Vec::with_capacity(edited.len());
        let (mut from, mut to) = (0, 0);
        for (source, target) in edits {
            // Unchanged up to the edit.
            let start = byte_char(&self.text, from);
            let count = byte_char(&edited[to..], target.start - to);
            origins.extend(self.origins[start..start + count].iter().cloned());
            // The edit itself.
            let replaced = byte_char(&self.text, source.start)..byte_char(&self.text, source.end);
            let mut merged: Vec<usize> = self.origins[replaced].iter().flatten().copied().collect();
            merged.sort_unstable();
            merged.dedup();
            let count = edited[target.clone()].chars().count();
            origins.extend(std::iter::repeat_n(merged, count));
            from = source.end;
            to = target.end;
        }
        let start = byte_char(&self.text, from);
        origins.extend(self.origins[start..].iter().cloned());
        Self {
            text: edited.to_string(),
            origins,
            tokens: self.tokens.clone(),
        }
    }

    /// The words of the text, split at whitespace as the contract lines them
    /// up, with their scores, and their alternatives when `alternatives`.
    /// `None` when a word cannot be traced to a token.
    pub fn words(&self, alternatives: bool) -> Option<Vec<Word>> {
        let chars: Vec<char> = self.text.chars().collect();
        let mut words = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            let mut tokens: Vec<usize> = self.origins[start..i].iter().flatten().copied().collect();
            tokens.sort_unstable();
            tokens.dedup();
            let text: String = chars[start..i].iter().collect();
            words.push(self.word(text, &tokens, alternatives)?);
        }
        Some(words)
    }

    fn word(&self, text: String, tokens: &[usize], alternatives: bool) -> Option<Word> {
        let all: Vec<&ScoredToken> = tokens.iter().filter_map(|&t| self.tokens.get(t)).collect();
        if all.is_empty() {
            return None;
        }
        let worded: Vec<&&ScoredToken> = all.iter().filter(|t| !t.punctuation).collect();
        let score = if worded.is_empty() {
            all.iter().map(|t| t.prob).fold(f32::INFINITY, f32::min)
        } else {
            worded.iter().map(|t| t.prob).fold(f32::INFINITY, f32::min)
        };
        let alternatives = alternatives.then(|| {
            let first = worded.first().copied().copied().unwrap_or(all[0]);
            let core = text.trim_matches(|c: char| !c.is_alphanumeric());
            let mut seen: Vec<String> = Vec::new();
            first
                .alternatives
                .iter()
                .filter_map(|(guess, prob)| {
                    let guess = guess.trim().trim_matches(|c: char| !c.is_alphanumeric());
                    let lower = guess.to_lowercase();
                    (!guess.is_empty() && lower != core.to_lowercase() && !seen.contains(&lower))
                        .then(|| {
                            seen.push(lower);
                            Alternative {
                                text: guess.to_string(),
                                score: *prob,
                            }
                        })
                })
                .take(MAX_ALTERNATIVES)
                .collect::<Vec<_>>()
        });
        Some(Word {
            text,
            score: score.clamp(0.0, 1.0),
            alternatives: alternatives.filter(|a| !a.is_empty()),
        })
    }
}

/// Each token's own text, in order: the characters its decode added to the
/// text before it. A character split over several tokens belongs to the one
/// that completed it; `decode` turns the ids so far into text.
pub fn token_texts<E>(
    tokens: &[u32],
    decode: impl Fn(&[u32]) -> Result<String, E>,
) -> Result<Vec<String>, E> {
    let mut pieces: Vec<String> = Vec::with_capacity(tokens.len());
    let mut previous = String::new();
    for end in 1..=tokens.len() {
        let text = decode(&tokens[..end])?;
        // A partial character decodes as U+FFFD until its last byte comes.
        let settled = text.trim_end_matches('\u{FFFD}');
        let common = previous
            .char_indices()
            .zip(settled.chars())
            .find(|((_, a), b)| a != b)
            .map_or(previous.len().min(settled.len()), |((at, _), _)| at);
        // Characters the earlier pieces held that this decode changed move to
        // this token.
        let mut lost = previous[common..].chars().count();
        while lost > 0 {
            let Some(earlier) = pieces.iter_mut().rev().find(|p| !p.is_empty()) else {
                break;
            };
            let count = earlier.chars().count();
            let keep = count.saturating_sub(lost);
            lost -= count - keep;
            *earlier = earlier.chars().take(keep).collect();
        }
        pieces.push(settled[common..].to_string());
        previous = settled.to_string();
    }
    Ok(pieces)
}

/// Whether a token's text is only punctuation or whitespace.
pub fn is_punctuation(text: &str) -> bool {
    text.chars().all(|c| {
        c.is_whitespace()
            || c.is_ascii_punctuation()
            || matches!(c, '…' | '“' | '”' | '‘' | '’' | '«' | '»' | '¿' | '¡')
    })
}

/// Builds each token's scores: its probability, whether it is punctuation,
/// and its alternatives as text.
pub fn scored_tokens(
    pieces: &[String],
    scores: &[TokenScore],
    tokens: &[u32],
    piece_of: impl Fn(u32) -> Option<String>,
) -> Vec<ScoredToken> {
    pieces
        .iter()
        .zip(scores)
        .zip(tokens)
        .map(|((piece, score), &token)| ScoredToken {
            prob: score.prob,
            punctuation: is_punctuation(piece),
            alternatives: score
                .top
                .iter()
                .filter(|(id, _)| *id != token)
                .filter_map(|&(id, prob)| piece_of(id).map(|text| (text, prob)))
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(prob: f32, punctuation: bool) -> ScoredToken {
        ScoredToken {
            prob,
            punctuation,
            alternatives: Vec::new(),
        }
    }

    fn scored(pieces: &[&str], probs: &[f32]) -> Scored {
        let pieces: Vec<String> = pieces.iter().map(ToString::to_string).collect();
        let tokens = pieces
            .iter()
            .zip(probs)
            .map(|(p, &prob)| token(prob, is_punctuation(p)))
            .collect();
        Scored::from_pieces(&pieces, tokens)
    }

    #[test]
    fn a_word_scores_its_least_likely_token_but_punctuation() {
        let s = scored(&[" Ship", " Ko", "koro", "."], &[0.99, 0.4, 0.8, 0.1]);
        let words = s.words(false).unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Ship", "Kokoro."]);
        assert!((words[0].score - 0.99).abs() < 1e-6);
        // The full stop's 0.1 is left out.
        assert!((words[1].score - 0.4).abs() < 1e-6);
    }

    #[test]
    fn a_word_of_punctuation_alone_scores_its_own_tokens() {
        let s = scored(&[" Yes", " -", " no"], &[0.9, 0.3, 0.8]);
        let words = s.words(false).unwrap();
        assert_eq!(words[1].text, "-");
        assert!((words[1].score - 0.3).abs() < 1e-6);
    }

    #[test]
    fn deletions_keep_each_characters_tokens() {
        let s = scored(&[" \"'", "Hello", "  world", "'\""], &[0.5, 0.9, 0.7, 0.5]);
        let edited = "Hello world";
        let words = s.after_deletions(edited).unwrap().words(false).unwrap();
        assert_eq!(words.len(), 2);
        assert!((words[0].score - 0.9).abs() < 1e-6);
        assert!((words[1].score - 0.7).abs() < 1e-6);
        assert!(s.after_deletions("Goodbye").is_none());
    }

    #[test]
    fn a_respelled_run_takes_the_minimum_of_its_words() {
        let s = scored(&[" cube", " CL", " rocks"], &[0.9, 0.6, 0.95]);
        let s = Scored::from_pieces(
            &[" cube".into(), " CL".into(), " rocks".into()],
            s.tokens.clone(),
        )
        .after_deletions("cube CL rocks")
        .unwrap();
        // "cube CL" (bytes 0..7) became "CubeCL" (bytes 0..6).
        let edited = "CubeCL rocks";
        let words = s
            .after_replacements(edited, &[(0..7, 0..6)])
            .words(false)
            .unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["CubeCL", "rocks"]);
        assert!((words[0].score - 0.6).abs() < 1e-6);
        assert!((words[1].score - 0.95).abs() < 1e-6);
    }

    #[test]
    fn joined_pieces_keep_each_words_own_tokens() {
        let first = scored(&[" Hello", " there", "."], &[0.9, 0.5, 0.2])
            .after_deletions("Hello there.")
            .unwrap();
        let second = scored(&[" Gen", "eral"], &[0.3, 0.8])
            .after_deletions("General")
            .unwrap();
        let joined = Scored::joined(vec![first, second]);
        assert_eq!(joined.text, "Hello there. General");
        let words = joined.words(false).unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Hello", "there.", "General"]);
        assert!((words[1].score - 0.5).abs() < 1e-6);
        // The second piece's tokens, not the first's at the same index.
        assert!((words[2].score - 0.3).abs() < 1e-6);
    }

    #[test]
    fn the_words_line_up_with_the_text() {
        let s = scored(&[" a", "b", " c", ", ", "d"], &[0.9; 5]);
        let words = s.words(false).unwrap();
        assert!(
            words
                .iter()
                .map(|w| w.text.as_str())
                .eq(s.text.split_whitespace())
        );
    }

    #[test]
    fn alternatives_are_other_whole_guesses_at_the_first_token() {
        let mut tokens = vec![token(0.4, false), token(0.9, false)];
        tokens[0].alternatives = vec![
            (" cocoa".into(), 0.2),
            (" Ko".into(), 0.1),
            (" ko".into(), 0.05),
            (",".into(), 0.01),
        ];
        let s = Scored::from_pieces(&[" Ko".into(), "koro".into()], tokens);
        let words = s.words(true).unwrap();
        let alts: Vec<&str> = words[0]
            .alternatives
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.text.as_str())
            .collect();
        // "Ko" differs from "Kokoro"; its lowercase repeat and the comma go.
        assert_eq!(alts, ["cocoa", "Ko"]);
    }

    #[test]
    fn token_texts_give_a_split_character_to_the_token_that_completes_it() {
        // "é" is two bytes, here two tokens: 1 and 2.
        let decode = |ids: &[u32]| -> Result<String, ()> {
            let mut bytes = Vec::new();
            for id in ids {
                match id {
                    0 => bytes.extend_from_slice(b" caf"),
                    1 => bytes.push(0xC3),
                    2 => bytes.push(0xA9),
                    _ => bytes.extend_from_slice(b" ok"),
                }
            }
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        };
        let pieces = token_texts(&[0, 1, 2, 3], decode).unwrap();
        assert_eq!(pieces, [" caf", "", "é", " ok"]);
    }

    #[test]
    fn the_mode_is_read_from_the_option() {
        assert_eq!(WordsMode::parse(None), WordsMode::None);
        assert_eq!(WordsMode::parse(Some("none")), WordsMode::None);
        assert_eq!(WordsMode::parse(Some("scores")), WordsMode::Scores);
        assert_eq!(
            WordsMode::parse(Some("alternatives")),
            WordsMode::Alternatives
        );
        assert_eq!(WordsMode::parse(Some("everything")), WordsMode::None);
    }
}
