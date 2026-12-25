// SPDX-License-Identifier: GPL-3.0-only
//! Per-word confidence, as the contract has it: each word of the transcript
//! with how sure the decoder was of it, and the other whole words it might
//! have meant.
//!
//! - **Confidence**, the model's own number, which nothing here converts:
//!   the probability of the word's least likely token, under the model's
//!   softmax as it decoded greedily. Tokens that are only punctuation or
//!   whitespace are left out, unless every token of the word is. The
//!   probabilities come from the decoder (`voxtral::decode::score_logits`),
//!   computed on the device: only a few numbers a token are read back.
//! - **Alternatives**, at most three: the other likeliest tokens where the
//!   word's first token was chosen, each kept only when the decoder showed
//!   it is a whole word. Fed in place of the chosen token, at its position,
//!   the model's next choice must start a new word, end the text, or only
//!   close the word with punctuation ([`ends_word`]). A guess not shown
//!   whole may be the start of a longer word, and the contract sends whole
//!   words only; a word with none shown whole has no alternatives.
//!   [`worth_checking`] says which guesses are worth that one decoder step
//!   (`voxtral::decode::StepDecoder::check_guesses`).
//!
//! The words must line up with the text the response carries, which the
//! backend edits after decoding: [`crate::inference`]'s clean-up deletes
//! quote artifacts and whitespace, and [`crate::vocabulary`] respells terms.
//! So every character of the text carries the tokens it came from, through
//! each edit, and a word takes the tokens of its characters. A word an edit
//! merged takes the tokens of every word it came from: the minimum of
//! theirs. A respelled word has no alternatives: the guesses were for the
//! words it replaced.

use std::ops::Range;

use serde::Serialize;

use crate::voxtral::decode::TokenScore;

/// Whether a request's `options.words`, or a realtime `start` frame's
/// `words`, asks for words: only `true` does. Anything else asks for none,
/// as a backend that did not know the field would read it; it never fails
/// the request.
pub fn wanted(value: Option<&serde_json::Value>) -> bool {
    matches!(value, Some(serde_json::Value::Bool(true)))
}

/// One word of a response.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Word {
    /// The word as it appears in the transcript, punctuation attached.
    pub text: String,
    /// From 0 to 1; higher is surer. The decoder's `f32` as the shortest
    /// decimal that reads back as it, so that the JSON says `0.3`, not the
    /// `0.30000001192092896` a widened `f32` would.
    pub confidence: f64,
    /// Other whole words the model might have meant, likeliest first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
}

/// The most alternatives a word carries.
const MAX_ALTERNATIVES: usize = 3;

/// The least probability an alternative is given at.
pub const ALTERNATIVE_FLOOR: f32 = 0.02;

/// One of the other likeliest tokens at a choice.
#[derive(Clone, Debug, PartialEq)]
pub struct Guess {
    /// Its text, as the tokenizer gives its piece.
    pub text: String,
    /// Its probability.
    pub prob: f32,
    /// Whether the decoder showed it is a whole word (see [`ends_word`]).
    pub complete: bool,
}

/// A decoded token, as words are built from it.
#[derive(Clone, Debug)]
pub struct ScoredToken {
    /// Its probability.
    pub prob: f32,
    /// Whether its text is only punctuation or whitespace.
    pub punctuation: bool,
    /// The likeliest tokens at its position other than itself, likeliest
    /// first.
    pub alternatives: Vec<Guess>,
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
    /// take the tokens of all it replaced, whose guesses no longer stand
    /// for a word of the text.
    pub fn after_replacements(&self, edited: &str, edits: &[(Range<usize>, Range<usize>)]) -> Self {
        let byte_char = |text: &str, byte: usize| text[..byte].chars().count();
        let mut origins = Vec::with_capacity(edited.len());
        let mut tokens = self.tokens.clone();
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
            for &t in &merged {
                if let Some(token) = tokens.get_mut(t) {
                    token.alternatives.clear();
                }
            }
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
            tokens,
        }
    }

    /// The words of the text, split at whitespace as the contract lines them
    /// up, with their confidence and the alternatives the decoder showed
    /// whole. `None` when a word cannot be traced to a token.
    pub fn words(&self) -> Option<Vec<Word>> {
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
            words.push(self.word(text, &tokens)?);
        }
        Some(words)
    }

    fn word(&self, text: String, tokens: &[usize]) -> Option<Word> {
        let all: Vec<&ScoredToken> = tokens.iter().filter_map(|&t| self.tokens.get(t)).collect();
        let worded: Vec<&ScoredToken> = all.iter().copied().filter(|t| !t.punctuation).collect();
        let counted = if worded.is_empty() { &all } else { &worded };
        let first = *counted.first()?;
        let confidence = counted.iter().map(|t| t.prob).fold(f32::INFINITY, f32::min);
        let core = bare(&text).to_lowercase();
        let mut alternatives: Vec<String> = Vec::new();
        for guess in &first.alternatives {
            let spelled = bare(&guess.text);
            let lower = spelled.to_lowercase();
            if guess.complete
                && guess.prob >= ALTERNATIVE_FLOOR
                && spelled.chars().any(char::is_alphanumeric)
                && lower != core
                && !alternatives.iter().any(|a| a.to_lowercase() == lower)
            {
                alternatives.push(spelled.to_string());
            }
            if alternatives.len() == MAX_ALTERNATIVES {
                break;
            }
        }
        Some(Word {
            text,
            confidence: shortest(confidence.clamp(0.0, 1.0)),
            alternatives,
        })
    }
}

/// `text` without the whitespace and punctuation around it.
fn bare(text: &str) -> &str {
    text.trim().trim_matches(|c: char| !c.is_alphanumeric())
}

/// `x` as the `f64` of its shortest decimal form.
fn shortest(x: f32) -> f64 {
    x.to_string().parse().unwrap_or_else(|_| f64::from(x))
}

/// Whether a guess, `guess` the text of its token, in place of the chosen
/// token `chosen`, after a token `previous` (`None` at the start, or after a
/// special token), is worth the decoder's check that it is a whole word:
/// what a word could send and the check alone can tell. The chosen token
/// begins a word, after whitespace or as the first of its text, and holds a
/// letter or a digit; the guess begins a word the same way and holds one too.
#[must_use]
pub fn worth_checking(previous: Option<&str>, chosen: &str, guess: &str) -> bool {
    let spaced = |t: &str| t.starts_with(char::is_whitespace);
    let worded = |t: &str| t.chars().any(char::is_alphanumeric);
    let starts_word =
        spaced(chosen) || previous.is_none_or(|p| p.is_empty() || p.ends_with(char::is_whitespace));
    starts_word && worded(chosen) && worded(guess) && spaced(guess) == spaced(chosen)
}

/// Whether `next`, the model's choice after a guess as the tokenizer gives
/// its piece, shows the guess ended a word: empty (a special token, the end
/// of the text among them), beginning with whitespace, or only punctuation
/// that closes a word. A letter, a digit, an apostrophe or a hyphen would
/// continue it, and bytes that are not a whole character (U+FFFD) may.
#[must_use]
pub fn ends_word(next: &str) -> bool {
    next.is_empty()
        || next.starts_with(char::is_whitespace)
        || next.chars().all(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '"' | '”' | '»' | '…'
                )
        })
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
/// and its alternatives with their text, each complete when the decoder
/// checked it and `ends` says its next choice ended it as a word.
pub fn scored_tokens(
    pieces: &[String],
    scores: &[TokenScore],
    tokens: &[u32],
    piece_of: impl Fn(u32) -> Option<String>,
    ends: impl Fn(u32) -> bool,
) -> Vec<ScoredToken> {
    pieces
        .iter()
        .zip(scores)
        .zip(tokens)
        .map(|((piece, score), &token)| ScoredToken {
            // Voxtral Realtime's [STREAMING_PAD] and [STREAMING_WORD] stay in. Leaving them
            // out was tried: AUROC 0.9167 -> 0.9183 (95% CI of the gain [-0.008, +0.011]) on
            // 614 LibriSpeech words, dropped as in heavy noise the timing doubt partly tracks
            // real errors, such as inserted words.
            prob: score.prob,
            punctuation: is_punctuation(piece),
            alternatives: score
                .top
                .iter()
                .filter(|(id, _)| *id != token)
                .filter_map(|&(id, prob)| {
                    let complete = score
                        .checked
                        .iter()
                        .any(|&(guess, next)| guess == id && ends(next));
                    piece_of(id).map(|text| Guess {
                        text,
                        prob,
                        complete,
                    })
                })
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

    /// Guesses with their texts and probabilities, shown whole or not.
    fn guesses(guesses: &[(&str, f32)], complete: bool) -> Vec<Guess> {
        guesses
            .iter()
            .map(|&(text, prob)| Guess {
                text: text.to_string(),
                prob,
                complete,
            })
            .collect()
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
        let words = s.words().unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Ship", "Kokoro."]);
        // As the shortest decimals of the decoder's numbers.
        assert_eq!(words[0].confidence, 0.99);
        // The full stop's 0.1 is left out.
        assert_eq!(words[1].confidence, 0.4);
    }

    #[test]
    fn a_word_of_punctuation_alone_scores_its_own_tokens() {
        let s = scored(&[" Yes", " -", " no"], &[0.9, 0.3, 0.8]);
        let words = s.words().unwrap();
        assert_eq!(words[1].text, "-");
        assert_eq!(words[1].confidence, 0.3);
    }

    #[test]
    fn deletions_keep_each_characters_tokens() {
        let s = scored(&[" \"'", "Hello", "  world", "'\""], &[0.5, 0.9, 0.7, 0.5]);
        let edited = "Hello world";
        let words = s.after_deletions(edited).unwrap().words().unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].confidence, 0.9);
        assert_eq!(words[1].confidence, 0.7);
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
            .words()
            .unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["CubeCL", "rocks"]);
        assert_eq!(words[0].confidence, 0.6);
        assert_eq!(words[1].confidence, 0.95);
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
        let words = joined.words().unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Hello", "there.", "General"]);
        assert_eq!(words[1].confidence, 0.5);
        // The second piece's tokens, not the first's at the same index.
        assert_eq!(words[2].confidence, 0.3);
    }

    #[test]
    fn the_words_line_up_with_the_text() {
        let s = scored(&[" a", "b", " c", ", ", "d"], &[0.9; 5]);
        let words = s.words().unwrap();
        assert!(
            words
                .iter()
                .map(|w| w.text.as_str())
                .eq(s.text.split_whitespace())
        );
    }

    #[test]
    fn alternatives_are_other_whole_guesses_at_the_first_token() {
        let mut tokens = vec![token(0.4, false), token(0.9, false), token(0.95, false)];
        tokens[0].alternatives = guesses(
            &[
                (" cocoa", 0.2),
                (" Ko", 0.1),
                (" ko", 0.05),
                (",", 0.03),
                (" Corolla", 0.03),
                (" corona", 0.025),
                (" cacao", 0.01),
            ],
            true,
        );
        let s = Scored::from_pieces(&[" Ko".into(), "koro".into(), " sure".into()], tokens);
        let words = s.words().unwrap();
        // "Ko" differs from "Kokoro"; its lowercase repeat, the comma, the
        // fourth and the guess under the floor go.
        assert_eq!(words[0].alternatives, ["cocoa", "Ko", "Corolla"]);
        // A word without any sends none.
        assert_eq!(
            serde_json::to_value(&words[1]).unwrap(),
            serde_json::json!({ "text": "sure", "confidence": 0.95 })
        );
    }

    /// A guess the decoder did not show to be a whole word may be the start
    /// of a longer one, so it is never sent; with none shown whole, the word
    /// has no alternatives.
    #[test]
    fn only_guesses_shown_whole_are_sent() {
        let mut tokens = vec![token(0.3, false), token(0.9, false)];
        tokens[0].alternatives = guesses(&[(" co", 0.2), (" Corolla", 0.15), (" car", 0.1)], false);
        tokens[0].alternatives[1].complete = true;
        let pieces = [" Ko".to_string(), "koro".to_string()];
        let s = Scored::from_pieces(&pieces, tokens.clone());
        assert_eq!(s.words().unwrap()[0].alternatives, ["Corolla"]);

        for guess in &mut tokens[0].alternatives {
            guess.complete = false;
        }
        let bare = Scored::from_pieces(&pieces, tokens);
        assert_eq!(
            serde_json::to_value(&bare.words().unwrap()[0]).unwrap(),
            serde_json::json!({ "text": "Kokoro", "confidence": 0.3 })
        );
    }

    /// A respelled word's guesses were for the words it replaced.
    #[test]
    fn a_respelled_word_has_no_alternatives() {
        let mut tokens = vec![token(0.5, false), token(0.6, false), token(0.5, false)];
        for t in &mut tokens {
            t.alternatives = guesses(&[(" other", 0.3)], true);
        }
        let s = Scored::from_pieces(&[" cube".into(), " CL".into(), " rocks".into()], tokens)
            .after_deletions("cube CL rocks")
            .unwrap();
        let words = s
            .after_replacements("CubeCL rocks", &[(0..7, 0..6)])
            .words()
            .unwrap();
        assert_eq!(words[0].alternatives, Vec::<String>::new());
        assert_eq!(words[1].alternatives, ["other"]);
    }

    /// A guess is checked only in place of a token that begins a word, and
    /// only when it begins a word the same way and holds a letter or a digit.
    #[test]
    fn only_a_word_start_in_place_of_a_word_start_is_checked() {
        assert!(worth_checking(Some(" the"), " Ko", " cocoa"));
        assert!(worth_checking(Some(" the"), " Ko", " 42"));
        // The first word of the text, and one after a special token.
        assert!(worth_checking(None, "Ko", "Co"));
        assert!(worth_checking(Some(""), "Ko", "Co"));
        assert!(!worth_checking(None, "Ko", " Co"));
        // The chosen token continues a word.
        assert!(!worth_checking(Some(" Ko"), "koro", "co"));
        // The guess continues a word, is punctuation, or is special.
        assert!(!worth_checking(Some(" the"), " Ko", "co"));
        assert!(!worth_checking(Some(" the"), " Ko", " -"));
        assert!(!worth_checking(Some(" the"), " Ko", ""));
        // The chosen token is punctuation.
        assert!(!worth_checking(Some(" the"), ",", " cocoa"));
    }

    /// The model's next choice after a guess ends it as a word when it starts
    /// a new word, ends the text, or only closes the word with punctuation.
    #[test]
    fn a_guess_ends_a_word_when_the_next_choice_does() {
        for (next, ends) in [
            (" the", true),
            (".", true),
            (",\"", true),
            ("", true), // a special token: the end of the text
            ("\n", true),
            (" ", true),
            ("nut", false), // "cocoanut"
            ("'s", false),
            ("-", false),        // "co-op"
            ("\u{FFFD}", false), // half a character
            (".com", false),
            ("42", false),
        ] {
            assert_eq!(ends_word(next), ends, "{next:?}");
        }
    }

    /// Each guess is complete when the decoder checked it and its next
    /// choice ended it.
    #[test]
    fn checked_guesses_are_complete_when_their_next_choice_ends_them() {
        let score = TokenScore {
            prob: 0.4,
            top: vec![(1, 0.4), (2, 0.3), (3, 0.2), (4, 0.1)],
            checked: vec![(2, 10), (3, 11)],
        };
        let pieces = [" Ko".to_string()];
        let text = |id: u32| Some(format!(" t{id}"));
        let tokens = scored_tokens(&pieces, &[score], &[1], text, |next| next == 10);
        let complete: Vec<(&str, bool)> = tokens[0]
            .alternatives
            .iter()
            .map(|g| (g.text.as_str(), g.complete))
            .collect();
        assert_eq!(complete, [(" t2", true), (" t3", false), (" t4", false)]);
    }

    #[test]
    fn words_are_asked_for_with_true() {
        use serde_json::json;
        assert!(wanted(Some(&json!(true))));
        for no in [
            json!(false),
            json!("raw"),
            json!("calibrated"),
            json!("scores"),
            json!("alternatives"),
            json!(1),
            json!(null),
            json!({ "kind": "raw" }),
        ] {
            assert!(!wanted(Some(&no)), "{no}");
        }
        assert!(!wanted(None));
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
}
