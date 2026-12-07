//! Turning a repeatedly-detokenised prefix into deltas that never split a character.
//!
//! An engine detokenises ids, and a token can be half of a multi-byte character: the trait documents that
//! [`TokenInfo::text`](tl_api::TokenInfo) "may be a partial UTF-8 sequence rendered lossily", so the end of the
//! decoded string is a U+FFFD until a later token completes the character. Sending that replacement character out
//! and then comparing prefixes is what silently truncates a stream, so the rule here is:
//!
//! - while the decoded text ends in U+FFFD, hold everything back;
//! - once a later token completes the character, emit from the last thing we sent;
//! - when the run ends, flush whatever is still held (a genuinely invalid byte stays U+FFFD).
//!
//! Nothing is ever dropped: if the engine's text stops agreeing with what we already sent (it should not), the
//! shared prefix is recomputed rather than the stream being abandoned.

/// The text a client has already received, and the machinery to extend it safely.
#[derive(Debug, Default, Clone)]
pub struct IncrementalText {
    emitted: String,
}

impl IncrementalText {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed the detokenised text of everything generated so far; returns the part to send now, if any.
    pub fn push(&mut self, full: &str) -> Option<String> {
        self.advance(full, true)
    }

    /// Flush the tail when the run is over, even if it still ends in U+FFFD.
    pub fn finish(&mut self, full: &str) -> Option<String> {
        self.advance(full, false)
    }

    /// The text already handed to the client, for tests and logs.
    pub fn emitted(&self) -> &str {
        &self.emitted
    }

    fn advance(&mut self, full: &str, hold_partial: bool) -> Option<String> {
        if hold_partial && full.ends_with(char::REPLACEMENT_CHARACTER) {
            return None;
        }
        let delta = if full.starts_with(self.emitted.as_str()) {
            full[self.emitted.len()..].to_string()
        } else {
            // Resynchronise on the common prefix instead of dropping the rest.
            full[common_prefix_len(&self.emitted, full)..].to_string()
        };
        if delta.is_empty() {
            return None;
        }
        self.emitted = full.to_string();
        Some(delta)
    }
}

/// Byte length of the longest common prefix, always on a character boundary of both strings.
fn common_prefix_len(left: &str, right: &str) -> usize {
    let mut length = 0;
    for (a, b) in left.chars().zip(right.chars()) {
        if a != b {
            break;
        }
        length += a.len_utf8();
    }
    length
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPLACEMENT: &str = "\u{FFFD}";

    #[test]
    fn plain_text_passes_through_in_pieces() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push("Hello"), Some("Hello".to_string()));
        assert_eq!(text.push("Hello world"), Some(" world".to_string()));
        assert_eq!(text.push("Hello world"), None);
        assert_eq!(text.finish("Hello world"), None);
        assert_eq!(text.emitted(), "Hello world");
    }

    #[test]
    fn a_split_character_is_held_back_then_emitted_whole() {
        let mut text = IncrementalText::new();
        // First byte of a four-byte emoji: the engine can only render it lossily.
        assert_eq!(text.push(REPLACEMENT), None);
        // The rest completes it, and we have sent nothing yet.
        assert_eq!(text.push("😀"), Some("😀".to_string()));
        assert_eq!(text.finish("😀"), None);
    }

    #[test]
    fn a_split_character_after_text_keeps_the_prefix() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push("a"), Some("a".to_string()));
        assert_eq!(text.push(&format!("a{REPLACEMENT}")), None);
        assert_eq!(text.push("aé"), Some("é".to_string()));
        assert_eq!(text.push("aé b"), Some(" b".to_string()));
    }

    #[test]
    fn later_tokens_continue_the_stream_after_a_split() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push(REPLACEMENT), None);
        assert_eq!(text.push("😀"), Some("😀".to_string()));
        // The bug this guards against: every later token used to be dropped.
        assert_eq!(text.push("😀 and"), Some(" and".to_string()));
        assert_eq!(text.push("😀 and more"), Some(" more".to_string()));
    }

    #[test]
    fn a_lone_invalid_byte_is_flushed_as_replacement() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push(REPLACEMENT), None);
        assert_eq!(text.finish(REPLACEMENT), Some(REPLACEMENT.to_string()));
    }

    #[test]
    fn a_character_split_over_three_tokens_waits_for_the_last() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push(REPLACEMENT), None);
        assert_eq!(text.push(&format!("{REPLACEMENT}{REPLACEMENT}")), None);
        assert_eq!(text.push("🎉"), Some("🎉".to_string()));
    }

    #[test]
    fn text_that_changes_its_mind_still_gets_sent() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push("abc"), Some("abc".to_string()));
        assert_eq!(text.push("abd"), Some("d".to_string()));
        assert_eq!(text.push("xyz"), Some("xyz".to_string()));
    }

    #[test]
    fn a_multi_byte_character_is_never_cut() {
        let mut text = IncrementalText::new();
        assert_eq!(text.push("héllo"), Some("héllo".to_string()));
        assert_eq!(text.push("héllo wörld"), Some(" wörld".to_string()));
        assert_eq!(text.push("héllo wörld 🙂"), Some(" 🙂".to_string()));
    }
}
