//! One request as the dashboard holds it: its tokens in order, each with the trace of its trip through the
//! model, and what the subtitles keep of that trace. Nothing here draws.

use tl_api::{Candidate, LensEvent, TokenInfo, TokenPhase, VisitTrace, Written};

/// One token position of a request.
#[derive(Debug, Clone)]
pub struct Column {
    pub position: u32,
    pub phase: TokenPhase,
    pub token: TokenInfo,
    /// One entry per layer visit; empty when the request did not trace this token.
    pub visits: Vec<VisitTrace>,
    /// The model's next-token distribution here, strongest first.
    pub next: Vec<Candidate>,
}

/// The request on screen: the last one the engine ran, from this terminal or from anywhere else.
#[derive(Debug, Clone, Default)]
pub struct Run {
    pub request_id: String,
    pub columns: Vec<Column>,
    /// Whether tokens are still arriving.
    pub running: bool,
    /// How it ended, once it has: tokens, seconds, why.
    pub summary: String,
}

impl Run {
    /// Take one event of the live feed. A new request replaces the one on screen.
    pub fn apply(&mut self, event: LensEvent) {
        match event {
            LensEvent::RequestStart { request_id, .. } => {
                *self = Run {
                    request_id,
                    running: true,
                    ..Run::default()
                };
            }
            LensEvent::Token {
                request_id,
                position,
                phase,
                token,
                visits,
                next,
            } => {
                if request_id != self.request_id {
                    // A request whose start was missed (the feed lagged): begin with what there is.
                    *self = Run {
                        request_id,
                        running: true,
                        ..Run::default()
                    };
                }
                let column = Column {
                    position,
                    phase,
                    token,
                    visits,
                    next,
                };
                match self.columns.iter_mut().find(|c| c.position == position) {
                    Some(existing) => *existing = column,
                    None => {
                        self.columns.push(column);
                        self.columns.sort_by_key(|c| c.position);
                    }
                }
            }
            LensEvent::RequestEnd {
                request_id,
                generated_tokens,
                generation_seconds,
                finish_reason,
                ..
            } => {
                if request_id != self.request_id {
                    return;
                }
                self.running = false;
                let rate = if generation_seconds > 0.0 {
                    format!(
                        " · {:.1} tokens/s",
                        generated_tokens as f32 / generation_seconds
                    )
                } else {
                    String::new()
                };
                self.summary = format!(
                    "{generated_tokens} tokens in {generation_seconds:.2}s{rate} · {}",
                    format!("{finish_reason:?}").to_lowercase()
                );
            }
        }
    }

    /// The number of layer visits the traced tokens went through.
    pub fn visits(&self) -> usize {
        self.columns
            .iter()
            .map(|c| c.visits.len())
            .max()
            .unwrap_or(0)
    }

    /// The token that came after the one at `index`: the next token of the run, or at its end the token the
    /// model thinks most likely.
    pub fn chosen(&self, index: usize) -> Option<&TokenInfo> {
        if let Some(next) = self.columns.get(index + 1) {
            return Some(&next.token);
        }
        self.columns
            .get(index)
            .and_then(|column| column.next.first())
            .map(|candidate| &candidate.token)
    }

    /// The text the model generated, as far as the feed has shown it: every generated token is the input of
    /// the position after it, and the last one is the model's first choice there.
    pub fn text(&self) -> String {
        self.columns
            .iter()
            .filter(|c| c.phase == TokenPhase::Generated)
            .map(|c| c.token.text.as_str())
            .collect()
    }
}

/// Which sublayer wrote something.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Attn,
    Mlp,
}

impl Part {
    pub const BOTH: [Part; 2] = [Part::Attn, Part::Mlp];

    pub fn name(self) -> &'static str {
        match self {
            Part::Attn => "attention",
            Part::Mlp => "MLP",
        }
    }

    pub fn of(self, trace: &VisitTrace) -> &[Written] {
        match self {
            Part::Attn => &trace.attn_writes,
            Part::Mlp => &trace.mlp_writes,
        }
    }
}

/// Which sublayers the subtitles read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parts {
    Both,
    Only(Part),
}

impl Parts {
    pub fn has(self, part: Part) -> bool {
        match self {
            Parts::Both => true,
            Parts::Only(only) => only == part,
        }
    }

    pub fn next(self) -> Parts {
        match self {
            Parts::Both => Parts::Only(Part::Attn),
            Parts::Only(Part::Attn) => Parts::Only(Part::Mlp),
            Parts::Only(Part::Mlp) => Parts::Both,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Parts::Both => "both",
            Parts::Only(part) => part.name(),
        }
    }
}

/// What the subtitles keep of a token's writes.
#[derive(Debug, Clone, Copy)]
pub struct Reading {
    /// Words per token.
    pub count: usize,
    pub parts: Parts,
    /// Pass over tokens that are punctuation, spaces or bytes.
    pub words_only: bool,
}

impl Default for Reading {
    fn default() -> Self {
        Reading {
            count: 4,
            parts: Parts::Both,
            words_only: true,
        }
    }
}

/// One word of a token's row: the token a write raised.
#[derive(Debug, Clone)]
pub struct Word {
    pub visit: usize,
    pub part: Part,
    pub token: TokenInfo,
    pub logit: f32,
    pub standout: f32,
    /// Every visit that wrote this word.
    pub visits: Vec<usize>,
    /// The token that came next, shown whatever its rank in the write.
    pub next: bool,
}

/// Whether a token reads as a word or part of one: it has a letter or a digit, and is neither one of the
/// model's markers nor bytes that are no text on their own.
pub fn word_like(text: &str) -> bool {
    if text.contains('\u{fffd}') {
        return false;
    }
    let trimmed = text.trim();
    if trimmed.len() >= 2
        && trimmed.starts_with('<')
        && trimmed.ends_with('>')
        && !trimmed[1..trimmed.len() - 1].contains(['<', '>', ' '])
    {
        return false;
    }
    text.chars().any(char::is_alphanumeric)
}

fn word_key(text: &str) -> String {
    text.trim().to_lowercase()
}

/// The writes of one token worth showing: for every layer visit and sublayer the token it raised most (the
/// first word-like one with `words_only`), the `count` that stand out most, in the order they were made. The
/// same word written by several layers is one entry, at the layer where it stood out most.
///
/// `next` is the token that came next. The write that raised it most is one more entry when none of the
/// others is that token, whatever its rank in that write and word or not: where the answer was written is
/// what a reader looks for first. This is the web dashboard's `pick`, and the two are tested on the same
/// cases.
pub fn pick(column: &Column, reading: Reading, next: Option<u32>) -> Vec<Word> {
    let mut found: Vec<Word> = Vec::new();
    for (visit, trace) in column.visits.iter().enumerate() {
        for part in Part::BOTH {
            if !reading.parts.has(part) {
                continue;
            }
            let chosen = part
                .of(trace)
                .iter()
                .find(|entry| !reading.words_only || word_like(&entry.token.text));
            if let Some(entry) = chosen {
                found.push(Word {
                    visit,
                    part,
                    token: entry.token.clone(),
                    logit: entry.logit,
                    standout: entry.standout,
                    visits: vec![visit],
                    next: false,
                });
            }
        }
    }
    found.sort_by(|a, b| {
        b.standout
            .total_cmp(&a.standout)
            .then(a.visit.cmp(&b.visit))
    });
    let mut kept: Vec<Word> = Vec::new();
    for word in found {
        let key = word_key(&word.token.text);
        if let Some(same) = kept
            .iter_mut()
            .find(|kept| word_key(&kept.token.text) == key)
        {
            if !same.visits.contains(&word.visit) {
                same.visits.push(word.visit);
            }
            continue;
        }
        if kept.len() < reading.count {
            kept.push(word);
        }
    }
    if let Some(next) = next.filter(|next| !kept.iter().any(|word| word.token.id == *next)) {
        let mut best: Option<Word> = None;
        let mut at: Vec<usize> = Vec::new();
        for (visit, trace) in column.visits.iter().enumerate() {
            for part in Part::BOTH {
                if !reading.parts.has(part) {
                    continue;
                }
                for entry in part.of(trace).iter().filter(|e| e.token.id == next) {
                    if !at.contains(&visit) {
                        at.push(visit);
                    }
                    if best
                        .as_ref()
                        .is_some_and(|best| best.standout >= entry.standout)
                    {
                        continue;
                    }
                    best = Some(Word {
                        visit,
                        part,
                        token: entry.token.clone(),
                        logit: entry.logit,
                        standout: entry.standout,
                        visits: Vec::new(),
                        next: true,
                    });
                }
            }
        }
        if let Some(mut best) = best {
            best.visits = at;
            kept.push(best);
        }
    }
    for word in &mut kept {
        word.visits.sort_unstable();
    }
    kept.sort_by(|a, b| {
        a.visit
            .cmp(&b.visit)
            .then((a.part == Part::Mlp).cmp(&(b.part == Part::Mlp)))
    });
    kept
}

/// The tokens of one write that the layers of a token show: the strongest `limit`, and the token that came
/// next if the write raised it less than those.
pub fn layer_words(
    written: &[Written],
    words_only: bool,
    limit: usize,
    next: Option<u32>,
) -> Vec<&Written> {
    written
        .iter()
        .filter(|entry| !words_only || word_like(&entry.token.text))
        .enumerate()
        .filter(|(index, entry)| *index < limit || Some(entry.token.id) == next)
        .map(|(_, entry)| entry)
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn written(id: u32, text: &str, standout: f32) -> Written {
        Written {
            token: TokenInfo {
                id,
                text: text.to_string(),
            },
            logit: 2.0,
            standout,
        }
    }

    /// The traces the web dashboard's self-check uses: attention's strongest token is no word and its second
    /// is " France"; the MLP's is the token the model goes on to produce, from the middle of the model on.
    pub(crate) fn column(position: u32, count: usize) -> Column {
        let visits = (0..count)
            .map(|visit| VisitTrace {
                visit: visit as u16,
                resid_norm: 1.0 + visit as f32,
                attn_norm: 0.5 + visit as f32 * 0.5,
                mlp_norm: 2.0 + visit as f32 * 0.25,
                experts: Vec::new(),
                lens: vec![Candidate {
                    token: TokenInfo {
                        id: 1000 + visit as u32,
                        text: format!("tok{visit}"),
                    },
                    prob: 0.5,
                }],
                attn_writes: vec![
                    written(3000 + visit as u32, "\n\n", 6.0 + visit as f32 * 0.1),
                    written(4000, " France", 5.0 + visit as f32 * 0.1),
                ],
                mlp_writes: vec![if visit >= count / 2 {
                    written(900, " next", 1.0 + visit as f32)
                } else {
                    written(
                        5000 + visit as u32,
                        &format!("w{visit}"),
                        1.0 + visit as f32,
                    )
                }],
                intervened: false,
            })
            .collect();
        Column {
            position,
            phase: TokenPhase::Prompt,
            token: TokenInfo {
                id: 100 + position,
                text: " Hello".to_string(),
            },
            visits,
            next: vec![Candidate {
                token: TokenInfo {
                    id: 900,
                    text: " next".to_string(),
                },
                prob: 0.8,
            }],
        }
    }

    fn reading(count: usize, parts: Parts, words_only: bool) -> Reading {
        Reading {
            count,
            parts,
            words_only,
        }
    }

    #[test]
    fn the_words_of_a_token_are_the_writes_that_stand_out_most_in_layer_order() {
        let column = column(0, 48);
        let words = pick(&column, reading(4, Parts::Both, true), None);
        assert_eq!(words.len(), 4);
        assert!(words.iter().all(|word| word_like(&word.token.text)));
        assert!(words.windows(2).all(|pair| pair[0].visit <= pair[1].visit));
        // The same word written by every layer is one entry, at the layer where it stood out most.
        let france = pick(&column, reading(4, Parts::Only(Part::Attn), true), None);
        assert_eq!(france.len(), 1);
        assert_eq!(france[0].token.text, " France");
        assert_eq!(france[0].visit, 47);
        assert_eq!(france[0].visits.len(), 48);
        // Without the filter the strongest token of a write is shown whatever it is: here the same line
        // break from every layer, which is one entry.
        let raw = pick(&column, reading(2, Parts::Only(Part::Attn), false), None);
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].token.text, "\n\n");
        let mlp = pick(&column, reading(8, Parts::Only(Part::Mlp), true), None);
        assert_eq!(mlp.len(), 8);
        assert!(mlp.iter().all(|word| word.part == Part::Mlp));
    }

    #[test]
    fn the_write_that_named_the_token_that_came_next_is_one_more_word() {
        let column = column(0, 48);
        let named = pick(&column, reading(2, Parts::Both, true), Some(3005));
        let gold: Vec<&Word> = named.iter().filter(|word| word.next).collect();
        assert_eq!(named.len(), 3);
        assert_eq!(gold.len(), 1);
        assert_eq!(
            (gold[0].token.id, gold[0].visit, gold[0].part),
            (3005, 5, Part::Attn)
        );
        // Not twice when it is already one of the words, and not from a sublayer that is left out.
        let already = pick(&column, reading(4, Parts::Both, true), Some(900));
        assert_eq!(already.len(), 4);
        assert!(already.iter().all(|word| !word.next));
        let left_out = pick(
            &column,
            reading(2, Parts::Only(Part::Mlp), true),
            Some(3005),
        );
        assert_eq!(left_out.len(), 2);
    }

    #[test]
    fn a_word_has_a_letter_or_a_digit_and_is_no_marker() {
        for (text, expected) in [
            (" Paris", true),
            ("42", true),
            ("\n\n", false),
            ("<|endoftext|>", false),
            ("\u{fffd}", false),
            (")?", false),
            ("ça", true),
        ] {
            assert_eq!(word_like(text), expected, "{text:?}");
        }
    }

    #[test]
    fn the_layers_of_a_token_show_the_strongest_tokens_and_the_one_that_came_next() {
        let entries: Vec<Written> = (0..8)
            .map(|index| written(index, &format!("w{index}"), 8.0 - index as f32))
            .collect();
        let shown = layer_words(&entries, true, 4, Some(6));
        let ids: Vec<u32> = shown.iter().map(|entry| entry.token.id).collect();
        assert_eq!(ids, [0, 1, 2, 3, 6]);
        assert_eq!(layer_words(&entries, true, 4, None).len(), 4);
    }

    #[test]
    fn a_run_follows_the_feed() {
        let mut run = Run::default();
        run.apply(LensEvent::RequestStart {
            request_id: "a".to_string(),
            prompt: Vec::new(),
        });
        for position in 0..3 {
            let column = column(position, 4);
            run.apply(LensEvent::Token {
                request_id: "a".to_string(),
                position,
                phase: if position < 2 {
                    TokenPhase::Prompt
                } else {
                    TokenPhase::Generated
                },
                token: column.token,
                visits: column.visits,
                next: column.next,
            });
        }
        assert!(run.running);
        assert_eq!(run.columns.len(), 3);
        assert_eq!(run.visits(), 4);
        // What came after a token is the next token of the run; at the end, the model's first choice.
        assert_eq!(run.chosen(0).map(|token| token.id), Some(101));
        assert_eq!(run.chosen(2).map(|token| token.id), Some(900));
        assert_eq!(run.text(), " Hello");
        run.apply(LensEvent::RequestEnd {
            request_id: "a".to_string(),
            prompt_tokens: 2,
            generated_tokens: 1,
            prompt_seconds: 0.1,
            generation_seconds: 0.5,
            finish_reason: tl_api::FinishReason::Length,
        });
        assert!(!run.running);
        assert_eq!(run.summary, "1 tokens in 0.50s · 2.0 tokens/s · length");
        // Another request replaces it.
        run.apply(LensEvent::RequestStart {
            request_id: "b".to_string(),
            prompt: Vec::new(),
        });
        assert!(run.columns.is_empty() && run.running);
    }
}
