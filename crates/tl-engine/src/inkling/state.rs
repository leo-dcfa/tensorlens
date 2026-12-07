//! Everything a running model keeps between calls: one set of state per layer visit, and the number of
//! tokens read so far.

use crate::inkling::attention::KvState;
use crate::inkling::config::TextConfig;
use crate::inkling::sconv::ConvState;

/// The state one layer visit owns: its key/value cache and its four convolution tails.
#[derive(Debug, Clone)]
pub struct VisitState {
    /// Keys and values of every token this visit has read.
    pub kv: KvState,
    /// Convolution tails, in the order key, value, attention output, expert output.
    pub conv: [ConvState; 4],
}

impl VisitState {
    /// Fresh state for one visit of a model described by `cfg`.
    pub fn new(cfg: &TextConfig) -> Self {
        let taps = cfg.sconv_kernel_size;
        let kv_width = cfg.kv_width();
        Self {
            kv: KvState::new(cfg.num_key_value_heads, cfg.head_dim),
            conv: [
                ConvState::new(taps, kv_width),
                ConvState::new(taps, kv_width),
                ConvState::new(taps, cfg.hidden_size),
                ConvState::new(taps, cfg.hidden_size),
            ],
        }
    }

    /// Forget every token.
    pub fn clear(&mut self) {
        self.kv.clear();
        for conv in &mut self.conv {
            conv.tail.fill(0.0);
        }
    }
}

/// The state of a whole model: one [`VisitState`] per visit, plus how many tokens were read.
#[derive(Debug, Clone)]
pub struct RunState {
    /// One entry per visit, in execution order.
    pub visits: Vec<VisitState>,
    /// Number of tokens every visit has read.
    pub len: usize,
}

impl RunState {
    /// Fresh state for a model with `visits` visits.
    pub fn new(cfg: &TextConfig, visits: usize) -> Self {
        Self {
            visits: (0..visits).map(|_| VisitState::new(cfg)).collect(),
            len: 0,
        }
    }

    /// Forget the whole sequence.
    pub fn clear(&mut self) {
        for visit in &mut self.visits {
            visit.clear();
        }
        self.len = 0;
    }
}
