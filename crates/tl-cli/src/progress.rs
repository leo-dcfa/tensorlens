//! A line on the terminal that keeps moving while something long runs (fetching a model, checking it,
//! loading it), so a wait never looks like a hang. On a terminal it is a spinner redrawn in place ten
//! times a second; anywhere else (a log file, a pipe) it is a plain line every ten seconds.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
const PLAIN_EVERY: Duration = Duration::from_secs(10);

/// A status line that keeps moving until it is dropped. `status` is asked for the text on every redraw,
/// with the time since the start.
pub struct Activity {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Activity {
    pub fn start<F>(status: F) -> Self
    where
        F: Fn(Duration) -> String + Send + 'static,
    {
        let live = std::io::stderr().is_terminal()
            && std::env::var_os("TERM").is_none_or(|term| term != "dumb");
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            let started = Instant::now();
            let width = terminal_width();
            let mut frame = 0;
            let mut printed = Instant::now();
            if !live {
                eprintln!("  {}", status(Duration::ZERO));
            }
            while !flag.load(Ordering::Relaxed) {
                if live {
                    let line = fit(&status(started.elapsed()), width.saturating_sub(5));
                    let mut err = std::io::stderr().lock();
                    let _ = write!(err, "\r\x1b[2K  {} {line}", FRAMES[frame % FRAMES.len()]);
                    let _ = err.flush();
                    frame += 1;
                } else if printed.elapsed() >= PLAIN_EVERY {
                    eprintln!("  {}", status(started.elapsed()));
                    printed = Instant::now();
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if live {
                let mut err = std::io::stderr().lock();
                let _ = write!(err, "\r\x1b[2K");
                let _ = err.flush();
            }
        });
        Activity {
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The terminal's width from `COLUMNS`, or a width every terminal has. A line longer than the terminal wraps,
/// and a wrapped line cannot be redrawn in place.
fn terminal_width() -> usize {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|columns| columns.parse().ok())
        .filter(|&columns: &usize| columns >= 20)
        .unwrap_or(80)
}

/// `text` cut to `width` characters, with an ellipsis where it was cut.
pub fn fit(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_string();
    }
    let mut out: String = text.chars().take(width.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// 2_930_002_184 -> "2.93 GB", 168_000_000 -> "168 MB".
pub fn size(bytes: u64) -> String {
    let value = bytes as f64;
    let (scaled, unit) = if value >= 1e9 {
        (value / 1e9, "GB")
    } else if value >= 1e6 {
        (value / 1e6, "MB")
    } else if value >= 1e3 {
        (value / 1e3, "kB")
    } else {
        return format!("{bytes} B");
    };
    if scaled >= 100.0 {
        format!("{scaled:.0} {unit}")
    } else if scaled >= 10.0 {
        format!("{scaled:.1} {unit}")
    } else {
        format!("{scaled:.2} {unit}")
    }
}

/// A bar `width` cells wide, filled to `fraction`.
pub fn bar(fraction: f64, width: usize) -> String {
    let filled = ((fraction.clamp(0.0, 1.0)) * width as f64).round() as usize;
    let mut out = "█".repeat(filled);
    out.push_str(&"░".repeat(width - filled));
    out
}

/// 75 s -> "1 min 15 s".
pub fn duration(seconds: f64) -> String {
    let seconds = seconds.max(0.0).round() as u64;
    if seconds < 60 {
        format!("{seconds} s")
    } else if seconds < 3600 {
        format!("{} min {} s", seconds / 60, seconds % 60)
    } else {
        format!("{} h {} min", seconds / 3600, (seconds % 3600) / 60)
    }
}

/// What a transfer or a read through a file says while it runs: how far, how fast, how long still.
pub fn transfer(done: u64, total: u64, elapsed: Duration) -> String {
    let fraction = if total > 0 {
        done as f64 / total as f64
    } else {
        0.0
    };
    let seconds = elapsed.as_secs_f64();
    let mut line = format!(
        "{} of {}  {:>3.0}%  {}",
        size(done),
        size(total),
        fraction * 100.0,
        bar(fraction, 20)
    );
    if done > 0 && seconds >= 1.0 {
        let rate = done as f64 / seconds;
        line.push_str(&format!("  {}/s", size(rate as u64)));
        if done < total {
            line.push_str(&format!(
                "  {} left",
                duration((total - done) as f64 / rate)
            ));
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_read_like_a_person_writes_them() {
        assert_eq!(size(512), "512 B");
        assert_eq!(size(2_930_002_184), "2.93 GB");
        assert_eq!(size(168_000_000), "168 MB");
        assert_eq!(size(38_400_000), "38.4 MB");
    }

    #[test]
    fn a_bar_is_as_wide_as_asked_whatever_the_fraction() {
        assert_eq!(bar(0.0, 10), "░░░░░░░░░░");
        assert_eq!(bar(0.5, 10), "█████░░░░░");
        assert_eq!(bar(1.7, 10), "██████████");
        assert_eq!(bar(-1.0, 4).chars().count(), 4);
    }

    #[test]
    fn a_long_line_is_cut_to_fit() {
        assert_eq!(fit("short", 10), "short");
        assert_eq!(fit("a line that is too long", 10), "a line th…");
        assert_eq!(fit("a line that is too long", 10).chars().count(), 10);
    }

    #[test]
    fn a_transfer_says_how_far_how_fast_and_how_long() {
        let line = transfer(1_000_000_000, 3_000_000_000, Duration::from_secs(20));
        assert!(line.starts_with("1.00 GB of 3.00 GB   33%"), "{line}");
        assert!(line.contains("50.0 MB/s"), "{line}");
        assert!(line.contains("40 s left"), "{line}");
        // Nothing yet: no speed to give, and no division by zero.
        let start = transfer(0, 3_000_000_000, Duration::ZERO);
        assert!(start.starts_with("0 B of 3.00 GB    0%"), "{start}");
        assert!(!start.contains("/s"), "{start}");
    }

    #[test]
    fn durations_round_to_what_matters() {
        assert_eq!(duration(4.4), "4 s");
        assert_eq!(duration(75.0), "1 min 15 s");
        assert_eq!(duration(3_725.0), "1 h 2 min");
    }

    #[test]
    fn an_activity_stops_when_dropped() {
        let activity =
            Activity::start(|elapsed| format!("waiting {}", duration(elapsed.as_secs_f64())));
        std::thread::sleep(Duration::from_millis(150));
        drop(activity);
    }
}
