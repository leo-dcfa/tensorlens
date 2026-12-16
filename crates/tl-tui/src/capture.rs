//! The dashboard drawn into memory: the bytes it would write to a terminal, with no terminal there.
//!
//! The tests and the `screenshot` example feed these bytes to Ghostty's emulator (the `ghostty` feature), so
//! what is checked is what a terminal receives, escape sequences and all, not only the cells ratatui holds.

use std::cell::RefCell;
use std::io::{self, Write};
use std::rc::Rc;

use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
};
use ratatui::crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::crossterm::{cursor, execute};
use ratatui::layout::Rect;
use ratatui::{Terminal, TerminalOptions, Viewport};

use crate::app::App;
use crate::ui;

/// What the dashboard writes when it takes the screen: the alternate screen, so that the terminal's own
/// contents come back when it leaves, pastes marked as pastes, and the mouse reported to the dashboard.
pub fn enter(out: &mut impl Write) -> io::Result<()> {
    execute!(
        out,
        EnterAlternateScreen,
        EnableBracketedPaste,
        EnableMouseCapture
    )
}

/// What the dashboard writes when it gives the screen back.
pub fn leave(out: &mut impl Write) -> io::Result<()> {
    execute!(
        out,
        DisableMouseCapture,
        DisableBracketedPaste,
        LeaveAlternateScreen,
        cursor::Show
    )
}

#[derive(Clone, Default)]
struct Bytes(Rc<RefCell<Vec<u8>>>);

impl Write for Bytes {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A screen of a fixed size that keeps what is written to it.
pub struct Capture {
    terminal: Terminal<CrosstermBackend<Bytes>>,
    bytes: Bytes,
}

impl Capture {
    /// A screen of `width` by `height` cells that the dashboard has just taken.
    pub fn new(width: u16, height: u16) -> io::Result<Self> {
        let mut bytes = Bytes::default();
        enter(&mut bytes)?;
        let terminal = Terminal::with_options(
            CrosstermBackend::new(bytes.clone()),
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, width, height)),
            },
        )?;
        Ok(Capture { terminal, bytes })
    }

    /// Draw the dashboard as it is now. Like a terminal's own redraw, only what changed is written.
    pub fn frame(&mut self, app: &App) -> io::Result<()> {
        self.terminal.draw(|frame| ui::draw(frame, app))?;
        Ok(())
    }

    /// Give the screen back, as quitting does.
    pub fn leave(&mut self) -> io::Result<()> {
        leave(&mut self.bytes)
    }

    /// The bytes written since the last call.
    pub fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut *self.bytes.0.borrow_mut())
    }
}
