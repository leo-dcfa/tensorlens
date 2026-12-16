//! A terminal with nothing on the other side: Ghostty's emulator (libghostty-vt) fed the bytes the dashboard
//! writes, and asked what is on its screen.
//!
//! libghostty-vt parses the byte stream and keeps the screen's state; it draws nothing. That is what is
//! wanted here: a test can ask which character and which colours a cell ended up with after the real escape
//! sequences were read by a real terminal's parser, and [`Replay::svg`] turns the same state into a picture
//! for the README.

use anyhow::Context;
use libghostty_vt::screen::CellWide;
use libghostty_vt::style::{RgbColor, StyleColor};
use libghostty_vt::terminal::{Point, PointCoordinate};
use libghostty_vt::{Terminal, TerminalOptions};

use crate::theme;

pub type Rgb = (u8, u8, u8);

/// One cell of the replayed screen. A colour the dashboard did not set is `None`: the terminal's own.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Cell {
    pub text: String,
    pub fg: Option<Rgb>,
    pub bg: Option<Rgb>,
    pub bold: bool,
    /// The right half of a character two cells wide: it has no text of its own.
    pub spacer: bool,
}

pub struct Replay {
    terminal: Terminal<'static, 'static>,
    width: u16,
    height: u16,
}

fn colour(colour: StyleColor) -> Option<Rgb> {
    match colour {
        StyleColor::Rgb(RgbColor { r, g, b }) => Some((r, g, b)),
        // The dashboard writes true colour only; a palette colour would be the terminal's to choose.
        StyleColor::Palette(_) | StyleColor::None => None,
    }
}

impl Replay {
    /// A terminal of `width` by `height` cells with nothing on it.
    pub fn new(width: u16, height: u16) -> anyhow::Result<Self> {
        let terminal = Terminal::new(TerminalOptions {
            cols: width,
            rows: height,
            max_scrollback: 0,
        })
        .context("libghostty-vt could not make a terminal")?;
        Ok(Replay {
            terminal,
            width,
            height,
        })
    }

    /// Give the terminal bytes a program wrote to it.
    pub fn write(&mut self, bytes: &[u8]) {
        self.terminal.vt_write(bytes);
    }

    pub fn size(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    /// Whether a program has taken the alternate screen, as a full-screen program does.
    pub fn alternate(&self) -> anyhow::Result<bool> {
        Ok(self.terminal.active_screen()? == libghostty_vt::screen::Screen::Alternate)
    }

    /// Whether the terminal reports the mouse to the program, as it does while the dashboard has the screen.
    pub fn mouse(&self) -> anyhow::Result<bool> {
        Ok(self.terminal.is_mouse_tracking()?)
    }

    /// Where the cursor is, if it is shown.
    pub fn cursor(&self) -> anyhow::Result<Option<(u16, u16)>> {
        if !self.terminal.is_cursor_visible()? {
            return Ok(None);
        }
        Ok(Some((self.terminal.cursor_x()?, self.terminal.cursor_y()?)))
    }

    pub fn cell(&self, x: u16, y: u16) -> anyhow::Result<Cell> {
        let at = self
            .terminal
            .grid_ref(Point::Active(PointCoordinate { x, y: y as u32 }))?;
        let wide = at.cell()?.wide()?;
        if matches!(wide, CellWide::SpacerTail | CellWide::SpacerHead) {
            return Ok(Cell {
                spacer: true,
                ..Cell::default()
            });
        }
        let mut chars = ['\0'; 16];
        let count = at.graphemes(&mut chars).unwrap_or(0);
        let style = at.style()?;
        let (mut fg, mut bg) = (colour(style.fg_color), colour(style.bg_color));
        if style.inverse {
            std::mem::swap(&mut fg, &mut bg);
        }
        Ok(Cell {
            text: chars[..count].iter().collect(),
            fg,
            bg,
            bold: style.bold,
            spacer: false,
        })
    }

    /// Every cell, row by row.
    pub fn cells(&self) -> anyhow::Result<Vec<Vec<Cell>>> {
        (0..self.height)
            .map(|y| (0..self.width).map(|x| self.cell(x, y)).collect())
            .collect()
    }

    /// The screen as text, one line per row, without the spaces at the end of a row.
    pub fn text(&self) -> anyhow::Result<String> {
        let mut out = String::new();
        for row in self.cells()? {
            let mut line = String::new();
            for cell in row {
                match (cell.spacer, cell.text.is_empty()) {
                    (true, _) => {}
                    (false, true) => line.push(' '),
                    (false, false) => line.push_str(&cell.text),
                }
            }
            out.push_str(line.trim_end());
            out.push('\n');
        }
        Ok(out)
    }

    /// The screen as an SVG picture: every cell where the terminal has it, in the colours it has.
    pub fn svg(&self) -> anyhow::Result<String> {
        const CELL_WIDTH: f32 = 8.4;
        const CELL_HEIGHT: f32 = 18.0;
        const FONT_SIZE: f32 = 14.0;
        const MARGIN: f32 = 12.0;
        let hex = |(r, g, b): Rgb| format!("#{r:02x}{g:02x}{b:02x}");
        let ground = theme::GROUND;
        let text_colour = (0xe6, 0xed, 0xf5);
        let width = self.width as f32 * CELL_WIDTH + 2.0 * MARGIN;
        let height = self.height as f32 * CELL_HEIGHT + 2.0 * MARGIN;
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width:.1} {height:.1}\" \
             width=\"{width:.0}\" height=\"{height:.0}\" font-family=\"ui-monospace, 'SF Mono', Menlo, \
             'DejaVu Sans Mono', Consolas, monospace\" font-size=\"{FONT_SIZE}\">\n\
             <rect width=\"100%\" height=\"100%\" rx=\"8\" fill=\"{}\"/>\n",
            hex(ground)
        );
        let cells = self.cells()?;
        // Backgrounds first, as runs of one colour, so that no text is painted over.
        for (y, row) in cells.iter().enumerate() {
            let mut x = 0;
            while x < row.len() {
                let Some(bg) = row[x].bg.filter(|bg| *bg != ground) else {
                    x += 1;
                    continue;
                };
                let start = x;
                while x < row.len() && row[x].bg == Some(bg) {
                    x += 1;
                }
                svg.push_str(&format!(
                    "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{CELL_HEIGHT}\" fill=\"{}\"/>\n",
                    MARGIN + start as f32 * CELL_WIDTH,
                    MARGIN + y as f32 * CELL_HEIGHT,
                    (x - start) as f32 * CELL_WIDTH + 0.3,
                    hex(bg)
                ));
            }
        }
        // Then the text, one element per cell with something in it: a font's own advance never moves a
        // character out of its cell.
        for (y, row) in cells.iter().enumerate() {
            for (x, cell) in row.iter().enumerate() {
                if cell.spacer || cell.text.trim().is_empty() {
                    continue;
                }
                let escaped = cell
                    .text
                    .replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('>', "&gt;");
                svg.push_str(&format!(
                    "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"{}\"{}>{escaped}</text>\n",
                    MARGIN + x as f32 * CELL_WIDTH,
                    MARGIN + y as f32 * CELL_HEIGHT + FONT_SIZE - 1.0,
                    hex(cell.fg.unwrap_or(text_colour)),
                    if cell.bold {
                        " font-weight=\"bold\""
                    } else {
                        ""
                    }
                ));
            }
        }
        svg.push_str("</svg>\n");
        Ok(svg)
    }
}
