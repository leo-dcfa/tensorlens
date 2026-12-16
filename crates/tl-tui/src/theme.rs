//! The colours of the terminal dashboard: the same ones as the web dashboard, so that blue is attention and
//! violet the MLP in both.

use ratatui::style::{Color, Modifier, Style};

pub const TEXT: Color = Color::Rgb(0xe6, 0xed, 0xf5);
pub const MUTED: Color = Color::Rgb(0x85, 0x92, 0xa8);
pub const DIM: Color = Color::Rgb(0x4a, 0x56, 0x69);
pub const LINE: Color = Color::Rgb(0x26, 0x30, 0x3d);
pub const TEAL: Color = Color::Rgb(0x5e, 0xea, 0xd4);
pub const SKY: Color = Color::Rgb(0x6f, 0xb8, 0xff);
pub const VIOLET: Color = Color::Rgb(0xa8, 0x86, 0xff);
pub const GOLD: Color = Color::Rgb(0xff, 0xbe, 0x6f);
pub const PINK: Color = Color::Rgb(0xf4, 0x72, 0xb6);
pub const RED: Color = Color::Rgb(0xff, 0x7b, 0x7b);
/// The ground a heat cell fades to: a cell with nothing in it.
pub const GROUND: (u8, u8, u8) = (0x0d, 0x14, 0x20);
/// What the dashboard is drawn on.
pub const BACKGROUND: Color = Color::Rgb(GROUND.0, GROUND.1, GROUND.2);
/// The row or line the cursor is on.
pub const CURSOR_BG: Color = Color::Rgb(0x12, 0x2a, 0x33);

pub fn text() -> Style {
    Style::default().fg(TEXT)
}

pub fn muted() -> Style {
    Style::default().fg(MUTED)
}

pub fn dim() -> Style {
    Style::default().fg(DIM)
}

pub fn accent() -> Style {
    Style::default().fg(TEAL)
}

pub fn bold() -> Style {
    Style::default().fg(TEXT).add_modifier(Modifier::BOLD)
}

fn parts(colour: Color) -> (u8, u8, u8) {
    match colour {
        Color::Rgb(r, g, b) => (r, g, b),
        _ => (0xff, 0xff, 0xff),
    }
}

/// `colour` at `amount` of its strength (0 to 1) over the ground: the colour of a heat cell.
pub fn heat(colour: Color, amount: f32) -> Color {
    let amount = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (r, g, b) = parts(colour);
    let mix = |from: u8, to: u8| (from as f32 + (to as f32 - from as f32) * amount).round() as u8;
    Color::Rgb(mix(GROUND.0, r), mix(GROUND.1, g), mix(GROUND.2, b))
}

/// A value that can be negative: teal above zero, pink below, by how far it is from zero (-1 to 1).
pub fn signed(value: f32) -> Color {
    if value >= 0.0 {
        heat(TEAL, value)
    } else {
        heat(PINK, -value)
    }
}

/// A token as it is shown: a space is a middle dot and a line break an arrow, so that " Paris" and "Paris"
/// are told apart and a token never breaks a line. The web dashboard shows them the same way.
pub fn token_text(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            ' ' => '·',
            '\n' | '\r' | '\t' => '↵',
            c if c.is_control() => '�',
            c => c,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_heat_cell_runs_from_the_ground_to_the_colour() {
        assert_eq!(heat(SKY, 0.0), Color::Rgb(GROUND.0, GROUND.1, GROUND.2));
        assert_eq!(heat(SKY, 1.0), SKY);
        assert_eq!(heat(SKY, 7.0), SKY);
        assert_eq!(
            heat(SKY, f32::NAN),
            Color::Rgb(GROUND.0, GROUND.1, GROUND.2)
        );
    }

    #[test]
    fn a_token_never_breaks_a_line() {
        assert_eq!(token_text(" Paris"), "·Paris");
        assert_eq!(token_text("\n\n"), "↵↵");
        assert_eq!(token_text("a\u{7}b"), "a�b");
    }
}
