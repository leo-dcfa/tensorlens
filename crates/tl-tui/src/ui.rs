//! Drawing the dashboard: one frame from the app's state, and nothing else. No key is handled here and no
//! request is sent, so any state can be drawn into any backend: a real terminal, a test's buffer, or bytes
//! replayed through another terminal's emulator.
//!
//! As it draws, a frame tells the app where everything that can be clicked is ([`App::mark`]): what the
//! mouse does is in [`crate::app`], where it does it is known only here.

use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{KeyCode, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};
use ratatui::Frame;
use tl_api::{Candidate, PatchSite, TokenPhase, VisitTrace, Written};
use unicode_width::UnicodeWidthChar;

use crate::app::{describe, App, Focus, Hit, Input, Metric, PatchForm, View};
use crate::run::{layer_words, pick, Column, Part, Word};
use crate::theme::{self, token_text};

/// Tokens of one write shown per layer in the layers of a token, before the token that came next.
const LAYER_WORDS: usize = 4;
pub const MIN_WIDTH: u16 = 60;
pub const MIN_HEIGHT: u16 = 16;

// ---- Text that fits ----------------------------------------------------------------------------------

fn char_width(c: char) -> usize {
    c.width().unwrap_or(0)
}

fn text_width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

/// `text` cut to `width` cells, with an ellipsis when something was cut.
fn fit(text: &str, width: usize) -> String {
    if text_width(text) <= width {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        if used + char_width(c) + 1 > width {
            break;
        }
        used += char_width(c);
        out.push(c);
    }
    if width > 0 {
        out.push('…');
    }
    out
}

/// `text` in exactly `width` cells: cut or padded on the right.
fn padded(text: &str, width: usize) -> String {
    let mut out = fit(text, width);
    let used = text_width(&out);
    out.extend(std::iter::repeat_n(' ', width.saturating_sub(used)));
    out
}

/// A number as subscript digits: the layer a word was written at.
fn subscript(number: usize) -> String {
    number
        .to_string()
        .chars()
        .map(|digit| char::from_u32('₀' as u32 + digit.to_digit(10).unwrap_or(0)).unwrap_or(digit))
        .collect()
}

/// A bar `width` cells long, filled to `fraction` of it in eighths of a cell.
fn bar(fraction: f32, width: usize) -> String {
    const PARTS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let fraction = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let eighths = (fraction * width as f32 * 8.0).round() as usize;
    let mut out: String = std::iter::repeat_n('█', eighths / 8).collect();
    if eighths / 8 < width {
        out.push(PARTS[eighths % 8]);
    }
    padded(&out, width)
}

/// The last `lines` lines of `text` wrapped at `width` cells. A line break is shown as a mark and breaks
/// nothing: a model that answers with blank lines would otherwise fill the box with them.
fn wrap_tail(text: &str, width: usize, lines: usize) -> Vec<String> {
    let mut wrapped = vec![String::new()];
    let mut used = 0;
    for c in text.chars() {
        let c = match c {
            '\n' => '↵',
            c if c.is_control() => ' ',
            c => c,
        };
        if used + char_width(c) > width {
            wrapped.push(String::new());
            used = 0;
        }
        used += char_width(c);
        wrapped.last_mut().expect("never empty").push(c);
    }
    let skip = wrapped.len().saturating_sub(lines);
    if skip > 0 {
        let first = &mut wrapped[skip];
        let kept: String = first.chars().skip(1).collect();
        *first = format!("…{kept}");
    }
    wrapped.split_off(skip)
}

/// The part of a typed line that fits in `width` cells with the caret in view, and the caret's cell.
fn input_view(input: &Input, width: usize) -> (String, u16) {
    let chars: Vec<char> = input
        .text
        .chars()
        .map(|c| match c {
            '\n' | '\r' | '\t' => '↵',
            c if c.is_control() => '�',
            c => c,
        })
        .collect();
    let caret = input.caret.min(chars.len());
    let cells = |from: usize, to: usize| {
        chars[from..to]
            .iter()
            .map(|c| char_width(*c))
            .sum::<usize>()
    };
    let mut start = 0;
    while cells(start, caret) + 1 > width && start < caret {
        start += 1;
    }
    let mut shown = String::new();
    let mut used = 0;
    for c in &chars[start..] {
        if used + char_width(*c) > width {
            break;
        }
        used += char_width(*c);
        shown.push(*c);
    }
    (shown, cells(start, caret) as u16)
}

fn percent(prob: f32) -> String {
    let percent = prob * 100.0;
    if percent >= 99.5 {
        "100%".to_string()
    } else if percent >= 10.0 {
        format!("{percent:>3.0}%")
    } else {
        format!("{percent:>3.1}%")
    }
}

// ---- Pieces every view uses --------------------------------------------------------------------------

fn panel(title: impl Into<String>) -> Block<'static> {
    Block::bordered()
        .border_style(Style::default().fg(theme::LINE))
        .title(Span::styled(title.into(), theme::muted()))
}

fn message(frame: &mut Frame, area: Rect, lines: Vec<Line<'static>>) {
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), area);
}

/// Text put on the screen at a place inside an area, cut at the area's edge.
struct Pen<'a> {
    buffer: &'a mut Buffer,
    area: Rect,
}

impl Pen<'_> {
    fn put(&mut self, x: usize, y: usize, text: &str, style: Style) {
        if x >= self.area.width as usize || y >= self.area.height as usize {
            return;
        }
        self.buffer.set_stringn(
            self.area.x + x as u16,
            self.area.y + y as u16,
            text,
            self.area.width as usize - x,
            style,
        );
    }
}

/// Say that `width` cells from `x` on row `y` of `area` are `hit`, as far as they lie inside the area.
fn mark(app: &App, area: Rect, x: usize, y: usize, width: usize, hit: Hit) {
    if x >= area.width as usize || y >= area.height as usize {
        return;
    }
    app.mark(
        Rect {
            x: area.x + x as u16,
            y: area.y + y as u16,
            width: width.min(area.width as usize - x) as u16,
            height: 1,
        },
        hit,
    );
}

/// A key of the views, as a click presses it.
fn view_key(key: char) -> Hit {
    Hit::ViewKey(KeyCode::Char(key))
}

/// A line made of pieces, some of which are pressed by a click.
#[derive(Default)]
struct Pieces {
    spans: Vec<Span<'static>>,
    buttons: Vec<(usize, usize, Hit)>,
    width: usize,
}

impl Pieces {
    fn text(mut self, text: impl Into<String>, style: Style) -> Self {
        let text = text.into();
        self.width += text_width(&text);
        self.spans.push(Span::styled(text, style));
        self
    }

    fn button(mut self, text: impl Into<String>, style: Style, hit: Hit) -> Self {
        let text = text.into();
        self.buttons.push((self.width, text_width(&text), hit));
        self.text(text, style)
    }

    fn line(&self) -> Line<'static> {
        Line::from(self.spans.clone())
    }

    /// Mark the buttons of the line, drawn from `x` on row `y` of `area`.
    fn mark(&self, app: &App, area: Rect, x: usize, y: usize) {
        for (at, width, hit) in &self.buttons {
            mark(app, area, x + at, y, *width, *hit);
        }
    }
}

/// The first of `shown` rows out of `total` that keeps row `cursor` on screen.
fn first_shown(cursor: usize, shown: usize, total: usize) -> usize {
    if shown == 0 || total <= shown {
        0
    } else {
        (cursor + 1).saturating_sub(shown).min(total - shown)
    }
}

/// Dark text on a bright cell, light text on a dim one.
fn ink(on: Color) -> Color {
    match on {
        Color::Rgb(r, g, b) if (r as u32 * 3 + g as u32 * 6 + b as u32) > 1300 => theme::BACKGROUND,
        _ => theme::TEXT,
    }
}

fn token_style(column: &Column, cursor: bool) -> Style {
    if cursor {
        Style::default()
            .fg(theme::TEAL)
            .bg(theme::CURSOR_BG)
            .add_modifier(Modifier::BOLD)
    } else if column.phase == TokenPhase::Generated {
        theme::text()
    } else {
        theme::muted()
    }
}

/// A token among others on a line: as it is shown, and never long enough to push the others off.
fn chip(text: &str) -> String {
    fit(&token_text(text), 14)
}

/// The width of the token column of a table of the run's tokens.
fn token_column(columns: &[Column]) -> usize {
    columns
        .iter()
        .map(|column| text_width(&token_text(&column.token.text)))
        .max()
        .unwrap_or(0)
        .clamp(5, 12)
}

fn token_label(column: &Column, width: usize) -> String {
    format!(
        "{:>3} {} ",
        column.position,
        padded(&token_text(&column.token.text), width)
    )
}

// ---- The frame ---------------------------------------------------------------------------------------

pub fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    app.unmark();
    frame.render_widget(
        Block::new().style(Style::default().bg(theme::BACKGROUND).fg(theme::TEXT)),
        area,
    );
    if area.width < MIN_WIDTH || area.height < MIN_HEIGHT {
        message(
            frame,
            area,
            vec![Line::from(format!(
                "TensorLens needs {MIN_WIDTH} columns and {MIN_HEIGHT} rows: this terminal has {} by {}.",
                area.width, area.height
            ))],
        );
        return;
    }
    let [header, prompt, answer, tabs, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(3),
        Constraint::Length(4),
        Constraint::Length(1),
        Constraint::Min(6),
        Constraint::Length(1),
    ])
    .areas(area);
    draw_header(frame, app, header);
    draw_prompt(frame, app, prompt);
    draw_answer(frame, app, answer);
    draw_tabs(frame, app, tabs);
    match app.view {
        View::Flow => draw_flow(frame, app, body),
        View::Subtitles => draw_subtitles(frame, app, body),
        View::Attention => draw_attention(frame, app, body),
        View::Attribution => draw_attribution(frame, app, body),
        View::Patching => draw_patching(frame, app, body),
        View::Changes => draw_changes(frame, app, body),
    }
    draw_footer(frame, app, footer);
    if app.models.is_some() {
        draw_models(frame, app, area);
    }
    if app.help {
        draw_help(frame, app, area);
    }
}

fn draw_header(frame: &mut Frame, app: &App, area: Rect) {
    let info = &app.info;
    let right = match (&app.options.address, &app.options.note) {
        (Some(address), _) => format!("  web dashboard and API on {address} "),
        (None, Some(note)) => format!("  {note} "),
        (None, None) => "  not served over HTTP ".to_string(),
    };
    let [left, side] = Layout::horizontal([
        Constraint::Min(0),
        Constraint::Length(text_width(&right) as u16),
    ])
    .areas(area);
    let line = Line::from(vec![
        Span::styled(" TensorLens ", theme::accent().add_modifier(Modifier::BOLD)),
        Span::styled(info.name.clone(), theme::bold()),
        Span::styled(
            format!(
                " · {} · {} layers · {} heads · width {}",
                info.backend, info.num_layers, info.attention_heads, info.hidden_size
            ),
            theme::muted(),
        ),
    ]);
    frame.render_widget(Paragraph::new(line), left);
    mark(app, left, 12, 0, text_width(&info.name), view_key('o'));
    frame.render_widget(Paragraph::new(Span::styled(right, theme::dim())), side);
}

fn draw_prompt(frame: &mut Frame, app: &App, area: Rect) {
    let focused = app.focus == Focus::Prompt;
    // The number of tokens: ‹ and › step it, and a click on it takes the keyboard there to type it.
    let typing = app.focus == Focus::Tokens;
    let settings = Pieces::default()
        .button(" ‹", theme::muted(), view_key('['))
        .button(" up to ", theme::dim(), Hit::Tokens);
    let number_at = settings.width;
    let settings = if typing {
        settings.button(
            padded(&app.typed_tokens, 4),
            theme::accent().add_modifier(Modifier::UNDERLINED),
            Hit::Tokens,
        )
    } else {
        settings.button(app.max_tokens.to_string(), theme::text(), Hit::Tokens)
    };
    let mut settings = settings
        .button(" tokens ", theme::dim(), Hit::Tokens)
        .button("› ", theme::muted(), view_key(']'));
    if app.has_writes() {
        let lens = if app.writes {
            "write lens on"
        } else {
            "write lens off"
        };
        settings = settings
            .text("· ", theme::dim())
            .button(lens, theme::dim(), view_key('w'))
            .text(" ", theme::dim());
    }
    if app.chat {
        settings = settings
            .text("· ", theme::dim())
            .button("as a chat message", theme::dim(), view_key('t'))
            .text(" ", theme::dim());
    }
    let block = Block::bordered()
        .border_style(if focused {
            theme::accent()
        } else {
            Style::default().fg(theme::LINE)
        })
        .title(Span::styled(
            " Prompt ",
            if focused {
                theme::accent()
            } else {
                theme::muted()
            },
        ))
        .title_bottom(settings.line().right_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);
    app.mark(area, Hit::Prompt);
    // The settings end at the corner of the box.
    if let Some(x) = (area.width as usize).checked_sub(1 + settings.width) {
        settings.mark(app, area, x, area.height as usize - 1);
        if typing && app.models.is_none() && !app.help {
            let caret = x + number_at + app.typed_tokens.len();
            frame.set_cursor_position((area.x + caret as u16, area.bottom() - 1));
        }
    }
    let room = Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    };
    if app.prompt.text.is_empty() {
        frame.render_widget(
            Paragraph::new(Span::styled("type a prompt, then Enter", theme::dim())),
            room,
        );
    }
    let (shown, caret) = input_view(&app.prompt, room.width as usize);
    frame.render_widget(Paragraph::new(Span::styled(shown, theme::text())), room);
    if focused && app.models.is_none() && !app.help {
        frame.set_cursor_position((room.x + caret, room.y));
    }
}

fn draw_answer(frame: &mut Frame, app: &App, area: Rect) {
    let state = if app.run.running || app.generating() {
        Span::styled(" generating… ", theme::accent())
    } else {
        Span::styled(
            if app.run.summary.is_empty() {
                String::new()
            } else {
                format!(" {} ", app.run.summary)
            },
            theme::dim(),
        )
    };
    let block = panel(" Answer ").title_top(Line::from(state).right_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let room = Rect {
        x: inner.x + 1,
        width: inner.width.saturating_sub(2),
        ..inner
    };
    let text = app.generated();
    let lines: Vec<Line> = wrap_tail(&text, room.width as usize, room.height as usize)
        .into_iter()
        .map(|line| Line::from(Span::styled(line, theme::text())))
        .collect();
    frame.render_widget(Paragraph::new(lines), room);
}

fn draw_tabs(frame: &mut Frame, app: &App, area: Rect) {
    let mut tabs = Pieces::default().text(" ", Style::default());
    for (index, view) in View::ALL.iter().enumerate() {
        let label = format!(" {} {} ", index + 1, view.name());
        let style = if *view == app.view {
            Style::default()
                .fg(theme::BACKGROUND)
                .bg(theme::TEAL)
                .add_modifier(Modifier::BOLD)
        } else {
            theme::muted()
        };
        tabs = tabs
            .button(label, style, Hit::View(*view))
            .text(" ", Style::default());
    }
    frame.render_widget(Paragraph::new(tabs.line()), area);
    tabs.mark(app, area, 0, 0);
}

fn draw_footer(frame: &mut Frame, app: &App, area: Rect) {
    if let Some(error) = &app.error {
        let line = Line::from(Span::styled(
            format!(" {error}"),
            Style::default().fg(theme::RED),
        ));
        frame.render_widget(Paragraph::new(line), area);
        return;
    }
    // Every key named here is pressed by a click on its name.
    let dim = theme::dim();
    let key = |code: KeyCode| Hit::Key(code, KeyModifiers::NONE);
    let named = |pieces: Pieces, names: &[(&str, KeyCode)]| {
        names.iter().fold(pieces, |pieces, (name, code)| {
            pieces.button(*name, dim, key(*code)).text(" · ", dim)
        })
    };
    let arrows = |pieces: Pieces, first: (&str, KeyCode), second: (&str, KeyCode), what: &str| {
        pieces
            .button(first.0, dim, key(first.1))
            .button(second.0, dim, key(second.1))
            .text(format!(" {what} · "), dim)
    };
    let mut keys = Pieces::default().text(" ", dim);
    keys = match app.focus {
        Focus::Prompt => {
            let keys = named(
                keys,
                &[
                    ("Enter generate", KeyCode::Enter),
                    ("Esc move around the view", KeyCode::Esc),
                    ("Tab next view", KeyCode::Tab),
                ],
            );
            arrows(keys, ("↑", KeyCode::Up), ("↓", KeyCode::Down), "token")
                .button(
                    "ctrl+n how many tokens",
                    dim,
                    Hit::Key(KeyCode::Char('n'), KeyModifiers::CONTROL),
                )
                .text(" · ", dim)
                .button(
                    "ctrl+c quit",
                    dim,
                    Hit::Key(KeyCode::Char('c'), KeyModifiers::CONTROL),
                )
        }
        Focus::Tokens => named(
            keys.text("how many tokens to generate: type a number · ", dim),
            &[("Enter keep it", KeyCode::Enter)],
        )
        .button(
            format!("Esc stay at {}", app.max_tokens),
            dim,
            key(KeyCode::Esc),
        ),
        Focus::Field => {
            let keys = named(keys, &[("Enter sweep", KeyCode::Enter)]);
            arrows(keys, ("↑", KeyCode::Up), ("↓", KeyCode::Down), "field").button(
                "Esc done",
                dim,
                key(KeyCode::Esc),
            )
        }
        Focus::View => {
            let own: &[(&str, KeyCode)] = match app.view {
                View::Flow => &[
                    ("m colour", KeyCode::Char('m')),
                    ("z attention off", KeyCode::Char('z')),
                    ("Z MLP off", KeyCode::Char('Z')),
                ],
                View::Subtitles => &[
                    ("p sublayer", KeyCode::Char('p')),
                    ("a every token", KeyCode::Char('a')),
                    ("- fewer words", KeyCode::Char('-')),
                    ("+ more", KeyCode::Char('+')),
                ],
                View::Attention => &[
                    (", head before", KeyCode::Char(',')),
                    (". after", KeyCode::Char('.')),
                    ("x switch the head off", KeyCode::Char('x')),
                ],
                View::Attribution => &[
                    (", head before", KeyCode::Char(',')),
                    (". after", KeyCode::Char('.')),
                    ("x switch the head off", KeyCode::Char('x')),
                    ("r again", KeyCode::Char('r')),
                ],
                View::Patching => &[
                    ("e fill in", KeyCode::Char('e')),
                    ("Enter sweep", KeyCode::Enter),
                    ("s site", KeyCode::Char('s')),
                    ("m method", KeyCode::Char('m')),
                ],
                View::Changes => &[
                    ("d remove", KeyCode::Char('d')),
                    ("c remove all", KeyCode::Char('c')),
                ],
            };
            let keys = named(keys, own);
            let keys = arrows(keys, ("↑", KeyCode::Up), ("↓", KeyCode::Down), "token");
            let keys = arrows(keys, ("←", KeyCode::Left), ("→", KeyCode::Right), "layer");
            named(
                keys,
                &[
                    ("i prompt", KeyCode::Char('i')),
                    ("n tokens", KeyCode::Char('n')),
                    ("o model", KeyCode::Char('o')),
                    ("? keys", KeyCode::Char('?')),
                ],
            )
            .button("q quit", dim, key(KeyCode::Char('q')))
        }
    };
    frame.render_widget(Paragraph::new(keys.line()), area);
    keys.mark(app, area, 0, 0);
    // What the last key or click did is said at the right end, over the keys there, so the keys of the
    // view stay where they are from one click to the next.
    if !app.status.is_empty() {
        let said = format!(
            "│ {} ",
            fit(&app.status, (area.width as usize).saturating_sub(4))
        );
        let width = text_width(&said) as u16;
        let over = Rect {
            x: area.right() - width,
            width,
            ..area
        };
        frame.render_widget(Clear, over);
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled("│ ", dim),
                Span::styled(said[4..].to_string(), theme::accent()),
            ])),
            over,
        );
        app.mark(over, Hit::Nothing);
    }
}

fn nothing_yet(frame: &mut Frame, area: Rect, title: &str, what: &str) {
    let block = panel(format!(" {title} "));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    message(
        frame,
        Rect {
            x: inner.x + 1,
            width: inner.width.saturating_sub(2),
            ..inner
        },
        vec![
            Line::from(""),
            Line::from(Span::styled(what.to_string(), theme::muted())),
        ],
    );
}

// ---- Token flow --------------------------------------------------------------------------------------

fn metric_of(metric: Metric, trace: &VisitTrace) -> f32 {
    match metric {
        Metric::Lens => trace.lens.first().map_or(0.0, |candidate| candidate.prob),
        Metric::Stream => trace.resid_norm,
        Metric::Attention => trace.attn_norm,
        Metric::Mlp => trace.mlp_norm,
    }
}

fn metric_colour(metric: Metric) -> Color {
    match metric {
        Metric::Lens => theme::TEAL,
        Metric::Stream => theme::GOLD,
        Metric::Attention => theme::SKY,
        Metric::Mlp => theme::VIOLET,
    }
}

/// How wide a cell of a grid of `count` columns can be in `room` cells: three (two and a gap), two or one.
fn cell_width(count: usize, room: usize) -> usize {
    if count * 3 <= room {
        3
    } else if count * 2 <= room {
        2
    } else {
        1
    }
}

/// A cell of the token flow is wide enough from here on to say what it holds, not only to colour it.
const WORD_CELL: usize = 8;
const WIDEST_CELL: usize = 12;

/// How wide a cell of the token flow is: as [`cell_width`], and wider when a small model leaves the room.
fn flow_cell_width(visits: usize, room: usize) -> usize {
    match room.checked_div(visits) {
        Some(each) if each >= WORD_CELL => each.min(WIDEST_CELL),
        _ => cell_width(visits, room),
    }
}

/// The header of one column of a grid: its number, as far as the cell has room for it.
fn column_header(number: usize, width: usize, cursor: bool) -> (String, Style) {
    let style = if cursor {
        theme::accent().add_modifier(Modifier::BOLD)
    } else {
        theme::dim()
    };
    let text = match width {
        1 if cursor => "▾".to_string(),
        1 if number.is_multiple_of(5) => (number % 10).to_string(),
        1 => " ".to_string(),
        2 if cursor || number.is_multiple_of(2) => format!("{:>2}", number % 100),
        2 => "  ".to_string(),
        _ => format!("{:>2} ", number % 100),
    };
    (text, style)
}

fn draw_flow(frame: &mut Frame, app: &App, area: Rect) {
    if app.run.columns.is_empty() {
        return nothing_yet(
            frame,
            area,
            "Token flow",
            "Every token of a request appears here as it passes through the layers. Type a prompt and press Enter.",
        );
    }
    // Side by side, the grid is on the right: its layers then run on from what is said about one cell,
    // and end at the edge of the screen.
    let (grid, detail) = if area.width >= 104 {
        let [detail, grid] =
            Layout::horizontal([Constraint::Length(48), Constraint::Min(40)]).areas(area);
        (grid, detail)
    } else {
        let [grid, detail] = Layout::vertical([
            Constraint::Min(5),
            Constraint::Length((area.height / 2).min(14)),
        ])
        .areas(area);
        (grid, detail)
    };
    draw_flow_grid(frame, app, grid);
    draw_cell(frame, app, detail);
}

fn draw_flow_grid(frame: &mut Frame, app: &App, area: Rect) {
    let columns = &app.run.columns;
    let visits = app.run.visits();
    let block = panel(format!(" Token flow · colour: {} ", app.metric.name()));
    let inner = block.inner(area);
    let rows = (inner.height as usize).saturating_sub(1);
    let first_row = first_shown(app.token, rows, columns.len());
    let block = if columns.len() > rows {
        block.title_bottom(
            Line::from(Span::styled(
                format!(
                    " tokens {}–{} of {} ",
                    first_row,
                    (first_row + rows).min(columns.len()) - 1,
                    columns.len()
                ),
                theme::dim(),
            ))
            .right_aligned(),
        )
    } else {
        block
    };
    frame.render_widget(block, area);

    let token_width = token_column(columns);
    let label_width = 4 + token_width + 1;
    let room = (inner.width as usize).saturating_sub(label_width);
    let cell = flow_cell_width(visits, room);
    let shown = visits.min(room / cell);
    let cursor_visit = app.visit();
    let first_visit = first_shown(cursor_visit, shown, visits);
    let scale = match app.metric {
        Metric::Lens => 1.0,
        metric => columns
            .iter()
            .flat_map(|column| column.visits.iter())
            .map(|trace| metric_of(metric, trace))
            .fold(0.0_f32, f32::max),
    };
    let colour = metric_colour(app.metric);
    let mut pen = Pen {
        buffer: frame.buffer_mut(),
        area: inner,
    };
    pen.put(0, 0, &padded("  # token", label_width), theme::dim());
    for slot in 0..shown {
        let visit = first_visit + slot;
        let (text, style) =
            column_header(app.layer_of(visit) as usize, cell, visit == cursor_visit);
        let text = if cell >= WORD_CELL {
            format!("layer {}", app.layer_of(visit))
        } else {
            text
        };
        pen.put(label_width + slot * cell, 0, &text, style);
        mark(
            app,
            inner,
            label_width + slot * cell,
            0,
            cell,
            Hit::Visit(visit),
        );
    }
    for (row, column) in columns.iter().enumerate().skip(first_row).take(rows) {
        let y = 1 + row - first_row;
        let on_row = row == app.token;
        pen.put(
            0,
            y,
            &token_label(column, token_width),
            token_style(column, on_row),
        );
        mark(app, inner, 0, y, label_width, Hit::Token(row));
        for slot in 0..shown {
            let visit = first_visit + slot;
            let x = label_width + slot * cell;
            let token = row;
            mark(app, inner, x, y, cell, Hit::Cell { token, visit });
            let Some(trace) = column.visits.get(visit) else {
                pen.put(x, y, "·", theme::dim());
                continue;
            };
            let amount = if scale > 0.0 {
                metric_of(app.metric, trace) / scale
            } else {
                0.0
            };
            let fill = theme::heat(colour, amount);
            let mark = if on_row && visit == cursor_visit {
                '◆'
            } else if trace.intervened {
                '×'
            } else {
                ' '
            };
            let mut text = String::from(mark);
            if cell >= WORD_CELL {
                // Room to say it: the token the lens reads here, or the size the colour stands for.
                let holds = match app.metric {
                    Metric::Lens => trace
                        .lens
                        .first()
                        .map_or_else(String::new, |top| token_text(&top.token.text)),
                    metric => format!("{:.1}", metric_of(metric, trace)),
                };
                text.push_str(&padded(&holds, cell - 2));
            } else {
                text.extend(std::iter::repeat_n(' ', cell.min(2) - 1));
            }
            pen.put(x, y, &text, Style::default().bg(fill).fg(ink(fill)));
        }
    }
}

fn candidate_line(candidate: &Candidate, colour: Color, name: usize) -> Line<'static> {
    Line::from(vec![
        Span::styled(
            format!(" {} ", padded(&token_text(&candidate.token.text), name)),
            theme::text(),
        ),
        Span::styled(
            bar(candidate.prob, 14),
            Style::default().fg(colour).bg(theme::heat(colour, 0.12)),
        ),
        Span::styled(format!(" {}", percent(candidate.prob)), theme::muted()),
    ])
}

fn written_line(written: &[Written], colour: Color, next: Option<u32>) -> Line<'static> {
    let top = written
        .first()
        .map_or(1.0, |entry| entry.standout.max(1e-6));
    let mut spans = vec![Span::raw(" ")];
    for entry in written.iter().take(6) {
        let style = if Some(entry.token.id) == next {
            Style::default()
                .fg(theme::GOLD)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme::heat(colour, 0.35 + 0.65 * entry.standout / top))
        };
        spans.push(Span::styled(chip(&entry.token.text), style));
        spans.push(Span::raw("  "));
    }
    Line::from(spans)
}

/// The cell under the cursor: what the stream reads as there, what the layer wrote, what came out.
fn draw_cell(frame: &mut Frame, app: &App, area: Rect) {
    let Some(column) = app.run.columns.get(app.token) else {
        return;
    };
    let visit = app.visit();
    let chosen = app.run.chosen(app.token).map(|token| token.id);
    let block = panel(format!(
        " {} · position {} · layer {} of {} ",
        token_text(&column.token.text),
        column.position,
        app.layer_of(visit),
        app.info.num_layers
    ));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let name = 14.min((inner.width as usize).saturating_sub(24)).max(6);
    let mut lines: Vec<Line> = Vec::new();
    match column.visits.get(visit) {
        None => lines.push(Line::from(Span::styled(
            " this token was not traced",
            theme::muted(),
        ))),
        Some(trace) => {
            lines.push(Line::from(vec![
                Span::styled(" sizes  ", theme::dim()),
                Span::styled(
                    format!("stream {:.1}", trace.resid_norm),
                    Style::default().fg(theme::GOLD),
                ),
                Span::styled(
                    format!("  attention {:.1}", trace.attn_norm),
                    Style::default().fg(theme::SKY),
                ),
                Span::styled(
                    format!("  MLP {:.1}", trace.mlp_norm),
                    Style::default().fg(theme::VIOLET),
                ),
                Span::styled(
                    if trace.intervened { "  changed" } else { "" },
                    Style::default().fg(theme::PINK),
                ),
            ]));
            if !trace.lens.is_empty() {
                lines.push(Line::from(Span::styled(
                    " Logit lens: the stream here, read as the next token",
                    theme::dim(),
                )));
                for candidate in &trace.lens {
                    lines.push(candidate_line(candidate, theme::TEAL, name));
                }
            }
            if !trace.attn_writes.is_empty() || !trace.mlp_writes.is_empty() {
                lines.push(Line::from(Span::styled(
                    " Attention wrote",
                    Style::default().fg(theme::SKY),
                )));
                lines.push(written_line(&trace.attn_writes, theme::SKY, chosen));
                lines.push(Line::from(Span::styled(
                    " The MLP wrote",
                    Style::default().fg(theme::VIOLET),
                )));
                lines.push(written_line(&trace.mlp_writes, theme::VIOLET, chosen));
            }
        }
    }
    if !column.next.is_empty() {
        lines.push(Line::from(Span::styled(
            " What the model says comes next",
            theme::dim(),
        )));
        for candidate in &column.next {
            let colour = if Some(candidate.token.id) == chosen {
                theme::GOLD
            } else {
                theme::MUTED
            };
            lines.push(candidate_line(candidate, colour, name));
        }
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

// ---- Subtitles ---------------------------------------------------------------------------------------

fn part_colour(part: Part) -> Color {
    match part {
        Part::Attn => theme::SKY,
        Part::Mlp => theme::VIOLET,
    }
}

fn word_span(word: &Word, layer: u16, top: f32) -> Span<'static> {
    let text = format!("{}{}", chip(&word.token.text), subscript(layer as usize));
    let style = if word.next {
        Style::default()
            .fg(theme::GOLD)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(theme::heat(
            part_colour(word.part),
            0.35 + 0.65 * (word.standout / top).clamp(0.0, 1.0),
        ))
    };
    Span::styled(text, style)
}

fn draw_subtitles(frame: &mut Frame, app: &App, area: Rect) {
    if !app.has_writes() {
        return nothing_yet(
            frame,
            area,
            "Subtitles",
            "This model has no write lens, which the subtitles read. Pythia and GPT-2 models have one.",
        );
    }
    let carried = app.run.columns.iter().any(|column| {
        column
            .visits
            .iter()
            .any(|trace| !trace.attn_writes.is_empty() || !trace.mlp_writes.is_empty())
    });
    if !carried {
        let what = if app.run.columns.is_empty() {
            "The words each layer wrote into a token appear here, token by token. Type a prompt and press Enter."
        } else if app.writes {
            "This request was sent without the write lens. Press Enter to send the prompt again with it."
        } else {
            "The write lens is off. Press w to turn it on, then Enter to send the prompt again."
        };
        return nothing_yet(frame, area, "Subtitles", what);
    }
    let (list, layers) = if area.width >= 110 {
        let [list, layers] =
            Layout::horizontal([Constraint::Percentage(44), Constraint::Percentage(56)])
                .areas(area);
        (list, layers)
    } else {
        let [list, layers] =
            Layout::vertical([Constraint::Percentage(42), Constraint::Percentage(58)]).areas(area);
        (list, layers)
    };
    draw_subtitle_list(frame, app, list);
    draw_layers(frame, app, layers);
}

fn draw_subtitle_list(frame: &mut Frame, app: &App, area: Rect) {
    let columns = &app.run.columns;
    let reading = app.reading;
    let block = panel(format!(
        " Subtitles · {} words · {} · {} ",
        reading.count,
        reading.parts.name(),
        if reading.words_only {
            "words only"
        } else {
            "every token"
        }
    ))
    .title_bottom(Line::from(vec![
        Span::styled(" attention ", Style::default().fg(theme::SKY)),
        Span::styled("MLP ", Style::default().fg(theme::VIOLET)),
        Span::styled("came next ", Style::default().fg(theme::GOLD)),
        Span::styled("· the number is the layer ", theme::dim()),
    ]));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let rows = inner.height as usize;
    let first = first_shown(app.token, rows, columns.len());
    let token_width = token_column(columns);
    let picked: Vec<Vec<Word>> = columns
        .iter()
        .enumerate()
        .skip(first)
        .take(rows)
        .map(|(index, column)| pick(column, reading, app.run.chosen(index).map(|token| token.id)))
        .collect();
    let top = picked
        .iter()
        .flatten()
        .map(|word| word.standout)
        .fold(1e-6_f32, f32::max);
    let mut lines = Vec::new();
    for (offset, words) in picked.iter().enumerate() {
        let token = first + offset;
        let column = &columns[token];
        let cursor = token == app.token;
        // The row is its token; a word on it is that token at the layer that wrote the word.
        mark(
            app,
            inner,
            0,
            offset,
            inner.width as usize,
            Hit::Token(token),
        );
        let mut row = Pieces::default().text(
            token_label(column, token_width),
            token_style(column, cursor),
        );
        for word in words {
            let span = word_span(word, app.layer_of(word.visit), top);
            let visit = word.visit;
            row = row
                .button(
                    span.content.into_owned(),
                    span.style,
                    Hit::Cell { token, visit },
                )
                .text(" ", Style::default());
        }
        row.mark(app, inner, 0, offset);
        lines.push(row.line());
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

/// One sublayer's write in a cell of the layers of a token.
fn write_cell(
    written: &[Written],
    app: &App,
    part: Part,
    next: Option<u32>,
    top: f32,
) -> Line<'static> {
    if !app.reading.parts.has(part) {
        return Line::from("");
    }
    let mut spans = Vec::new();
    for entry in layer_words(written, app.reading.words_only, LAYER_WORDS, next) {
        let style = if Some(entry.token.id) == next {
            Style::default()
                .fg(theme::GOLD)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme::heat(
                part_colour(part),
                0.3 + 0.7 * (entry.standout / top).clamp(0.0, 1.0),
            ))
        };
        spans.push(Span::styled(chip(&entry.token.text), style));
        spans.push(Span::raw(" "));
    }
    Line::from(spans)
}

/// Every layer of the token under the cursor: what its attention and its MLP wrote.
fn draw_layers(frame: &mut Frame, app: &App, area: Rect) {
    let Some(column) = app.run.columns.get(app.token) else {
        return;
    };
    let next = app.run.chosen(app.token);
    let title = match next {
        Some(next) => format!(
            " Every layer of {} · then came {} ",
            token_text(&column.token.text),
            token_text(&next.text)
        ),
        None => format!(" Every layer of {} ", token_text(&column.token.text)),
    };
    let block = panel(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if column.visits.is_empty() || inner.height < 2 {
        return;
    }
    let next = next.map(|token| token.id);
    let rows = inner.height as usize - 1;
    let cursor = app.visit();
    let first = first_shown(cursor, rows, column.visits.len());
    let half = (inner.width.saturating_sub(8)) / 2;
    let top = column
        .visits
        .iter()
        .flat_map(|trace| trace.attn_writes.iter().chain(&trace.mlp_writes))
        .map(|entry| entry.standout)
        .fold(1e-6_f32, f32::max);
    let header = Line::from(vec![
        Span::styled(" layer ", theme::dim()),
        Span::styled(
            padded("attention wrote", half as usize + 3),
            Style::default().fg(theme::SKY),
        ),
        Span::styled("the MLP wrote", Style::default().fg(theme::VIOLET)),
    ]);
    frame.render_widget(Paragraph::new(header), Rect { height: 1, ..inner });
    for (offset, trace) in column.visits.iter().enumerate().skip(first).take(rows) {
        let y = inner.y + 1 + (offset - first) as u16;
        let on = offset == cursor;
        let row = Rect {
            y,
            height: 1,
            ..inner
        };
        app.mark(row, Hit::Visit(offset));
        if on {
            frame.render_widget(
                Block::new().style(Style::default().bg(theme::CURSOR_BG)),
                row,
            );
        }
        let label = Span::styled(
            format!(" {:>4}  ", app.layer_of(offset)),
            if on {
                theme::accent().add_modifier(Modifier::BOLD)
            } else {
                theme::dim()
            },
        );
        frame.render_widget(
            Paragraph::new(label),
            Rect {
                width: 7.min(row.width),
                ..row
            },
        );
        let left = Rect {
            x: row.x + 7,
            width: half,
            ..row
        };
        let right = Rect {
            x: row.x + 7 + half + 3,
            width: half.saturating_sub(2),
            ..row
        };
        if right.right() > inner.right() {
            continue;
        }
        frame.render_widget(
            Paragraph::new(write_cell(&trace.attn_writes, app, Part::Attn, next, top)),
            left,
        );
        frame.render_widget(
            Paragraph::new(Span::styled("│", theme::dim())),
            Rect {
                x: row.x + 7 + half + 1,
                width: 1,
                ..row
            },
        );
        frame.render_widget(
            Paragraph::new(write_cell(&trace.mlp_writes, app, Part::Mlp, next, top)),
            right,
        );
    }
}

// ---- Attention ---------------------------------------------------------------------------------------

fn draw_attention(frame: &mut Frame, app: &App, area: Rect) {
    let Some(column) = app.run.columns.get(app.token) else {
        return nothing_yet(
            frame,
            area,
            "Attention",
            "What each head of a layer read from the earlier tokens. Type a prompt and press Enter.",
        );
    };
    let visit = app.visit();
    let title = format!(
        " Attention · layer {} · what {} at position {} read from ",
        app.layer_of(visit),
        token_text(&column.token.text),
        column.position
    );
    let key = (app.run.request_id.clone(), column.position, visit as u16);
    let pattern = match (&app.attention.value, &app.attention.error) {
        _ if app.attention.key.as_ref() != Some(&key) => {
            let what = if app.run.running {
                "The attention of a token can be read once the request has finished."
            } else {
                "reading…"
            };
            return nothing_yet(frame, area, title.trim(), what);
        }
        (Some(pattern), _) => pattern,
        (None, error) => {
            return nothing_yet(
                frame,
                area,
                title.trim(),
                error
                    .as_deref()
                    .unwrap_or("the engine kept no attention for this cell"),
            );
        }
    };
    let (grid, detail) = if area.width >= 100 {
        let [grid, detail] =
            Layout::horizontal([Constraint::Min(30), Constraint::Length(40)]).areas(area);
        (grid, Some(detail))
    } else {
        (area, None)
    };
    let heads = pattern.heads as usize;
    let sources = pattern.sources as usize;
    let weight = |head: usize, source: usize| {
        pattern
            .weights
            .get(head * sources * pattern.queries.max(1) as usize + source)
            .copied()
            .unwrap_or(0.0)
    };
    let head = app.head.min(heads.saturating_sub(1));

    let block = panel(title);
    let inner = block.inner(grid);
    let rows = (inner.height as usize).saturating_sub(1);
    let first = sources.saturating_sub(rows);
    let block = if first > 0 {
        block.title_bottom(
            Line::from(Span::styled(
                format!(" the last {rows} of {sources} tokens "),
                theme::dim(),
            ))
            .right_aligned(),
        )
    } else {
        block
    };
    frame.render_widget(block, grid);
    let columns = &app.run.columns;
    let token_width = token_column(columns);
    let label_width = 4 + token_width + 1;
    let room = (inner.width as usize).saturating_sub(label_width);
    let cell = cell_width(heads, room);
    let shown = heads.min(room / cell);
    let first_head = first_shown(head, shown, heads);
    let mut pen = Pen {
        buffer: frame.buffer_mut(),
        area: inner,
    };
    pen.put(0, 0, &padded("  # head", label_width), theme::dim());
    for slot in 0..shown {
        let (text, style) = column_header(first_head + slot, cell, first_head + slot == head);
        pen.put(label_width + slot * cell, 0, &text, style);
        // The whole column is its head.
        app.mark(
            Rect {
                x: inner.x + (label_width + slot * cell) as u16,
                width: cell as u16,
                ..inner
            }
            .intersection(inner),
            Hit::Head(first_head + slot),
        );
    }
    for source in first..sources {
        let y = 1 + source - first;
        match columns.get(source) {
            Some(column) => {
                pen.put(
                    0,
                    y,
                    &token_label(column, token_width),
                    token_style(column, false),
                );
                // A token it read from: a click asks what that token read in its turn.
                mark(app, inner, 0, y, label_width, Hit::Token(source));
            }
            None => pen.put(0, y, &format!("{source:>3}"), theme::dim()),
        }
        for slot in 0..shown {
            let fill = theme::heat(theme::SKY, weight(first_head + slot, source).powf(0.6));
            let text: String = std::iter::repeat_n(' ', cell.min(2)).collect();
            pen.put(
                label_width + slot * cell,
                y,
                &text,
                Style::default().bg(fill),
            );
        }
    }

    let Some(detail) = detail else {
        return;
    };
    let block = panel(format!(" Head {head} of layer {} ", app.layer_of(visit)));
    let inner = block.inner(detail);
    frame.render_widget(block, detail);
    let mut ranked: Vec<(usize, f32)> = (0..sources)
        .map(|source| (source, weight(head, source)))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut lines = vec![Line::from(Span::styled(
        " The tokens it read most from",
        theme::dim(),
    ))];
    for (source, weight) in ranked
        .into_iter()
        .take((inner.height as usize).saturating_sub(4).min(8))
    {
        let name = columns.get(source).map_or_else(
            || source.to_string(),
            |column| token_text(&column.token.text),
        );
        lines.push(Line::from(vec![
            Span::styled(format!(" {} ", padded(&name, 12)), theme::text()),
            Span::styled(
                bar(weight, 14),
                Style::default()
                    .fg(theme::SKY)
                    .bg(theme::heat(theme::SKY, 0.12)),
            ),
            Span::styled(format!(" {}", percent(weight)), theme::muted()),
        ]));
    }
    lines.push(Line::from(""));
    let off = " x switches this head off";
    mark(
        app,
        inner,
        1,
        lines.len(),
        text_width(off) - 1,
        view_key('x'),
    );
    lines.push(Line::from(Span::styled(off, theme::dim())));
    frame.render_widget(Paragraph::new(lines), inner);
}

// ---- Attribution -------------------------------------------------------------------------------------

fn signed_bar(value: f32, scale: f32, width: usize) -> Span<'static> {
    let amount = if scale > 0.0 {
        value.abs() / scale
    } else {
        0.0
    };
    let colour = if value >= 0.0 {
        theme::TEAL
    } else {
        theme::PINK
    };
    Span::styled(bar(amount, width), Style::default().fg(colour))
}

fn draw_attribution(frame: &mut Frame, app: &App, area: Rect) {
    let (Some(column), Some(answer)) = (app.run.columns.get(app.token), app.run.chosen(app.token))
    else {
        return nothing_yet(
            frame,
            area,
            "Direct logit attribution",
            "How much each layer and head pushed the token that came next. Type a prompt and press Enter.",
        );
    };
    let title = format!(
        " Direct logit attribution · what pushed {} after {} ",
        token_text(&answer.text),
        token_text(&column.token.text)
    );
    let key = (app.run.request_id.clone(), column.position);
    let result = match (&app.attribution.value, &app.attribution.error) {
        _ if app.attribution.key.as_ref() != Some(&key) => {
            let what = if app.run.running {
                "The attribution is measured once the request has finished."
            } else {
                "measuring…"
            };
            return nothing_yet(frame, area, title.trim(), what);
        }
        (Some(result), _) => result,
        (None, error) => {
            return nothing_yet(
                frame,
                area,
                title.trim(),
                error.as_deref().unwrap_or("the engine gave no attribution"),
            );
        }
    };
    let block = panel(title).title_bottom(Line::from(vec![
        Span::styled(" pushed it up ", Style::default().fg(theme::TEAL)),
        Span::styled("pushed it down ", Style::default().fg(theme::PINK)),
    ]));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height < 4 {
        return;
    }
    let layers = result.layers as usize;
    let heads = result.heads as usize;
    let scale = result
        .attn
        .iter()
        .chain(&result.mlp)
        .fold(0.0_f32, |top, value| top.max(value.abs()));
    let head_scale = result
        .head
        .iter()
        .fold(0.0_f32, |top, value| top.max(value.abs()));
    let summary = Line::from(vec![
        Span::styled(
            format!(" logit of {} ", token_text(&answer.text)),
            theme::muted(),
        ),
        Span::styled(format!("{:+.2}", result.total), theme::bold()),
        Span::styled(
            format!(
                "  =  embedding {:+.2}  +  final norm {:+.2}  +  the layers below{}",
                result.embed,
                result.constant,
                if result.other.abs() >= 0.005 {
                    format!("  +  changes {:+.2}", result.other)
                } else {
                    String::new()
                }
            ),
            theme::muted(),
        ),
    ]);
    frame.render_widget(Paragraph::new(summary), Rect { height: 1, ..inner });

    // A value is written in nine cells after its bar: a space, a sign and room for 9999.99.
    const VALUE: usize = 10;
    let fixed = 6 + 2 * VALUE;
    let head_cell = if heads * 2 + fixed + 2 * 6 + 2 <= inner.width as usize {
        2
    } else {
        1
    };
    let bar_width =
        ((inner.width as usize).saturating_sub(fixed + heads * head_cell + 2) / 2).clamp(4, 18);
    let heads_at = 6 + 2 * (bar_width + VALUE) + 1;
    let head = app.head.min(heads.saturating_sub(1));
    let mut pen = Pen {
        buffer: frame.buffer_mut(),
        area: inner,
    };
    pen.put(0, 2, " layer", theme::dim());
    pen.put(
        6,
        2,
        &padded(" attention", bar_width + VALUE),
        Style::default().fg(theme::SKY),
    );
    pen.put(
        6 + bar_width + VALUE,
        2,
        &padded(" MLP", bar_width + VALUE),
        Style::default().fg(theme::VIOLET),
    );
    for slot in 0..heads {
        let (text, style) = column_header(slot, head_cell, slot == head);
        pen.put(heads_at + slot * head_cell, 2, &text, style);
        mark(
            app,
            inner,
            heads_at + slot * head_cell,
            2,
            head_cell,
            Hit::Head(slot),
        );
    }
    let rows = (inner.height as usize).saturating_sub(3);
    let cursor = app.layer_of(app.visit()) as usize;
    let first = first_shown(cursor, rows, layers);
    for layer in first..layers.min(first + rows) {
        let y = 3 + layer - first;
        let on = layer == cursor;
        mark(app, inner, 0, y, inner.width as usize, Hit::Layer(layer));
        if on {
            let row: String = std::iter::repeat_n(' ', inner.width as usize).collect();
            pen.put(0, y, &row, Style::default().bg(theme::CURSOR_BG));
        }
        let ground = if on {
            theme::CURSOR_BG
        } else {
            theme::BACKGROUND
        };
        pen.put(
            0,
            y,
            &format!(" {layer:>4} "),
            if on {
                theme::accent().bg(ground).add_modifier(Modifier::BOLD)
            } else {
                theme::dim()
            },
        );
        for (slot, values) in [&result.attn, &result.mlp].into_iter().enumerate() {
            let value = values.get(layer).copied().unwrap_or(0.0);
            let x = 6 + slot * (bar_width + VALUE);
            let bar = signed_bar(value, scale, bar_width);
            pen.put(x + 1, y, &bar.content, bar.style.bg(ground));
            pen.put(
                x + 1 + bar_width,
                y,
                &format!(" {value:+8.2}"),
                theme::muted().bg(ground),
            );
        }
        for slot in 0..heads {
            let value = result
                .head
                .get(layer * heads + slot)
                .copied()
                .unwrap_or(0.0);
            let fill = theme::signed(if head_scale > 0.0 {
                value / head_scale
            } else {
                0.0
            });
            let diamond = if on && slot == head { '◆' } else { ' ' };
            let mut text = String::from(diamond);
            text.extend(std::iter::repeat_n(' ', head_cell - 1));
            pen.put(
                heads_at + slot * head_cell,
                y,
                &text,
                Style::default().bg(fill).fg(ink(fill)),
            );
            let head = slot;
            mark(
                app,
                inner,
                heads_at + slot * head_cell,
                y,
                head_cell,
                Hit::HeadOf { layer, head },
            );
        }
    }
}

// ---- Patching ----------------------------------------------------------------------------------------

fn draw_patching(frame: &mut Frame, app: &App, area: Rect) {
    let [form, result] = Layout::vertical([Constraint::Length(6), Constraint::Min(4)]).areas(area);
    let editing = app.focus == Focus::Field;
    let block = Block::bordered()
        .border_style(if editing {
            theme::accent()
        } else {
            Style::default().fg(theme::LINE)
        })
        .title(Span::styled(
            " Patching · which activations of the clean run carry the answer into the corrupted one ",
            if editing { theme::accent() } else { theme::muted() },
        ));
    let inner = block.inner(form);
    frame.render_widget(block, form);
    for (index, (label, input)) in PatchForm::LABELS.iter().zip(&app.patch.fields).enumerate() {
        let row = Rect {
            y: inner.y + index as u16,
            height: 1,
            ..inner
        };
        let on = editing && index == app.patch.field;
        app.mark(row, Hit::Field(index));
        let label_style = if on { theme::accent() } else { theme::dim() };
        frame.render_widget(
            Paragraph::new(Span::styled(format!(" {label:>16}  "), label_style)),
            Rect {
                width: 19.min(row.width),
                ..row
            },
        );
        let room = Rect {
            x: row.x + 19,
            width: row.width.saturating_sub(20),
            ..row
        };
        let (shown, caret) = input_view(input, room.width as usize);
        frame.render_widget(Paragraph::new(Span::styled(shown, theme::text())), room);
        if on && app.models.is_none() && !app.help {
            frame.set_cursor_position((room.x + caret, room.y));
        }
    }

    let site = PatchForm::SITES[app.patch.site];
    let method = if app.patch.estimate {
        "estimated"
    } else {
        "exact"
    };
    let title = format!(" {} · {method} ", PatchForm::site_name(site));
    if let Some(error) = &app.patch.error {
        let block = panel(title);
        let inner = block.inner(result);
        frame.render_widget(block, result);
        return message(
            frame,
            inner,
            vec![Line::from(Span::styled(
                format!(" {error}"),
                Style::default().fg(theme::RED),
            ))],
        );
    }
    if app.patch.pending {
        return nothing_yet(frame, result, title.trim(), "sweeping…");
    }
    let Some(sweep) = &app.patch.result else {
        return nothing_yet(
            frame,
            result,
            title.trim(),
            "Two prompts of the same number of tokens that differ in what matters (\"The Eiffel Tower is in\" and \"The Colosseum is in\"), and the answer of the clean one (\" Paris\"). e fills them in, Enter sweeps.",
        );
    };
    let Some(grid) = sweep.grids.iter().find(|grid| grid.site == site) else {
        return nothing_yet(
            frame,
            result,
            title.trim(),
            "the sweep did not cover this site",
        );
    };
    let block = panel(format!(
        " {} · {} ",
        PatchForm::site_name(site),
        sweep.method
    ))
    .title_bottom(Line::from(vec![
        Span::styled(" brings the answer back ", Style::default().fg(theme::TEAL)),
        Span::styled("pushes it further away ", Style::default().fg(theme::PINK)),
    ]));
    let inner = block.inner(result);
    frame.render_widget(block, result);
    if inner.height < 4 {
        return;
    }
    let metric = match &sweep.wrong {
        Some(wrong) => format!(
            "logit of {} minus {}",
            token_text(&sweep.answer.text),
            token_text(&wrong.text)
        ),
        None => format!("logit of {}", token_text(&sweep.answer.text)),
    };
    let summary = Line::from(vec![
        Span::styled(format!(" {metric}: "), theme::muted()),
        Span::styled(
            format!("clean {:.2}", sweep.source_metric),
            Style::default().fg(theme::TEAL),
        ),
        Span::styled(
            format!("  corrupted {:.2}", sweep.target_metric),
            theme::text(),
        ),
        Span::styled(
            "  · a cell at 1.0 restores the clean answer on its own",
            theme::dim(),
        ),
    ]);
    frame.render_widget(Paragraph::new(summary), Rect { height: 1, ..inner });

    let (grid_rows, grid_columns) = (grid.rows as usize, grid.columns as usize);
    let by_head = site == PatchSite::Head;
    let label_width = 7;
    let room = (inner.width as usize).saturating_sub(label_width);
    let cell = room
        .checked_div(grid_columns)
        .map_or(1, |each| each.clamp(1, if by_head { 5 } else { 9 }));
    let shown = grid_columns.min(room / cell);
    let span = sweep.source_metric - sweep.target_metric;
    let mut pen = Pen {
        buffer: frame.buffer_mut(),
        area: inner,
    };
    pen.put(0, 2, " layer", theme::dim());
    for slot in 0..shown {
        let text = if by_head {
            column_header(slot, cell.min(3), false).0
        } else {
            let token = sweep
                .target_tokens
                .get(slot)
                .map_or_else(|| slot.to_string(), |token| token_text(&token.text));
            padded(&token, cell.saturating_sub(1))
        };
        pen.put(label_width + slot * cell, 2, &text, theme::dim());
    }
    let rows = (inner.height as usize).saturating_sub(3);
    let cursor = app.layer_of(app.visit()) as usize;
    let first = first_shown(cursor.min(grid_rows.saturating_sub(1)), rows, grid_rows);
    for row in first..grid_rows.min(first + rows) {
        let y = 3 + row - first;
        pen.put(0, y, &format!(" {row:>4}  "), theme::dim());
        mark(app, inner, 0, y, inner.width as usize, Hit::Layer(row));
        for slot in 0..shown {
            let value = grid
                .values
                .get(row * grid_columns + slot)
                .copied()
                .unwrap_or(sweep.target_metric);
            let restored = if span.abs() > 1e-6 {
                ((value - sweep.target_metric) / span).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let fill = theme::signed(restored);
            let text = if cell >= 6 {
                padded(&format!(" {restored:+.2}"), cell - 1)
            } else {
                std::iter::repeat_n(' ', cell.saturating_sub(1).max(1)).collect()
            };
            pen.put(
                label_width + slot * cell,
                y,
                &text,
                Style::default().bg(fill).fg(ink(fill)),
            );
        }
    }
}

// ---- Changes -----------------------------------------------------------------------------------------

fn draw_changes(frame: &mut Frame, app: &App, area: Rect) {
    let block = panel(" Changes to the model · each applies to every request, from any client ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if app.changes.is_empty() {
        return message(
            frame,
            Rect {
                x: inner.x + 1,
                width: inner.width.saturating_sub(2),
                ..inner
            },
            vec![
                Line::from(""),
                Line::from(Span::styled("The model is unchanged.", theme::muted())),
                Line::from(""),
                Line::from(Span::styled(
                    "x in Attention or Attribution switches off the head under the cursor.",
                    theme::dim(),
                )),
                Line::from(Span::styled(
                    "z in Token flow silences the attention of the cursor's layer, Z its MLP.",
                    theme::dim(),
                )),
                Line::from(Span::styled(
                    "Steering, patches and feature changes made from the web dashboard or the Python client are listed here too.",
                    theme::dim(),
                )),
            ],
        );
    }
    let rows = inner.height as usize;
    let first = first_shown(app.change, rows, app.changes.len());
    for index in first..app.changes.len().min(first + rows) {
        mark(
            app,
            inner,
            0,
            index - first,
            inner.width as usize,
            Hit::Change(index),
        );
    }
    let lines: Vec<Line> = app
        .changes
        .iter()
        .enumerate()
        .skip(first)
        .take(rows)
        .map(|(index, change)| {
            let style = if index == app.change {
                theme::text().bg(theme::CURSOR_BG)
            } else {
                theme::muted()
            };
            Line::from(Span::styled(
                padded(
                    &format!(" #{:<3} {}", change.id, describe(change)),
                    inner.width as usize,
                ),
                style,
            ))
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

// ---- What opens over the dashboard -------------------------------------------------------------------

fn centred(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2));
    let height = height.min(area.height.saturating_sub(2));
    Rect {
        x: area.x + (area.width - width) / 2,
        y: area.y + (area.height - height) / 2,
        width,
        height,
    }
}

fn overlay(frame: &mut Frame, area: Rect, title: &str) -> Rect {
    frame.render_widget(Clear, area);
    let block = Block::bordered()
        .border_style(theme::accent())
        .style(Style::default().bg(theme::BACKGROUND).fg(theme::TEXT))
        .title(Span::styled(format!(" {title} "), theme::accent()));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    inner
}

fn draw_models(frame: &mut Frame, app: &App, area: Rect) {
    let Some(picker) = &app.models else {
        return;
    };
    app.mark(area, Hit::Outside);
    let area = centred(area, 76, picker.list.len() as u16 + 6);
    let inner = overlay(frame, area, "Models");
    app.mark(area, Hit::Nothing);
    let mut lines = Vec::new();
    for (index, model) in picker.list.iter().enumerate() {
        mark(
            app,
            inner,
            0,
            index,
            inner.width as usize,
            Hit::Model(index),
        );
        let state = if model.active {
            "in use"
        } else if model.loaded {
            "in memory"
        } else {
            ""
        };
        let text = padded(
            &format!(
                " {} {:<18} {:<10} {}",
                if model.active { "●" } else { " " },
                model.name,
                state,
                model.detail
            ),
            inner.width as usize,
        );
        let style = if index == picker.at {
            theme::text().bg(theme::CURSOR_BG)
        } else {
            theme::muted()
        };
        lines.push(Line::from(Span::styled(text, style)));
    }
    lines.push(Line::from(""));
    match &picker.switching {
        Some(name) => {
            lines.push(Line::from(Span::styled(
                format!(" loading {name}: the screen is free again when it is ready"),
                theme::accent(),
            )));
            if let Some(line) = app.log_line() {
                lines.push(Line::from(Span::styled(
                    format!(" {}", fit(&line, (inner.width as usize).saturating_sub(2))),
                    theme::dim(),
                )));
            }
        }
        None => lines.push(Line::from(Span::styled(
            " ↑↓ or a click choose · Enter or a second click switch · Esc close",
            theme::dim(),
        ))),
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_help(frame: &mut Frame, app: &App, area: Rect) {
    const KEYS: [(&str, &str); 23] = [
        ("Enter", "send the prompt (in Patching: run the sweep)"),
        ("Esc", "leave the prompt; stop a running request"),
        ("i  /", "back to the prompt"),
        ("Tab  1–6", "another view (F1–F6 while typing)"),
        ("↑ ↓  j k", "the token before, the token after"),
        ("← →  h l", "the layer before, the layer after"),
        ("g  G", "the first token, the last token"),
        ("n  ctrl+n", "type how many tokens to generate"),
        ("[  ]", "eight tokens fewer, eight more"),
        ("w", "write lens on or off (the subtitles need it)"),
        ("t", "send the prompt as a chat message, if the model chats"),
        ("o", "open the list of models"),
        ("m", "Token flow: what the cells are coloured by"),
        ("z  Z", "Token flow: the layer's attention off, its MLP off"),
        (
            "p  a  - +",
            "Subtitles: sublayer, every token, words a token",
        ),
        (
            ",  .  x",
            "Attention, Attribution: choose a head, switch it off",
        ),
        (
            "e  s  m",
            "Patching: fill in, another site, exact or estimated",
        ),
        ("d  c", "Changes: remove one, remove all"),
        ("?", "this list"),
        ("q  ctrl+c", "quit: the engine stops with the dashboard"),
        (
            "click",
            "a tab, a token, a layer, a head, a word, a key named below",
        ),
        ("wheel", "tokens; layers, over a list of layers"),
        ("shift+drag", "select text (option or fn in some terminals)"),
    ];
    // A click anywhere closes it.
    app.mark(area, Hit::Outside);
    let area = centred(area, 72, KEYS.len() as u16 + 4);
    let inner = overlay(frame, area, "Keys");
    let mut lines: Vec<Line> = KEYS
        .iter()
        .map(|(key, what)| {
            Line::from(vec![
                Span::styled(format!(" {key:<11}"), theme::accent()),
                Span::styled((*what).to_string(), theme::text()),
            ])
        })
        .collect();
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        " any key or a click closes this",
        theme::dim(),
    )));
    frame.render_widget(Paragraph::new(lines), inner);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_cut_to_the_cells_it_has() {
        assert_eq!(fit("Paris", 5), "Paris");
        assert_eq!(fit("·Paris", 5), "·Par…");
        assert_eq!(fit("日本語の文", 6), "日本…");
        assert_eq!(padded("ab", 4), "ab  ");
        assert_eq!(text_width(&padded("日本語", 5)), 5);
        assert_eq!(fit("abc", 0), "");
    }

    #[test]
    fn a_bar_fills_in_eighths() {
        assert_eq!(bar(0.0, 4), "    ");
        assert_eq!(bar(1.0, 4), "████");
        assert_eq!(bar(0.5, 4), "██  ");
        assert_eq!(bar(0.5625, 4), "██▎ ");
        assert_eq!(bar(f32::NAN, 2), "  ");
        assert_eq!(text_width(&bar(0.33, 7)), 7);
    }

    #[test]
    fn the_end_of_a_long_answer_is_what_shows() {
        assert_eq!(wrap_tail("one two", 20, 2), ["one two"]);
        assert_eq!(wrap_tail("abcdefgh", 4, 2), ["abcd", "efgh"]);
        assert_eq!(wrap_tail("abcdefghijkl", 4, 2), ["…fgh", "ijkl"]);
        assert_eq!(wrap_tail("a\n\nb", 4, 2), ["a↵↵b"]);
    }

    #[test]
    fn a_typed_line_scrolls_to_keep_its_caret_in_view() {
        let mut input = Input::new("The Louvre is in the city of");
        assert_eq!(
            input_view(&input, 40),
            ("The Louvre is in the city of".to_string(), 28)
        );
        let (shown, caret) = input_view(&input, 10);
        assert_eq!((shown.as_str(), caret), ("e city of", 9));
        input.caret = 0;
        assert_eq!(input_view(&input, 10), ("The Louvre".to_string(), 0));
        assert_eq!(input_view(&Input::new("a\nb"), 10).0, "a↵b");
    }

    #[test]
    fn the_cursor_row_stays_on_screen() {
        assert_eq!(first_shown(0, 5, 20), 0);
        assert_eq!(first_shown(4, 5, 20), 0);
        assert_eq!(first_shown(5, 5, 20), 1);
        assert_eq!(first_shown(19, 5, 20), 15);
        assert_eq!(first_shown(3, 5, 4), 0);
        assert_eq!(first_shown(3, 0, 4), 0);
    }

    #[test]
    fn a_cell_is_as_wide_as_the_model_leaves_room_for() {
        // Six layers in a wide terminal: cells that hold a word. Twenty-four: colour only. Forty-eight
        // visits in a narrow one: a cell each.
        assert_eq!(flow_cell_width(6, 80), 12);
        assert_eq!(flow_cell_width(6, 50), 8);
        assert_eq!(flow_cell_width(24, 80), 3);
        assert_eq!(flow_cell_width(24, 60), 2);
        assert_eq!(flow_cell_width(48, 60), 1);
        assert_eq!(flow_cell_width(0, 60), 3);
    }

    #[test]
    fn layers_are_written_as_subscripts() {
        assert_eq!(subscript(0), "₀");
        assert_eq!(subscript(17), "₁₇");
    }
}
