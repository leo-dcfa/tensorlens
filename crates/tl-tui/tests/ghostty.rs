//! The dashboard's bytes read by Ghostty's terminal emulator: `cargo test -p tl-tui --features ghostty`.
#![cfg(feature = "ghostty")]

mod common;

use common::Dashboard;
use ratatui::crossterm::event::KeyCode;
use tl_tui::capture::Capture;
use tl_tui::ghostty::Replay;

const WIDTH: u16 = 120;
const HEIGHT: u16 = 34;

/// Draw the dashboard and give Ghostty what was written.
fn show(dashboard: &Dashboard, capture: &mut Capture, replay: &mut Replay) {
    capture.frame(&dashboard.app).expect("a frame");
    replay.write(&capture.take());
}

#[test]
fn ghostty_ends_up_with_the_screen_the_dashboard_drew() {
    let mut dashboard = Dashboard::mock();
    let mut capture = Capture::new(WIDTH, HEIGHT).expect("a screen");
    let mut replay = Replay::new(WIDTH, HEIGHT).expect("a terminal");

    // Before the dashboard takes it, the terminal is on its own screen.
    assert!(!replay.alternate().unwrap() && !replay.mouse().unwrap());
    show(&dashboard, &mut capture, &mut replay);
    assert!(replay.alternate().unwrap());
    // From here on Ghostty sends the mouse to the dashboard instead of selecting text with it.
    assert!(replay.mouse().unwrap());
    assert_eq!(replay.text().unwrap(), dashboard.screen(WIDTH, HEIGHT));
    // The cursor waits in the prompt, where typing goes.
    assert_eq!(replay.cursor().unwrap(), Some((2, 2)));

    // Every later frame is a partial redraw: only the cells that changed are written. Ghostty has to end up
    // with the whole screen each time, through every view.
    dashboard.ask("The capital of France is");
    show(&dashboard, &mut capture, &mut replay);
    assert_eq!(replay.text().unwrap(), dashboard.screen(WIDTH, HEIGHT));
    assert_eq!(replay.cursor().unwrap(), Some((2 + 24, 2)));
    dashboard.key(KeyCode::Esc);
    for keys in ["kkkhh", "2", "p", "3", "4", "5", "1z", "6", "o"] {
        dashboard.keys(keys).settle();
        show(&dashboard, &mut capture, &mut replay);
        assert_eq!(
            replay.text().unwrap(),
            dashboard.screen(WIDTH, HEIGHT),
            "after {keys:?}"
        );
    }
    // The same through what clicks change.
    dashboard.key(KeyCode::Esc);
    for needle in [
        "2 Subtitles",
        "4 Attribution",
        "1 Token flow",
        "m colour",
        "? keys",
    ] {
        dashboard.click(WIDTH, HEIGHT, needle).settle();
        show(&dashboard, &mut capture, &mut replay);
        assert_eq!(
            replay.text().unwrap(),
            dashboard.screen(WIDTH, HEIGHT),
            "after a click on {needle:?}"
        );
    }
    dashboard.click(WIDTH, HEIGHT, "Keys");
    show(&dashboard, &mut capture, &mut replay);
    // Away from the prompt there is no cursor on the screen.
    assert_eq!(replay.cursor().unwrap(), None);

    // Quitting gives the terminal its own screen back.
    capture.leave().unwrap();
    replay.write(&capture.take());
    assert!(!replay.alternate().unwrap());
    assert!(
        !replay.mouse().unwrap(),
        "the mouse is the terminal's again"
    );
    assert!(replay.cursor().unwrap().is_some());
}

#[test]
fn ghostty_reads_the_colours_the_dashboard_means() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is").key(KeyCode::Esc);
    let mut capture = Capture::new(WIDTH, HEIGHT).expect("a screen");
    let mut replay = Replay::new(WIDTH, HEIGHT).expect("a terminal");
    show(&dashboard, &mut capture, &mut replay);
    let cells = replay.cells().unwrap();
    let buffer = dashboard.buffer(WIDTH, HEIGHT);

    // Every cell has the colours ratatui meant it to have: true colour survives the trip.
    let rgb = |colour: ratatui::style::Color| match colour {
        ratatui::style::Color::Rgb(r, g, b) => Some((r, g, b)),
        _ => None,
    };
    let mut coloured = 0;
    for (y, row) in cells.iter().enumerate() {
        for (x, cell) in row.iter().enumerate() {
            let meant = &buffer[(x as u16, y as u16)];
            assert_eq!(cell.bg, rgb(meant.bg), "background at {x},{y}");
            if !cell.text.trim().is_empty() {
                assert_eq!(cell.fg, rgb(meant.fg), "text colour at {x},{y}");
            }
            coloured += usize::from(cell.bg != Some(tl_tui::theme::GROUND));
        }
    }
    // The heat cells and the active tab are there to be compared: the screen is not one flat colour.
    assert!(coloured > 100, "only {coloured} cells are coloured");

    // The active tab is dark text on teal.
    let tabs = replay.text().unwrap();
    let row = tabs
        .lines()
        .position(|line| line.contains("1 Token flow"))
        .unwrap();
    let column = tabs
        .lines()
        .nth(row)
        .unwrap()
        .chars()
        .position(|c| c == '1')
        .unwrap();
    let tab = &cells[row][column];
    assert_eq!(tab.bg, Some((0x5e, 0xea, 0xd4)));
    assert_eq!(tab.fg, Some(tl_tui::theme::GROUND));
    assert!(tab.bold);

    // The picture of the screen has every word of it.
    let svg = replay.svg().unwrap();
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("fill=\"#5eead4\""));
}

#[test]
fn ghostty_keeps_wide_and_combined_characters_in_their_cells() {
    let mut dashboard = Dashboard::mock();
    dashboard.keys("日本語 e\u{301} →");
    let mut capture = Capture::new(80, 20).expect("a screen");
    let mut replay = Replay::new(80, 20).expect("a terminal");
    show(&dashboard, &mut capture, &mut replay);
    assert_eq!(replay.text().unwrap(), dashboard.screen(80, 20));
    // Three characters two cells wide, a space, a letter with its accent in one cell, a space, an arrow:
    // the cursor is ten cells into the prompt.
    assert_eq!(replay.cursor().unwrap(), Some((2 + 10, 2)));
}
