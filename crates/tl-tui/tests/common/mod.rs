//! A dashboard on an engine with no terminal under it: keys go in, screens come out.
#![allow(dead_code)]

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{
    KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::Terminal;
use tl_api::Engine;
use tl_server::mock::MockEngine;
use tl_server::{AppState, ServerConfig};
use tl_tui::app::{App, Options};
use tl_tui::link::Link;
use tl_tui::ui;
use tokio::runtime::Runtime;

pub struct Dashboard {
    pub app: App,
    pub state: AppState,
    _runtime: Runtime,
}

impl Dashboard {
    /// A dashboard on the mock engine, which answers at once.
    pub fn mock() -> Self {
        Self::on(Arc::new(MockEngine::with_token_delay(0)))
    }

    pub fn on(engine: Arc<dyn Engine>) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime");
        let state = AppState::new(engine, ServerConfig::new());
        let (sender, receiver) = mpsc::channel();
        let link = Link::new(state.clone(), runtime.handle().clone(), sender);
        let options = Options {
            address: Some("http://127.0.0.1:8090".to_string()),
            ..Options::default()
        };
        let mut dashboard = Dashboard {
            app: App::new(state.clone(), link, receiver, options),
            state,
            _runtime: runtime,
        };
        dashboard.settle();
        dashboard
    }

    pub fn key(&mut self, code: KeyCode) -> &mut Self {
        self.app.key(KeyEvent::new(code, KeyModifiers::NONE));
        self
    }

    pub fn keys(&mut self, keys: &str) -> &mut Self {
        for c in keys.chars() {
            self.key(KeyCode::Char(c));
        }
        self
    }

    /// The cell where a screen of this size first shows `needle`. Drawing it also tells the dashboard
    /// where everything is, as a frame on a terminal does before a click arrives.
    pub fn find(&self, width: u16, height: u16, needle: &str) -> (u16, u16) {
        let screen = self.screen(width, height);
        for (y, line) in screen.lines().enumerate() {
            if let Some(at) = line.find(needle) {
                let x = unicode_width::UnicodeWidthStr::width(&line[..at]);
                return (x as u16, y as u16);
            }
        }
        panic!("the screen does not show {needle:?}:\n{screen}");
    }

    pub fn mouse(&mut self, kind: MouseEventKind, x: u16, y: u16) -> &mut Self {
        self.app.mouse(MouseEvent {
            kind,
            column: x,
            row: y,
            modifiers: KeyModifiers::NONE,
        });
        self
    }

    pub fn click_at(&mut self, x: u16, y: u16) -> &mut Self {
        self.mouse(MouseEventKind::Down(MouseButton::Left), x, y)
    }

    /// Click on the first place a screen of this size shows `needle`.
    pub fn click(&mut self, width: u16, height: u16, needle: &str) -> &mut Self {
        let (x, y) = self.find(width, height, needle);
        self.click_at(x, y)
    }

    /// Wait until the engine has answered everything the dashboard asked.
    pub fn settle(&mut self) -> &mut Self {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let any = self.app.pump(Duration::from_millis(40));
            if !any && !self.app.busy() {
                return self;
            }
            assert!(Instant::now() < deadline, "the engine never answered");
        }
    }

    /// Type a prompt, send it and wait for the whole answer.
    pub fn ask(&mut self, prompt: &str) -> &mut Self {
        self.keys(prompt).key(KeyCode::Enter).settle()
    }

    pub fn buffer(&self, width: u16, height: u16) -> Buffer {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("a terminal");
        terminal
            .draw(|frame| ui::draw(frame, &self.app))
            .expect("a frame");
        terminal.backend().buffer().clone()
    }

    /// The screen as text, one line per row.
    pub fn screen(&self, width: u16, height: u16) -> String {
        text_of(&self.buffer(width, height))
    }
}

pub fn text_of(buffer: &Buffer) -> String {
    let mut out = String::new();
    for y in 0..buffer.area.height {
        let mut line = String::new();
        let mut covered = 0;
        for x in 0..buffer.area.width {
            // The cell after a character two cells wide belongs to that character.
            if covered > 0 {
                covered -= 1;
                continue;
            }
            let symbol = buffer[(x, y)].symbol();
            covered = unicode_width::UnicodeWidthStr::width(symbol).saturating_sub(1);
            line.push_str(symbol);
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}
