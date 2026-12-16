//! TensorLens in a terminal: the dashboard drawn as text, on the same engine and the same API as the web one.
//!
//! [`run`] serves the engine over HTTP exactly as `tensorlens serve` does, so the web dashboard, the Python
//! client and anything that speaks the OpenAI protocol still reach it, and draws the terminal dashboard on
//! top. The dashboard talks to the engine through the server's own routes, in this process ([`link`]).
//!
//! - [`run`](mod@run): a request as the dashboard holds it, and what the subtitles keep of it.
//! - [`app`]: the state, and what keys, the mouse and the engine's messages do to it.
//! - [`ui`]: one frame from that state.
//! - [`capture`]: the bytes of those frames, kept instead of written to a terminal.
//! - `ghostty` (the `ghostty` feature): what the dashboard writes, replayed through Ghostty's terminal
//!   emulator, to check the bytes and not only the cells.

pub mod app;
pub mod capture;
#[cfg(feature = "ghostty")]
pub mod ghostty;
pub mod link;
pub mod run;
pub mod theme;
pub mod ui;

use std::io::{stdout, Stdout};
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::event::{self, Event};
use ratatui::crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use ratatui::Terminal;
use tl_server::models::Models;
use tl_server::{AppState, ServerConfig};
use tokio::runtime::Runtime;

pub use app::{App, Options};
pub use link::Link;

/// How long the screen waits for a key before it looks at what the engine sent.
const TICK: Duration = Duration::from_millis(40);

/// Standard error sent to a file for as long as this lives. The engine and the model loaders report there,
/// and a line written over the dashboard would stay on the screen until the next full redraw.
struct Stderr {
    #[cfg(unix)]
    saved: i32,
}

impl Stderr {
    #[cfg(unix)]
    fn to(path: &Path) -> std::io::Result<Self> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::create(path)?;
        // SAFETY: dup and dup2 on descriptors this process owns; the file's own descriptor is closed when
        // `file` is dropped, after descriptor 2 has become a second handle on it.
        let saved = unsafe { libc::dup(2) };
        if saved < 0 || unsafe { libc::dup2(file.as_raw_fd(), 2) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Stderr { saved })
    }

    #[cfg(not(unix))]
    fn to(_path: &Path) -> std::io::Result<Self> {
        Ok(Stderr {})
    }
}

impl Drop for Stderr {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: `saved` is the descriptor `to` duplicated, closed nowhere else.
        unsafe {
            libc::dup2(self.saved, 2);
            libc::close(self.saved);
        }
    }
}

/// The terminal in the state the dashboard needs, and back as it was when this is dropped.
struct Screen {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

fn leave_screen() {
    let _ = disable_raw_mode();
    let _ = capture::leave(&mut stdout());
}

impl Screen {
    fn enter() -> std::io::Result<Self> {
        enable_raw_mode()?;
        if let Err(error) = capture::enter(&mut stdout()) {
            leave_screen();
            return Err(error);
        }
        // A panic's message must land on the terminal as it was, not on the alternate screen.
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            leave_screen();
            before(info);
        }));
        Ok(Screen {
            terminal: Terminal::new(CrosstermBackend::new(stdout()))?,
        })
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        leave_screen();
    }
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    app: &mut App,
) -> anyhow::Result<()> {
    loop {
        app.pump(Duration::ZERO);
        terminal.draw(|frame| ui::draw(frame, app))?;
        if app.quit {
            app.cancel();
            return Ok(());
        }
        if event::poll(TICK)? {
            while event::poll(Duration::ZERO)? {
                match event::read()? {
                    Event::Key(key) => app.key(key),
                    Event::Paste(text) => app.paste(&text),
                    Event::Mouse(mouse) => app.mouse(mouse),
                    _ => {}
                }
            }
        }
    }
}

/// Serve `models` as `tensorlens serve` does and run the terminal dashboard on them until the user quits.
///
/// A port that is taken does not stop the dashboard: the engine then runs for this terminal alone, and the
/// dashboard says so.
pub fn run(
    models: Models,
    config: ServerConfig,
    mut options: Options,
    runtime: &Runtime,
) -> anyhow::Result<()> {
    tl_server::check_config(&config)?;
    let bind = config.bind_addr();
    let state = AppState::with_models(models, config);
    match runtime.block_on(tokio::net::TcpListener::bind(&bind)) {
        Ok(listener) => {
            options.address = Some(format!("http://{}", listener.local_addr()?));
            let router = tl_server::router(state.clone());
            runtime.spawn(async move {
                if let Err(error) = axum::serve(listener, router).await {
                    eprintln!("the server stopped: {error}");
                }
            });
        }
        Err(error) => {
            // Said in place of the address, for as long as the dashboard is up.
            tracing::warn!(%bind, %error, "not serving over HTTP");
            options.note = Some(format!("{bind} is taken: not served over HTTP"));
        }
    }
    let (sender, receiver) = mpsc::channel();
    let link = Link::new(state.clone(), runtime.handle().clone(), sender);
    let _stderr = match &options.log {
        Some(path) => Some(Stderr::to(path)?),
        None => None,
    };
    let mut app = App::new(state, link, receiver, options);
    let mut screen = Screen::enter()?;
    event_loop(&mut screen.terminal, &mut app)
}
