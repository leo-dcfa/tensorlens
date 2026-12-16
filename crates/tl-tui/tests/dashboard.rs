//! The terminal dashboard driven by its keys, on the mock engine and (when `TL_PYTHIA_DIR` names a
//! Pythia-70m folder) on a real model, and read back from the screen it draws.

mod common;

use common::Dashboard;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind};
use ratatui::style::Color;
use tl_tui::app::{Focus, Hit, View};

const WIDTH: u16 = 120;
const HEIGHT: u16 = 34;

fn screen(dashboard: &Dashboard) -> String {
    dashboard.screen(WIDTH, HEIGHT)
}

/// The row of the screen that holds `needle`.
fn line_with<'a>(screen: &'a str, needle: &str) -> &'a str {
    screen
        .lines()
        .find(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("no line holds {needle:?} in\n{screen}"))
}

#[test]
#[ignore = "prints screens to look at: cargo test -p tl-tui --test dashboard look -- --ignored --nocapture"]
fn look() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is");
    for keys in ["", "2", "3", "4", "5", "6", "o"] {
        dashboard.key(KeyCode::Esc).keys(keys).settle();
        println!("{}", screen(&dashboard));
    }
}

#[test]
fn it_opens_on_the_prompt_and_says_what_it_runs() {
    let dashboard = Dashboard::mock();
    let screen = screen(&dashboard);
    assert!(screen.contains("TensorLens inkling-2-mini-mock"));
    assert!(screen.contains("web dashboard and API on http://127.0.0.1:8090"));
    assert!(screen.contains("type a prompt, then Enter"));
    assert!(screen.contains(
        "1 Token flow   2 Subtitles   3 Attention   4 Attribution   5 Patching   6 Changes"
    ));
    assert!(screen.contains("Enter generate"));
    assert_eq!(dashboard.app.focus, Focus::Prompt);
}

#[test]
fn a_prompt_becomes_an_answer_and_a_grid_of_its_tokens() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is");
    let screen = screen(&dashboard);
    // The answer is the engine's text, streamed: every piece of it arrived.
    assert!(
        screen.contains("The quick brown fox jumps over the lazy dog"),
        "{screen}"
    );
    assert!(screen.contains("16 tokens in"));
    // Prompt tokens and generated ones, each on its row, with the cursor on the newest.
    assert!(line_with(&screen, "·France").contains("  3 ·France"));
    assert!(line_with(&screen, "◆").contains("20 ·ends."));
    assert!(screen.contains("·ends. · position 20 · layer 23 of 24"));
    assert!(screen.contains("Logit lens"));
    assert!(screen.contains("What the model says comes next"));

    // The cells are a heat map: the cursor's cell is not the colour of the ground.
    let buffer = dashboard.buffer(WIDTH, HEIGHT);
    let mut heat = 0;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let cell = &buffer[(x, y)];
            if cell.symbol() == "◆" {
                assert_ne!(cell.bg, tl_tui::theme::BACKGROUND);
            }
            heat += usize::from(
                matches!(cell.bg, Color::Rgb(..)) && cell.bg != tl_tui::theme::BACKGROUND,
            );
        }
    }
    assert!(heat > 200, "only {heat} coloured cells");
}

#[test]
fn the_cursor_moves_over_tokens_and_layers() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is").key(KeyCode::Esc);
    assert_eq!(dashboard.app.focus, Focus::View);
    dashboard.keys("kk").key(KeyCode::Left);
    assert_eq!(dashboard.app.token, 18);
    assert!(screen(&dashboard).contains("·the · position 18 · layer 22 of 24"));
    dashboard.keys("g");
    assert!(screen(&dashboard).contains("The · position 0 · layer 22 of 24"));
    dashboard.keys("Gl");
    assert!(screen(&dashboard).contains("·ends. · position 20 · layer 23 of 24"));
    // m changes what the cells are coloured by.
    dashboard.keys("m");
    assert!(screen(&dashboard).contains("colour: size of the residual stream"));
    // Back to the prompt and typing goes there again.
    dashboard.keys("i!");
    assert_eq!(dashboard.app.prompt.text, "The capital of France is!");
}

#[test]
fn subtitles_list_the_words_of_every_token_and_every_layer_of_one() {
    let mut dashboard = Dashboard::mock();
    dashboard
        .ask("The capital of France is")
        .key(KeyCode::Esc)
        .keys("2");
    assert_eq!(dashboard.app.view, View::Subtitles);
    let screen1 = screen(&dashboard);
    assert!(screen1.contains("Subtitles · 4 words · both · words only"));
    // The token that came next is among a token's words, at the layer that wrote it: the mock writes
    // it from its last layers.
    assert!(
        line_with(&screen1, "  2 ·of").contains("·France₂"),
        "{screen1}"
    );
    assert!(screen1.contains("Every layer of ·ends. · then came <eos>"));
    assert!(screen1.contains("attention wrote") && screen1.contains("the MLP wrote"));
    // Fewer words, one sublayer, every token.
    dashboard.keys("--pa");
    let screen2 = screen(&dashboard);
    assert!(screen2.contains("Subtitles · 2 words · attention · every token"));
    // Another token: its layers replace the first one's.
    dashboard.keys("g");
    assert!(screen(&dashboard).contains("Every layer of The · then came ·capital"));
}

#[test]
fn without_the_write_lens_the_subtitles_say_how_to_get_it() {
    let mut dashboard = Dashboard::mock();
    dashboard.key(KeyCode::Esc).keys("w2i");
    dashboard.ask("Hello");
    let screen = screen(&dashboard);
    assert!(screen.contains("write lens off"));
    assert!(
        screen.contains("The write lens is off. Press w to turn it on"),
        "{screen}"
    );
}

#[test]
fn what_the_engine_cannot_do_is_said_in_its_words() {
    // The mock engine keeps no attention and attributes nothing: the views say so and nothing breaks.
    let mut dashboard = Dashboard::mock();
    dashboard
        .ask("Hello there")
        .key(KeyCode::Esc)
        .keys("3")
        .settle();
    assert!(screen(&dashboard).contains("this engine does not expose attention patterns"));
    dashboard.keys("4").settle();
    assert!(screen(&dashboard).contains("this engine cannot attribute a logit to its parts"));
    dashboard.keys("5");
    dashboard.key(KeyCode::Enter);
    assert!(screen(&dashboard)
        .contains("patching needs a clean prompt, a corrupted prompt and an answer"));
}

#[test]
fn changes_are_added_listed_and_removed() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("Hello there").key(KeyCode::Esc);
    dashboard.keys("z").settle();
    assert!(screen(&dashboard).contains("added: it applies to every request from now on"));
    dashboard.keys("Z").settle().keys("6").settle();
    let listed = screen(&dashboard);
    assert!(
        listed.contains("#1   scale sublayer · factor 0.0 · layer 23 · site attn out"),
        "{listed}"
    );
    assert!(listed.contains("#2   scale sublayer · factor 0.0 · layer 23 · site mlp out"));
    // They are the engine's, not the screen's: any client sees them.
    assert_eq!(dashboard.state.engine().interventions().len(), 2);
    dashboard.keys("d").settle();
    assert!(!screen(&dashboard).contains("#1 "));
    assert_eq!(dashboard.state.engine().interventions().len(), 1);
    dashboard.keys("c").settle();
    assert!(screen(&dashboard).contains("The model is unchanged."));
    assert!(dashboard.state.engine().interventions().is_empty());
}

#[test]
fn the_number_of_tokens_to_generate_is_typed() {
    let mut dashboard = Dashboard::mock();
    assert!(screen(&dashboard).contains("up to 16 tokens"));

    // From the prompt, ctrl+n takes the keyboard to the number: digits go there and not into the prompt.
    dashboard.keys("Hi");
    dashboard
        .app
        .key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL));
    assert_eq!(dashboard.app.focus, Focus::Tokens);
    assert!(screen(&dashboard).contains("how many tokens to generate: type a number"));
    dashboard.keys("4x0").key(KeyCode::Backspace).keys("8");
    assert!(line_with(&screen(&dashboard), "tokens ›").contains("up to 48"));
    dashboard.key(KeyCode::Enter);
    assert_eq!(
        (dashboard.app.max_tokens, dashboard.app.focus),
        (48, Focus::Prompt)
    );
    assert_eq!(dashboard.app.prompt.text, "Hi");
    assert!(screen(&dashboard).contains("up to 48 tokens"));

    // That many are asked for. The mock engine has 16 tokens to say, so fewer cut it short.
    dashboard.key(KeyCode::Enter).settle();
    assert!(screen(&dashboard).contains("16 tokens in"));
    dashboard
        .app
        .key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL));
    dashboard
        .keys("5")
        .key(KeyCode::Enter)
        .key(KeyCode::Enter)
        .settle();
    let answer = screen(&dashboard);
    let summary = line_with(&answer, "┌ Answer");
    assert!(
        summary.contains(" 5 tokens in") && summary.contains("length"),
        "{answer}"
    );

    // From a view it is n, and Esc leaves the number as it was.
    dashboard.key(KeyCode::Esc).keys("n7").key(KeyCode::Esc);
    assert_eq!(
        (dashboard.app.max_tokens, dashboard.app.focus),
        (5, Focus::View)
    );
    // More than the engine is asked for at once becomes the most, and the dashboard says so.
    dashboard.keys("n9999").key(KeyCode::Enter);
    assert_eq!(dashboard.app.max_tokens, 256);
    assert!(screen(&dashboard).contains("1 to 256 can be asked for"));
    dashboard.keys("n0").key(KeyCode::Enter);
    assert_eq!(dashboard.app.max_tokens, 1);
    // Nothing typed changes nothing.
    dashboard.keys("n").key(KeyCode::Enter);
    assert_eq!(dashboard.app.max_tokens, 1);

    // A click on the number does the same, and a click elsewhere keeps what was typed.
    click(&mut dashboard, "up to 1 tokens");
    assert_eq!(dashboard.app.focus, Focus::Tokens);
    dashboard.keys("12");
    click(&mut dashboard, "2 Subtitles");
    assert_eq!(
        (dashboard.app.max_tokens, dashboard.app.focus),
        (12, Focus::View)
    );
    assert_eq!(dashboard.app.view, View::Subtitles);
}

fn click<'a>(dashboard: &'a mut Dashboard, needle: &str) -> &'a mut Dashboard {
    dashboard.click(WIDTH, HEIGHT, needle)
}

#[test]
fn a_click_lands_on_what_the_screen_shows_there() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is");
    assert_eq!(dashboard.app.focus, Focus::Prompt);

    // A tab.
    click(&mut dashboard, "2 Subtitles");
    assert_eq!(dashboard.app.view, View::Subtitles);
    click(&mut dashboard, "1 Token flow");
    assert_eq!(dashboard.app.view, View::Flow);
    assert_eq!(
        dashboard.app.focus,
        Focus::Prompt,
        "a tab leaves the keyboard where it was"
    );

    // A token: the cursor goes there and the keyboard leaves the prompt, as it does for a click beside
    // a text box anywhere.
    click(&mut dashboard, "  2 ·of");
    assert_eq!((dashboard.app.token, dashboard.app.focus), (2, Focus::View));
    assert!(screen(&dashboard).contains("·of · position 2 · layer"));

    // A cell of the grid is a token at a layer visit.
    let (x, y) = dashboard.find(WIDTH, HEIGHT, "  4 ·is");
    let Some(Hit::Cell { token: 4, visit }) = dashboard.app.hit(x + 30, y) else {
        panic!(
            "no cell at {} {y}: {:?}",
            x + 30,
            dashboard.app.hit(x + 30, y)
        );
    };
    dashboard.click_at(x + 30, y);
    assert_eq!((dashboard.app.token, dashboard.app.visit()), (4, visit));
    let layer = dashboard.app.layer_of(visit);
    assert!(screen(&dashboard).contains(&format!("·is · position 4 · layer {layer} of 24")));
    // And its column header is the layer alone.
    let (_, header) = dashboard.find(WIDTH, HEIGHT, "  # token");
    dashboard.click_at(x + 20, header);
    assert_eq!(dashboard.app.token, 4);
    assert_ne!(dashboard.app.visit(), visit);

    // Held and dragged, the cursor follows; a tab passed over on the way is not pressed.
    let (x, y) = dashboard.find(WIDTH, HEIGHT, "  3 ·France");
    dashboard.mouse(MouseEventKind::Drag(MouseButton::Left), x, y);
    assert_eq!(dashboard.app.token, 3);
    let (x, y) = dashboard.find(WIDTH, HEIGHT, "4 Attribution");
    dashboard.mouse(MouseEventKind::Drag(MouseButton::Left), x, y);
    assert_eq!(dashboard.app.view, View::Flow);

    // The wheel walks the tokens, and the layers over the row of layers.
    let (x, y) = dashboard.find(WIDTH, HEIGHT, "  3 ·France");
    dashboard.mouse(MouseEventKind::ScrollDown, x, y);
    assert_eq!(dashboard.app.token, 4);
    let before = dashboard.app.visit();
    dashboard.mouse(MouseEventKind::ScrollUp, x + 20, header);
    assert_eq!(
        (dashboard.app.token, dashboard.app.visit()),
        (4, before - 1)
    );

    // A key named at the bottom of the screen is pressed by a click on its name.
    click(&mut dashboard, "m colour");
    assert!(screen(&dashboard).contains("colour: size of the residual stream"));

    // The prompt takes the keyboard back, and its settings are on its lower edge.
    click(&mut dashboard, "Prompt");
    assert_eq!(dashboard.app.focus, Focus::Prompt);
    click(&mut dashboard, "write lens on");
    assert!(!dashboard.app.writes && screen(&dashboard).contains("write lens off"));
    click(&mut dashboard, "›");
    assert!(screen(&dashboard).contains("up to 24 tokens"));
    click(&mut dashboard, "‹");
    assert!(screen(&dashboard).contains("up to 16 tokens"));
    assert_eq!(
        dashboard.app.focus,
        Focus::Prompt,
        "the settings do not take the keyboard"
    );
    assert_eq!(dashboard.app.prompt.text, "The capital of France is");
}

#[test]
fn the_subtitles_and_what_opens_over_the_dashboard_answer_to_the_mouse() {
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is");
    click(&mut dashboard, "2 Subtitles");

    // A word on a token's row is that token at the layer that wrote the word.
    click(&mut dashboard, "·France₂₂");
    assert_eq!(dashboard.app.token, 2);
    assert_eq!(dashboard.app.layer_of(dashboard.app.visit()), 22);
    assert!(screen(&dashboard).contains("Every layer of ·of · then came ·France"));
    // A row of the layers of that token is a layer.
    let (x, y) = dashboard.find(WIDTH, HEIGHT, "attention wrote");
    let Some(Hit::Visit(visit)) = dashboard.app.hit(x, y + 4) else {
        panic!(
            "no layer under the header: {:?}",
            dashboard.app.hit(x, y + 4)
        );
    };
    dashboard.click_at(x, y + 4);
    assert_eq!((dashboard.app.token, dashboard.app.visit()), (2, visit));
    // Over the layers the wheel walks the layers, over the tokens the tokens.
    dashboard.mouse(MouseEventKind::ScrollDown, x, y + 4);
    assert_eq!((dashboard.app.token, dashboard.app.visit()), (2, visit + 1));
    let (x, y) = dashboard.find(WIDTH, HEIGHT, "  2 ·of");
    dashboard.mouse(MouseEventKind::ScrollUp, x, y);
    assert_eq!((dashboard.app.token, dashboard.app.visit()), (1, visit + 1));

    // The model's name opens the list of models. Inside it a click on a model chooses it and a second
    // click switches to it, which for the model in use closes the list. A click beside the list closes it.
    click(&mut dashboard, "inkling-2-mini-mock");
    assert!(screen(&dashboard).contains("┌ Models "));
    click(&mut dashboard, "Models");
    assert!(
        dashboard.app.models.is_some(),
        "the list's own frame does nothing"
    );
    dashboard.click_at(0, 0);
    assert!(dashboard.app.models.is_none());
    assert_eq!(
        dashboard.app.view,
        View::Subtitles,
        "what is under the list is not pressed"
    );
    click(&mut dashboard, "inkling-2-mini-mock");
    click(&mut dashboard, "● inkling-2-mini-mock");
    assert!(dashboard.app.models.is_none());

    // The keys open from the bottom line and any click closes them, pressing nothing under them.
    click(&mut dashboard, "? keys");
    assert!(screen(&dashboard).contains("┌ Keys "));
    click(&mut dashboard, "1 Token flow");
    assert!(!screen(&dashboard).contains("┌ Keys "));
    assert_eq!(dashboard.app.view, View::Subtitles);

    // Changes: a click on a row chooses it, and the keys named below act on it.
    click(&mut dashboard, "1 Token flow");
    click(&mut dashboard, "z attention off").settle();
    click(&mut dashboard, "Z MLP off").settle();
    click(&mut dashboard, "6 Changes").settle();
    assert_eq!(dashboard.app.changes.len(), 2);
    let second = format!("#{}", dashboard.app.changes[1].id);
    click(&mut dashboard, &second);
    assert_eq!(dashboard.app.change, 1);
    click(&mut dashboard, "d remove").settle();
    assert_eq!(dashboard.app.changes.len(), 1);

    click(&mut dashboard, "q quit");
    assert!(dashboard.app.quit);
}

#[test]
fn the_list_of_models_and_the_keys_open_over_the_dashboard() {
    let mut dashboard = Dashboard::mock();
    dashboard.key(KeyCode::Esc).keys("o");
    let models = screen(&dashboard);
    assert!(models.contains("┌ Models ") && models.contains("● inkling-2-mini-mock in use"));
    // Keys go to the list while it is open: q closes it and quits nothing.
    dashboard.keys("q");
    assert!(!dashboard.app.quit && dashboard.app.models.is_none());
    dashboard.keys("?");
    assert!(screen(&dashboard).contains("┌ Keys "));
    dashboard.keys("x");
    assert!(!screen(&dashboard).contains("┌ Keys "));
    dashboard.keys("q");
    assert!(dashboard.app.quit);
}

#[test]
fn a_request_from_another_client_shows_up_too() {
    use std::ops::ControlFlow;
    let mut dashboard = Dashboard::mock();
    let engine = dashboard.state.engine();
    let prompt: Vec<u32> = engine
        .tokenize("From elsewhere")
        .unwrap()
        .iter()
        .map(|token| token.id)
        .collect();
    let events = dashboard.state.events().clone();
    let request = tl_api::GenerateRequest {
        request_id: "elsewhere".to_string(),
        prompt,
        max_new_tokens: 4,
        sampling: tl_api::Sampling::default(),
        stop_ids: engine.stop_ids(),
        lens: tl_api::LensOptions::default(),
    };
    engine
        .generate(&request, &mut |event| {
            let _ = events.send(event);
            ControlFlow::Continue(())
        })
        .unwrap();
    dashboard.settle();
    let screen = screen(&dashboard);
    assert!(
        line_with(&screen, "·elsewhere").contains("1 ·elsewhere"),
        "{screen}"
    );
    assert!(!dashboard.app.own);
}

#[test]
fn a_small_terminal_is_told_so_and_any_size_draws() {
    let dashboard = Dashboard::mock();
    assert!(dashboard
        .screen(50, 12)
        .contains("TensorLens needs 60 columns and 16 rows"));
    let mut dashboard = Dashboard::mock();
    dashboard.ask("The capital of France is").key(KeyCode::Esc);
    // Every view at sizes from the smallest allowed to a very wide one: nothing may panic on a width
    // or a height it did not expect.
    for keys in ["1", "2", "3", "4", "5", "6", "o"] {
        dashboard.keys(keys).settle();
        for (width, height) in [
            (60, 16),
            (61, 17),
            (80, 24),
            (97, 21),
            (104, 30),
            (110, 40),
            (240, 70),
        ] {
            let drawn = dashboard.screen(width, height);
            assert_eq!(drawn.lines().count(), height as usize);
        }
    }
}

/// On a real model: the views the mock cannot fill. Needs a Pythia-70m folder in `TL_PYTHIA_DIR`.
#[test]
fn on_a_real_model_attention_attribution_and_patching_are_drawn() {
    let Ok(folder) = std::env::var("TL_PYTHIA_DIR") else {
        eprintln!("skipped: TL_PYTHIA_DIR is not set");
        return;
    };
    let engine = tl_engine::load_engine(
        std::path::Path::new(&folder),
        tl_engine::EngineOptions::default(),
    )
    .expect("the model loads");
    let mut dashboard = Dashboard::on(engine);
    dashboard.app.max_tokens = 4;
    dashboard
        .ask("The Louvre is in the city of")
        .key(KeyCode::Esc);
    let flow = dashboard.screen(132, 36);
    assert!(flow.contains("TensorLens pythia-70m"));
    // Six layers leave room for words in the cells: the lens reads Paris before the last layer.
    assert!(flow.contains("layer 0") && flow.contains("layer 5"));
    assert!(line_with(&flow, "  7 ·of").contains("·Paris"), "{flow}");
    assert!(
        dashboard.app.generated().starts_with(" Paris"),
        "{:?}",
        dashboard.app.generated()
    );

    // Subtitles: the token before the answer has the answer among its words, in gold.
    dashboard.keys("gjjjjjjj2");
    assert_eq!(dashboard.app.token, 7);
    let subtitles = dashboard.screen(132, 36);
    assert!(
        subtitles.contains("Every layer of ·of · then came ·Paris"),
        "{subtitles}"
    );

    // Attention: every head of the cursor's layer over the tokens before, each row of weights a share.
    dashboard.keys("3").settle();
    let attention = dashboard.screen(132, 36);
    assert!(
        attention.contains("Attention · layer 5 · what ·of at position 7 read from"),
        "{attention}"
    );
    assert!(
        attention.contains("Head 0 of layer 5")
            && attention.contains("The tokens it read most from")
    );
    let pattern = dashboard
        .app
        .attention
        .value
        .as_ref()
        .expect("an attention pattern");
    assert_eq!((pattern.heads, pattern.sources, pattern.queries), (8, 8, 1));
    let total: f32 = pattern.weights[..8].iter().sum();
    assert!((total - 1.0).abs() < 1e-3, "head 0 reads {total} in all");
    dashboard.keys("..");
    assert!(dashboard.screen(132, 36).contains("Head 2 of layer 5"));

    // Attribution: the parts add up to the logit.
    dashboard.keys("4").settle();
    let attribution = dashboard.screen(132, 36);
    assert!(
        attribution.contains("Direct logit attribution · what pushed ·Paris after ·of"),
        "{attribution}"
    );
    let parts = dashboard
        .app
        .attribution
        .value
        .as_ref()
        .expect("an attribution");
    let sum = parts.embed
        + parts.constant
        + parts.other
        + parts.attn.iter().sum::<f32>()
        + parts.mlp.iter().sum::<f32>();
    assert!(
        (sum - parts.total).abs() < 0.05 * parts.total.abs().max(1.0),
        "{sum} against {}",
        parts.total
    );

    // Switching a head off from here is a change to the model, and the attribution is measured again.
    dashboard.keys("x").settle();
    assert_eq!(dashboard.state.engine().interventions().len(), 1);
    dashboard.keys("6").settle();
    assert!(dashboard
        .screen(132, 36)
        .contains("scale head · factor 0.0 · head 2 · layer 5"));
    dashboard.keys("c").settle();

    // Patching: two prompts that differ in one name, and the name as the answer.
    dashboard.keys("5e");
    assert_eq!(
        dashboard.app.patch.fields[0].text,
        "The Louvre is in the city of"
    );
    dashboard.key(KeyCode::Char('u')); // typed into the field, not taken as a key of the view
    for _ in 0..40 {
        dashboard.key(KeyCode::Backspace);
    }
    dashboard.keys("When Mary and John went to the store, John gave a drink to");
    dashboard
        .key(KeyCode::Down)
        .keys("When Mary and John went to the store, Mary gave a drink to");
    dashboard.key(KeyCode::Down).keys(" Mary");
    dashboard.key(KeyCode::Down).keys(" John");
    dashboard.key(KeyCode::Enter).settle();
    let patching = dashboard.screen(132, 36);
    assert!(patching.contains("residual stream · exact"), "{patching}");
    assert!(patching.contains("logit of ·Mary minus ·John"));
    // Putting the clean run's stream in at the one token that differs brings the whole answer back.
    assert!(
        line_with(&patching, "    0  ").contains("+1.00"),
        "{patching}"
    );
    let sweep = dashboard.app.patch.result.as_ref().unwrap();
    assert_eq!(sweep.grids.len(), 4);
    dashboard.key(KeyCode::Esc).keys("sss");
    assert!(dashboard
        .screen(132, 36)
        .contains("attention heads · exact"));
}
