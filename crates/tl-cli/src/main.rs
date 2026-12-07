//! `tensorlens` — the command line front door.
//!
//! Today it can serve the mock engine, which is enough to build and exercise the server and the dashboard. The
//! real engine is wired in by the engine team.

use clap::{Parser, Subcommand};
use std::process::ExitCode;
use std::sync::Arc;
use tl_server::{serve, ServerConfig, DEFAULT_HOST, DEFAULT_PORT};

#[derive(Parser)]
#[command(
    name = "tensorlens",
    version,
    about = "Watch and change a model while it runs"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the HTTP API, the live lens feed and the dashboard.
    Serve {
        /// Serve the deterministic mock engine instead of a real model.
        #[arg(long)]
        mock: bool,
        /// Address to bind.
        #[arg(long, default_value = DEFAULT_HOST)]
        host: String,
        /// Port to bind.
        #[arg(long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Require this key on every route. Also read from TENSORLENS_API_KEY.
        ///
        /// A blank value (including an empty TENSORLENS_API_KEY in a .env file) is no key at all, so an
        /// explicit --api-key with nothing in it is still an error but the environment cannot stop a loopback
        /// server from starting.
        #[arg(long, value_parser = clap::builder::NonEmptyStringValueParser::new())]
        api_key: Option<String>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::Serve {
            mock,
            host,
            port,
            api_key,
        } => {
            if !mock {
                eprintln!("the real engine is not wired in yet");
                return ExitCode::from(2);
            }
            let config = ServerConfig {
                host,
                port,
                api_key: resolve_key(api_key, std::env::var("TENSORLENS_API_KEY").ok()),
            };
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    eprintln!("cannot start the async runtime: {error}");
                    return ExitCode::FAILURE;
                }
            };
            runtime.block_on(async move {
                tracing_subscriber::fmt()
                    .with_env_filter(
                        tracing_subscriber::EnvFilter::try_from_default_env()
                            .unwrap_or_else(|_| "tl_server=info,tensorlens=info".into()),
                    )
                    .init();
                let engine = Arc::new(tl_server::mock::MockEngine::new());
                let address = config.bind_addr();
                match serve(engine, config).await {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(error) => {
                        eprintln!("tensorlens cannot serve on {address}: {error}");
                        ExitCode::FAILURE
                    }
                }
            })
        }
    }
}

/// The key in force: the flag wins, then the environment. A blank value from either is no key at all, so the
/// non-loopback check still applies (and `export TENSORLENS_API_KEY=` does not stop a loopback server).
fn resolve_key(flag: Option<String>, environment: Option<String>) -> Option<String> {
    flag.or(environment)
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blank_key_from_the_environment_is_no_key() {
        assert_eq!(resolve_key(None, Some(String::new())), None);
        assert_eq!(resolve_key(None, Some("   ".to_string())), None);
        assert_eq!(
            resolve_key(None, Some("  secret ".to_string())),
            Some("secret".to_string())
        );
        assert_eq!(resolve_key(None, None), None);
    }

    #[test]
    fn the_flag_beats_the_environment() {
        assert_eq!(
            resolve_key(Some("flag".to_string()), Some("env".to_string())),
            Some("flag".to_string())
        );
        assert_eq!(resolve_key(Some("  ".to_string()), None), None);
    }

    #[test]
    fn cli_parses_serve_mock() {
        let cli = Cli::try_parse_from(["tensorlens", "serve", "--mock"]);
        assert!(cli.is_ok());
    }

    #[test]
    fn cli_rejects_unknown_command() {
        assert!(Cli::try_parse_from(["tensorlens", "dance"]).is_err());
    }

    #[test]
    fn cli_refuses_an_empty_api_key() {
        assert!(Cli::try_parse_from(["tensorlens", "serve", "--mock", "--api-key", ""]).is_err());
        let parsed = Cli::try_parse_from(["tensorlens", "serve", "--mock", "--api-key", "secret"]);
        assert!(parsed.is_ok());
    }
}
