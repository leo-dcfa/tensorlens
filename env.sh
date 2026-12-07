# Source this from the repo root: puts the project-local Rust toolchain (.toolchain/, git-ignored) on PATH.
# Nothing is installed outside this folder.
_tl_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export RUSTUP_HOME="$_tl_root/.toolchain/rustup"
export CARGO_HOME="$_tl_root/.toolchain/cargo"
export PATH="$CARGO_HOME/bin:$PATH"
unset _tl_root
