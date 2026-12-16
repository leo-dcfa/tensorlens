# Source this from the repo root: puts the project-local Rust toolchain (.toolchain/, git-ignored) on PATH,
# and Zig if it is there (.toolchain/zig, only needed to build libghostty-vt for the `ghostty` feature).
# Nothing is installed outside this folder.
_tl_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export RUSTUP_HOME="$_tl_root/.toolchain/rustup"
export CARGO_HOME="$_tl_root/.toolchain/cargo"
export PATH="$CARGO_HOME/bin:$PATH"
[ -x "$_tl_root/.toolchain/zig/zig" ] && export PATH="$_tl_root/tools/ghostty:$PATH"
unset _tl_root
