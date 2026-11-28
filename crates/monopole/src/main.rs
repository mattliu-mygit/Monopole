//! Monopole's single binary. No action is cut over yet: `bin/monopole` still runs every action
//! through Python, and switches one action at a time as each phase ports it.

fn main() {
    eprintln!("monopole: no action is served by the Rust binary yet; use bin/monopole");
    std::process::exit(2);
}
