//! Token counting for model-specific judging capacity (`judges/tokens.py`).
//!
//! Python encodes with `disallowed_special=()`, so special tokens such as `<|endoftext|>` count
//! as plain text, and `o200k_harmony` has `o200k_base`'s ranks and pattern: both count as
//! `o200k_base`'s ordinary encoding (the golden corpus checks this).

use std::sync::LazyLock;

use tiktoken_rs::CoreBPE;

/// The token counters a judge can name.
pub const TOKEN_COUNTERS: [&str; 3] = ["utf8_bytes_div_3", "o200k_base", "o200k_harmony"];

static O200K: LazyLock<CoreBPE> =
    LazyLock::new(|| tiktoken_rs::o200k_base().expect("o200k_base's ranks load"));

/// `text`'s token count under `counter`, or None for an unknown counter.
pub fn count_tokens(text: &str, counter: &str) -> Option<usize> {
    if text.is_empty() {
        return TOKEN_COUNTERS.contains(&counter).then_some(0);
    }
    match counter {
        "utf8_bytes_div_3" => Some(text.len().div_ceil(3)),
        "o200k_base" | "o200k_harmony" => Some(O200K.encode_ordinary(text).len()),
        _ => None,
    }
}
