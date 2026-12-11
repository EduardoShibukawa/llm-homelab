pub mod bpe;
pub mod chat;
pub mod core;
pub mod pretok;
pub mod pyjson;
pub mod toolcall;
pub mod vocab;

pub use core::Tokenizer;

pub fn scaffold_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::scaffold_ready;

    #[test]
    fn scaffold_smoke() {
        assert!(scaffold_ready());
    }
}
