use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DetokError {
    #[error("tokenizer produced invalid UTF-8 at byte {valid_up_to}")]
    InvalidUtf8 { valid_up_to: usize },
    #[error("tokenizer stream ended with an incomplete UTF-8 sequence ({remaining} byte(s))")]
    IncompleteUtf8 { remaining: usize },
}

/// Incremental UTF-8 decoder for token byte strings.
///
/// A token may end in the middle of a multi-byte code point. Only the valid
/// prefix is emitted; the incomplete suffix is retained for the next token.
#[derive(Debug, Default)]
pub struct IncrementalDetok {
    pending: Vec<u8>,
}

impl IncrementalDetok {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append token bytes and return the longest newly valid UTF-8 prefix.
    /// `Ok(None)` means that more bytes are required before text can be emitted.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Option<String>, DetokError> {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                Ok(Some(text))
            }
            Err(error) if error.error_len().is_none() => {
                let valid_up_to = error.valid_up_to();
                if valid_up_to == 0 {
                    return Ok(None);
                }
                // `valid_up_to` is guaranteed to delimit valid UTF-8 by
                // `Utf8Error`; avoid a second unchecked conversion anyway.
                let text = std::str::from_utf8(&self.pending[..valid_up_to])
                    .map_err(|_| DetokError::InvalidUtf8 { valid_up_to })?
                    .to_owned();
                self.pending.drain(..valid_up_to);
                Ok(Some(text))
            }
            Err(error) => Err(DetokError::InvalidUtf8 {
                valid_up_to: error.valid_up_to(),
            }),
        }
    }

    /// Verify that no partial code point remains at the end of generation.
    pub fn finish(&mut self) -> Result<(), DetokError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(DetokError::IncompleteUtf8 {
                remaining: self.pending.len(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_split_multibyte_characters() {
        let mut detok = IncrementalDetok::new();
        assert_eq!(detok.push(b"A").unwrap(), Some("A".to_string()));
        assert_eq!(detok.push(&[0xf0, 0x9f]).unwrap(), None);
        assert_eq!(detok.push(&[0x9a]).unwrap(), None);
        assert_eq!(detok.push(&[0x80, b'!']).unwrap(), Some("🚀!".to_string()));
        detok.finish().unwrap();
    }

    #[test]
    fn emits_valid_prefix_before_incomplete_suffix() {
        let mut detok = IncrementalDetok::new();
        assert_eq!(detok.push(&[b'a', 0xc3]).unwrap(), Some("a".to_string()));
        assert_eq!(detok.push(&[0xa9]).unwrap(), Some("é".to_string()));
        detok.finish().unwrap();
    }

    #[test]
    fn rejects_invalid_or_truncated_utf8() {
        let mut detok = IncrementalDetok::new();
        assert!(matches!(
            detok.push(&[0xff]),
            Err(DetokError::InvalidUtf8 { .. })
        ));

        let mut detok = IncrementalDetok::new();
        assert_eq!(detok.push(&[0xc3]).unwrap(), None);
        assert!(matches!(
            detok.finish(),
            Err(DetokError::IncompleteUtf8 { remaining: 1 })
        ));
    }
}
