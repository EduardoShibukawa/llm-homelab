pub mod metal;
pub fn scaffold_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scaffold_smoke() {
        assert!(scaffold_ready());
    }
}
