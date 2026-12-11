pub mod metrics;
pub mod npy;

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
