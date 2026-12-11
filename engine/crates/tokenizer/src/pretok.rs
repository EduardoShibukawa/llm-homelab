use anyhow::{Context, Result};
use fancy_regex::Regex;

#[derive(Debug, Clone)]
pub struct PreTokenizer {
    re: Regex,
}

impl PreTokenizer {
    pub fn new(pat_str: &str) -> Result<Self> {
        let re = Regex::new(pat_str).context("compile pretokenizer regex")?;
        Ok(Self { re })
    }

    pub fn find_matches<'a>(&self, text: &'a str) -> Result<Vec<&'a str>> {
        let mut out = Vec::new();
        for m in self.re.find_iter(text) {
            let m = m.context("regex match error")?;
            out.push(m.as_str());
        }
        Ok(out)
    }
}
