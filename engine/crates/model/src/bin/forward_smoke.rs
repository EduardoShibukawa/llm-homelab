use anyhow::{Context, Result};
use model::real_forward::forward_one_lowmem;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut pack = None;
    let mut token: usize = 0;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pack" => pack = Some(PathBuf::from(args.next().context("--pack value")?)),
            "--token" => token = args.next().context("--token value")?.parse()?,
            _ => {}
        }
    }
    let pack = pack.context("--pack required")?;
    let (logits, best) = forward_one_lowmem(&pack, token)?;
    println!(
        "{{\"vocab\":{},\"best\":{},\"logit\":{}}}",
        logits.len(),
        best,
        logits[best]
    );
    Ok(())
}
