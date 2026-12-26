//! ARQ3 — guardas de camada (ADR 006).
//!
//! Falha se uma camada inferior importar uma camada superior.
#![cfg(target_os = "macos")]

use std::fs;
use std::path::PathBuf;

fn src(file: &str) -> String {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::read_to_string(root.join("src").join(file)).unwrap_or_else(|e| panic!("{file}: {e}"))
}

fn assert_no_import(file: &str, forbidden: &[&str]) {
    let text = src(file);
    // Ignora módulo de testes interno (pode precisar de wiring de runtime para smoke tests).
    let prod = text.split("#[cfg(test)]").next().unwrap_or(&text);
    for (i, line) in prod.lines().enumerate() {
        let t = line.trim();
        if t.starts_with("//") || t.starts_with("/*") || t.starts_with("*") {
            continue;
        }
        for f in forbidden {
            assert!(
                !line.contains(f),
                "{file}:{}: import de camada superior proibido `{f}`: {}",
                i + 1,
                t
            );
        }
    }
}

fn kernel_files() -> Vec<String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    for e in fs::read_dir(&root).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with("k_") && name.ends_with(".rs") {
            out.push(name);
        }
    }
    out.sort();
    out
}

fn block_files() -> Vec<String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = Vec::new();
    for e in fs::read_dir(&root).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with("blk_") && name.ends_with(".rs") {
            out.push(name);
        }
    }
    out.sort();
    out
}

#[test]
fn kernels_do_not_import_upper_layers() {
    let forbidden = [
        "crate::blk_",
        "crate::plan::",
        "crate::plan;",
        "crate::verify",
        "crate::spec",
        "crate::prefill",
        "crate::mtp",
        "crate::metal_engine",
    ];
    let files = kernel_files();
    assert!(!files.is_empty(), "nenhum k_*.rs encontrado");
    for f in files {
        assert_no_import(&f, &forbidden);
    }
}

#[test]
fn blocks_do_not_import_upper_layers() {
    let forbidden = [
        "crate::plan::",
        "crate::plan;",
        "crate::verify",
        "crate::spec",
        "crate::prefill",
        "crate::mtp",
        "crate::metal_engine",
    ];
    let files = block_files();
    assert!(!files.is_empty(), "nenhum blk_*.rs encontrado");
    for f in files {
        assert_no_import(&f, &forbidden);
    }
}

#[test]
fn plan_does_not_import_runtime_or_strategies() {
    // plan/ é camada de planos: não consulta runtime nem estratégias.
    let plan_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/plan");
    let mut files: Vec<String> = fs::read_dir(&plan_dir)
        .expect("ler src/plan/")
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.ends_with(".rs").then(|| format!("plan/{name}"))
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "nenhum plan/*.rs encontrado");
    for rel in files {
        let text = src(&rel);
        // Ignora o módulo de testes interno (ele pode usar runtime para smoke tests).
        let prod = text.split("#[cfg(test)]").next().unwrap_or(&text);
        for (i, line) in prod.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("//") {
                continue;
            }
            for f in [
                "crate::metal_engine",
                "crate::verify",
                "crate::spec::",
                "crate::prefill",
                "crate::mtp",
            ] {
                assert!(
                    !t.contains(f),
                    "{rel}:{}: import de camada superior proibido `{f}`: {t}",
                    i + 1
                );
            }
        }
    }
}

#[test]
fn strategies_do_not_import_runtime() {
    // Estratégias não importam o módulo runtime `metal_engine` (ADR 006 / ARQ3).
    // MetalEngine é reexportado em crate root para borda de tipo.
    let forbidden = ["crate::metal_engine::", "crate::metal_engine;"];
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = vec![
        "verify/state.rs".to_string(),
        "verify/mod.rs".to_string(),
        "verify/weights.rs".to_string(),
        "verify/result.rs".to_string(),
        "verify/kernels.rs".to_string(),
        "prefill.rs".to_string(),
        "mtp.rs".to_string(),
    ];
    for e in fs::read_dir(root.join("spec")).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().to_string();
        if name.ends_with(".rs") {
            files.push(format!("spec/{name}"));
        }
    }
    for f in files {
        let p = root.join(&f);
        if !p.exists() {
            continue;
        }
        assert_no_import(&f, &forbidden);
    }
}
