use std::path::PathBuf;

/// Locates `native/assets/` cleanly whether launched via `cargo run`,
/// double-clicking `native/target/debug/dead-sector-lazarus.exe` in Windows Explorer,
/// or invoking `--parity-check` from the repo root.
pub fn resolve_assets_dir() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            if let Some(d) = cur {
                candidates.push(d.join("assets"));
                candidates.push(d.join("native").join("assets"));
                cur = d.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.as_path());
        for _ in 0..3 {
            if let Some(d) = cur {
                candidates.push(d.join("assets"));
                candidates.push(d.join("native").join("assets"));
                cur = d.parent();
            } else {
                break;
            }
        }
    }
    for c in candidates {
        if c.join("maps").join("facility_lazarus.json").exists() {
            return c;
        }
    }
    PathBuf::from("assets")
}
