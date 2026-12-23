// SPDX-License-Identifier: LGPL-2.1-or-later
//! Repository policy checks: layering and `unsafe` (SPECS §5, CLAUDE.md rules 1–2) and
//! the porting ledger `PORTING.toml` (rule 11).

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::Deserialize;

use crate::util::{Ctx, Res, read, rust_files};
use crate::vendors;

/// Crates that may contain `unsafe` (CLAUDE.md rule 2).
const UNSAFE_ALLOWED: [&str; 6] =
    ["gmx-simd", "gmx-accel", "gmx-kernel", "gmx-ffi", "gmx-comm", "gmx-oracle"];

/// Dependencies that L0–L2 crates must not have: async runtimes, network, UI.
const LOW_LAYER_DENY: [&str; 12] = [
    "tokio",
    "async-std",
    "smol",
    "hyper",
    "reqwest",
    "axum",
    "tonic",
    "tauri",
    "ratatui",
    "crossterm",
    "wgpu",
    "winit",
];

/// The one low crate that the driver of graphics cards belongs to (SPECS §5.2, ADR 0012).
const DRIVER: (&str, &str) = ("gmx-accel", "wgpu");

/// A crate's position: a numbered layer, or outside the layering (test or tool crates,
/// which nothing in the product may depend on).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layer {
    Numbered(i64),
    Test,
    Tool,
}

struct CrateInfo {
    name: String,
    dir: PathBuf,
    layer: Layer,
    deps: Vec<String>,
}

fn crate_info(dir: PathBuf) -> Res<CrateInfo> {
    let path = dir.join("Cargo.toml");
    let doc: toml::Table =
        toml::from_str(&read(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    let package = doc.get("package").and_then(toml::Value::as_table);
    let name = package
        .and_then(|p| p.get("name"))
        .and_then(toml::Value::as_str)
        .ok_or_else(|| format!("{}: no package.name", path.display()))?
        .to_owned();
    let layer = package
        .and_then(|p| p.get("metadata"))
        .and_then(|m| m.get("gromacs-rs"))
        .and_then(|g| g.get("layer"));
    let layer = match layer {
        Some(toml::Value::Integer(n)) if (0..=6).contains(n) => Layer::Numbered(*n),
        Some(toml::Value::String(s)) if s == "test" => Layer::Test,
        Some(toml::Value::String(s)) if s == "tool" => Layer::Tool,
        _ => {
            return Err(format!(
                "{}: package.metadata.gromacs-rs.layer must be 0..6, \"test\" or \"tool\"",
                path.display()
            ));
        }
    };
    let deps = doc
        .get("dependencies")
        .and_then(toml::Value::as_table)
        .map(|t| t.keys().cloned().collect())
        .unwrap_or_default();
    Ok(CrateInfo { name, dir, layer, deps })
}

fn workspace_crates(ctx: &Ctx) -> Res<Vec<CrateInfo>> {
    let mut out = Vec::new();
    for group in ["crates", "apps"] {
        let dir = ctx.root.join(group);
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.join("Cargo.toml").exists() {
                out.push(crate_info(path)?);
            }
        }
    }
    out.push(crate_info(ctx.root.join("xtask"))?);
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

/// Layering and `unsafe` policy.
pub(crate) fn layers(ctx: &Ctx) -> Res {
    let crates = workspace_crates(ctx)?;
    let by_name: BTreeMap<&str, Layer> =
        crates.iter().map(|c| (c.name.as_str(), c.layer)).collect();
    let mut errors = Vec::new();
    for c in &crates {
        for dep in &c.deps {
            if let Layer::Numbered(own) = c.layer
                && own <= 2
                && LOW_LAYER_DENY.contains(&dep.as_str())
                && (c.name.as_str(), dep.as_str()) != DRIVER
            {
                errors.push(format!("{} (L{own}) must not depend on {dep}", c.name));
            }
            let Some(&dep_layer) = by_name.get(dep.as_str()) else { continue };
            match (c.layer, dep_layer) {
                (Layer::Numbered(own), Layer::Numbered(other)) if other > own => {
                    errors.push(format!("{} (L{own}) depends on {dep} (L{other})", c.name));
                }
                (Layer::Numbered(_), Layer::Test | Layer::Tool) => {
                    errors.push(format!("{} depends on the non-product crate {dep}", c.name));
                }
                _ => {}
            }
        }
        // `unsafe` policy: every other crate forbids it at the crate root.
        if !UNSAFE_ALLOWED.contains(&c.name.as_str()) {
            let roots = [c.dir.join("src/lib.rs"), c.dir.join("src/main.rs")];
            let forbids = roots
                .iter()
                .filter_map(|p| std::fs::read_to_string(p).ok())
                .any(|s| s.contains("#![forbid(unsafe_code)]"));
            if !forbids {
                errors.push(format!("{} lacks #![forbid(unsafe_code)]", c.name));
            }
        }
    }
    for c in &crates {
        println!("{:<14} {:?}", c.name, c.layer);
    }
    if errors.is_empty() {
        println!("layers: {} crates, no violation", crates.len());
        Ok(())
    } else {
        Err(format!("layering violations:\n  {}", errors.join("\n  ")))
    }
}

#[derive(Deserialize)]
struct Ledger {
    upstream: Upstream,
    #[serde(default)]
    item: Vec<Item>,
}

#[derive(Deserialize)]
struct Upstream {
    commit: String,
}

#[derive(Deserialize)]
struct Item {
    rust: String,
    upstream: Vec<String>,
    symbols: Vec<String>,
    tolerance: String,
    status: String,
    #[serde(default)]
    tests: Vec<String>,
}

const STATUSES: [&str; 3] = ["ported", "verified", "reviewed"];
const TOLERANCES: [&str; 6] = ["T0", "T1", "T2", "T3", "T4", "T5"];

/// `PORTING.toml` against the sources: every ported file is listed, every listed file
/// exists (on both sides), and a verified item names its tests.
pub(crate) fn porting(ctx: &Ctx) -> Res {
    let path = ctx.root.join("PORTING.toml");
    let ledger: Ledger = toml::from_str(&read(&path)?).map_err(|e| format!("PORTING.toml: {e}"))?;
    let mut errors = Vec::new();
    let pinned = vendors::gromacs_commit(ctx)?;
    if ledger.upstream.commit != pinned {
        errors.push(format!(
            "upstream.commit {} differs from vendors.toml {pinned}",
            ledger.upstream.commit
        ));
    }
    let short = &pinned[..8.min(pinned.len())];
    let upstream_root = ctx.oracle_src();
    let have_upstream = upstream_root.join("src/gromacs").is_dir();

    for item in &ledger.item {
        let file = ctx.root.join(&item.rust);
        match std::fs::read_to_string(&file) {
            Err(_) => errors.push(format!("{}: listed but missing", item.rust)),
            Ok(text) => {
                if !text.contains("Ported from:") || !text.contains(short) {
                    errors.push(format!("{}: no `Ported from: … @ {short}` header", item.rust));
                }
                if !text.contains("LGPL-2.1") && !text.contains("Lesser General Public License") {
                    errors.push(format!("{}: no LGPL licence notice", item.rust));
                }
            }
        }
        if item.upstream.is_empty() || item.symbols.is_empty() {
            errors.push(format!("{}: upstream and symbols must not be empty", item.rust));
        }
        if have_upstream {
            for u in &item.upstream {
                if !upstream_root.join(u).is_file() {
                    errors.push(format!(
                        "{}: upstream file {u} does not exist at {short}",
                        item.rust
                    ));
                }
            }
        }
        if !STATUSES.contains(&item.status.as_str()) {
            errors.push(format!("{}: status must be one of {STATUSES:?}", item.rust));
        }
        if !TOLERANCES.contains(&item.tolerance.as_str()) {
            errors.push(format!("{}: tolerance must be one of {TOLERANCES:?}", item.rust));
        }
        if item.status != "ported" && item.tests.is_empty() {
            errors.push(format!("{}: status {} needs tests", item.rust, item.status));
        }
        for t in &item.tests {
            if !ctx.root.join(t).is_file() {
                errors.push(format!("{}: test file {t} does not exist", item.rust));
            }
        }
    }

    // Every source file that says it is ported must be in the ledger.
    let mut sources = Vec::new();
    rust_files(&ctx.root.join("crates"), &mut sources)?;
    for file in sources {
        let rel =
            file.strip_prefix(&ctx.root).unwrap_or(&file).to_string_lossy().replace('\\', "/");
        let ported = read(&file)?.lines().take(60).any(|l| l.starts_with("// Ported from:"));
        if ported && !ledger.item.iter().any(|i| i.rust == rel) {
            errors.push(format!("{rel}: has a `Ported from:` header but no PORTING.toml entry"));
        }
    }

    if errors.is_empty() {
        let verified = ledger.item.iter().filter(|i| i.status != "ported").count();
        println!(
            "porting: {} items ({verified} verified){}",
            ledger.item.len(),
            if have_upstream { "" } else { "; upstream tree absent, paths not checked" }
        );
        Ok(())
    } else {
        Err(format!("PORTING.toml problems:\n  {}", errors.join("\n  ")))
    }
}
