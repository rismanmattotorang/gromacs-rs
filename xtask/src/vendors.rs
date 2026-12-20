// SPDX-License-Identifier: LGPL-2.1-or-later
//! Pinned reference sources (`vendors/vendors.toml`).

use std::path::Path;

use serde::Deserialize;

use crate::util::{Ctx, Res, capture, read, run};

#[derive(Deserialize)]
struct Manifest {
    vendor: Vec<Vendor>,
}

#[derive(Deserialize)]
pub(crate) struct Vendor {
    pub(crate) name: String,
    url: String,
    pub(crate) commit: String,
    #[serde(default)]
    required: bool,
    #[serde(default)]
    private: bool,
    #[allow(dead_code)]
    #[serde(default)]
    branch: Option<String>,
}

pub(crate) fn manifest(ctx: &Ctx) -> Res<Vec<Vendor>> {
    let path = ctx.root.join("vendors/vendors.toml");
    let manifest: Manifest =
        toml::from_str(&read(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(manifest.vendor)
}

/// The pinned commit of the oracle source.
pub(crate) fn gromacs_commit(ctx: &Ctx) -> Res<String> {
    manifest(ctx)?
        .into_iter()
        .find(|v| v.name == "gromacs")
        .map(|v| v.commit)
        .ok_or_else(|| "vendors.toml has no entry named gromacs".to_owned())
}

fn head(dir: &Path) -> Option<String> {
    capture(dir, "git", &["rev-parse", "HEAD"]).ok().map(|s| s.trim().to_owned())
}

/// Fetch the named vendors (default: the required ones; `--all`: every public one) at
/// their pinned commits, as shallow checkouts.
pub(crate) fn fetch(ctx: &Ctx, args: &[&str]) -> Res {
    let all = args.contains(&"--all");
    let names: Vec<&str> = args.iter().copied().filter(|a| !a.starts_with("--")).collect();
    let vendors = manifest(ctx)?;
    if let Some(unknown) = names.iter().find(|n| !vendors.iter().any(|v| v.name == **n)) {
        return Err(format!("no vendor named {unknown} in vendors.toml"));
    }
    for v in &vendors {
        let wanted = if names.is_empty() {
            v.required || (all && !v.private)
        } else {
            names.contains(&v.name.as_str())
        };
        if !wanted {
            continue;
        }
        let dir = ctx.root.join("vendors").join(&v.name);
        if head(&dir).as_deref() == Some(v.commit.as_str()) {
            println!("{:<24} up to date at {}", v.name, &v.commit[..8.min(v.commit.len())]);
            continue;
        }
        println!("{:<24} fetching {}", v.name, v.commit);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        if !dir.join(".git").exists() {
            run(&dir, "git", &["init", "--quiet"], &[])?;
            run(&dir, "git", &["remote", "add", "origin", &v.url], &[])?;
        }
        run(&dir, "git", &["fetch", "--quiet", "--depth", "1", "origin", &v.commit], &[])?;
        run(&dir, "git", &["checkout", "--quiet", "--detach", "FETCH_HEAD"], &[])?;
    }
    Ok(())
}

/// Report each vendor directory against its pin.
pub(crate) fn status(ctx: &Ctx) -> Res {
    let mut drift = 0;
    for v in manifest(ctx)? {
        let dir = ctx.root.join("vendors").join(&v.name);
        let state = match head(&dir) {
            _ if !dir.join(".git").exists() => "absent",
            Some(h) if h == v.commit => "pinned",
            _ => {
                drift += 1;
                "DRIFT"
            }
        };
        println!("{:<24} {state}", v.name);
    }
    if drift == 0 {
        Ok(())
    } else {
        Err(format!("{drift} vendor checkout(s) differ from vendors.toml"))
    }
}
