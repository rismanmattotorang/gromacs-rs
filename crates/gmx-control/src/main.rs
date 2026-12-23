// SPDX-License-Identifier: LGPL-2.1-or-later
//! The server `gmx-control`.

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use gmx_control::runner::Runner;
use gmx_control::store::Store;
use gmx_control::{ControlError, ControlResult, server};

const USAGE: &str = "\
Usage: gmx-control --store DIR [--gmx PROGRAM] [--listen 127.0.0.1:8790] [--jobs N]
                   [--packs DIR]

Runs simulations and tells other programs about them over HTTP.

  --store DIR     where jobs and files are kept; DIR/token is what clients must show
  --gmx PROGRAM   the program that runs jobs; the one next to gmx-control if not given
  --listen ADDR   address on this machine
  --jobs N        jobs that run at the same time (1)
  --packs DIR     the workflow packs to serve; `packs/` here or beside the program if not
                  given. A pack that does not hold together stops the server, with its
                  file named.

Built with the feature `studio`, the same address serves the Studio front end, and the
address to open in a browser (with the token) is printed at startup.
";

struct Options {
    store: PathBuf,
    gmx: Option<PathBuf>,
    listen: SocketAddr,
    jobs: usize,
    packs: Option<PathBuf>,
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let (mut store, mut gmx, mut packs) = (None, None, None);
    let (mut listen, mut jobs) = (SocketAddr::from(([127, 0, 0, 1], 8790)), 1);
    while let Some(arg) = args.next() {
        let value = args.next().ok_or_else(|| format!("{arg} needs a value"))?;
        let wrong = || format!("{arg}: cannot use {value}");
        match arg.as_str() {
            "--store" => store = Some(PathBuf::from(&value)),
            "--gmx" => gmx = Some(PathBuf::from(&value)),
            "--packs" => packs = Some(PathBuf::from(&value)),
            "--listen" => listen = value.parse().map_err(|_| wrong())?,
            "--jobs" => {
                jobs = value.parse().ok().filter(|&n| n > 0).ok_or_else(wrong)?;
            }
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    Ok(Options { store: store.ok_or("--store is missing")?, gmx, listen, jobs, packs })
}

fn serve(options: Options) -> ControlResult<()> {
    let internal = |e: std::io::Error| ControlError::Internal(e.to_string());
    let gmx = match options.gmx {
        Some(gmx) => gmx,
        None => std::env::current_exe().map_err(internal)?.with_file_name("gmx"),
    };
    let store = Arc::new(Store::open(&options.store)?);
    let store_token = store.token().ok();
    let runner = Arc::new(Runner::new(Arc::clone(&store), &gmx, options.jobs)?);
    let packs = options.packs.clone().or_else(gmx_workflows::default_root);
    let runtime = tokio::runtime::Runtime::new().map_err(internal)?;
    let result = runtime.block_on(async {
        let listener = server::listen(options.listen).await?;
        let router = server::router(store, runner, packs.as_deref())?;
        let address = listener.local_addr().map_err(internal)?;
        eprintln!(
            "gmx-control listens at http://{address}, the token is in {}",
            options.store.join("token").display()
        );
        match &packs {
            Some(root) => eprintln!("workflow packs from {}", root.display()),
            None => eprintln!("no workflow packs: pass --packs DIR to serve them"),
        }
        if gmx_control::studio::built_in() {
            // The token is in the fragment, which a browser does not send to any server;
            // the page takes it out of the address bar as soon as it has read it.
            let token = store_token.unwrap_or_default();
            eprintln!("Studio: http://{address}/#token={token}");
        }
        // Runs go on when the server ends; the next one finds them.
        tokio::select! {
            result = server::serve(listener, router) => result.map_err(internal),
            result = tokio::signal::ctrl_c() => result.map_err(internal),
        }
    });
    runtime.shutdown_background();
    result
}

fn main() -> ExitCode {
    let args: Vec<String> =
        std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    if args.is_empty() || args.iter().any(|a| matches!(a.as_str(), "-h" | "--help")) {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = options(args.into_iter()).and_then(|o| serve(o).map_err(|e| e.to_string()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gmx-control: {e}");
            ExitCode::FAILURE
        }
    }
}
