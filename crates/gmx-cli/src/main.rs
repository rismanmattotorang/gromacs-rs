// SPDX-License-Identifier: LGPL-2.1-or-later
//! The `gmx` program.

#![forbid(unsafe_code)]

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Result<Vec<String>, _> =
        std::env::args_os().skip(1).map(std::ffi::OsString::into_string).collect();
    let Ok(args) = args else {
        eprintln!("gmx: an argument is not valid UTF-8");
        return ExitCode::FAILURE;
    };
    match gmx_cli::run(&args, &mut std::io::stderr()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\ngmx: {e}");
            ExitCode::FAILURE
        }
    }
}
