// SPDX-License-Identifier: LGPL-2.1-or-later
//! The fuzz targets under libFuzzer; the variable `FUZZ_TARGET` names one.
//! Started by `cargo xtask fuzz`.
#![no_main]

use std::sync::LazyLock;

use gmx_fuzz::Target;
use libfuzzer_sys::fuzz_target;

static TARGET: LazyLock<Target> = LazyLock::new(|| {
    let name = std::env::var("FUZZ_TARGET").unwrap_or_default();
    Target::find(&name).unwrap_or_else(|| {
        eprintln!("FUZZ_TARGET must be one of {}", gmx_fuzz::names().join(", "));
        std::process::abort()
    })
});

fuzz_target!(|data: &[u8]| {
    (TARGET.run)(data);
});
