// SPDX-License-Identifier: LGPL-2.1-or-later
//! Lists the graphics cards that kernels can run on, one in a line with tabs between number,
//! maker, kind, interface, name, driver, largest buffer in bytes and whether the card adds
//! floating-point numbers atomically itself. `cargo xtask gpu` reads this.

use std::io::Write as _;

use gmx_accel::{Class, Device, devices};

fn main() -> std::process::ExitCode {
    let mut out = std::io::stdout().lock();
    for info in devices() {
        let kind = match info.class {
            Class::Portable => "card",
            Class::Software => "software",
        };
        let opened = match Device::open(info.id) {
            Ok(device) => format!("{}\t{}", device.largest_buffer(), device.adds_floats()),
            Err(e) => format!("0\tdoes not open: {}", e.to_string().replace(['\t', '\n'], " ")),
        };
        let line = format!(
            "{}\t{}\t{kind}\t{}\t{}\t{}\t{opened}",
            info.id,
            info.vendor.name(),
            info.interface,
            info.name,
            info.driver
        );
        if writeln!(out, "{line}").is_err() {
            return std::process::ExitCode::FAILURE;
        }
    }
    std::process::ExitCode::SUCCESS
}
