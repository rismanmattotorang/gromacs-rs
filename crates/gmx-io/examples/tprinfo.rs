// SPDX-License-Identifier: LGPL-2.1-or-later
//! Prints a summary of run input files: `cargo run -p gmx-io --example tprinfo -- a.tpr …`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

fn main() {
    for path in std::env::args().skip(1) {
        let data = match std::fs::read(&path) {
            Ok(d) => d,
            Err(e) => {
                println!("{path}: {e}");
                continue;
            }
        };
        match gmx_io::tpr::read(&data).or_else(|e| {
            println!("{path}: without parameters, because: {e}");
            gmx_io::tpr::read_without_inputrec(&data)
        }) {
            Ok(t) => {
                let top = t.mtop.as_ref();
                println!(
                    "{path}: {} v{} gen {} {} atoms, {} moltypes, {} blocks, {} interaction types, ir {}",
                    t.header.version_string,
                    t.header.file_version,
                    t.header.file_generation,
                    t.header.natoms,
                    top.map_or(0, |m| m.moltype.len()),
                    top.map_or(0, |m| m.molblock.len()),
                    top.map_or(0, |m| m.ffparams.num_types()),
                    t.ir.as_ref().map_or("absent".to_owned(), |ir| format!(
                        "dt {} nsteps {} rc {} rvdw {} coulombtype {}",
                        ir.delta_t, ir.nsteps, ir.rcoulomb, ir.rvdw, ir.coulombtype
                    )),
                );
            }
            Err(e) => println!("{path}: ERROR {e}"),
        }
    }
}
