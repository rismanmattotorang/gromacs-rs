// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/timing/wallcycle.cpp @ ee69e670
// Ported from: src/gromacs/timing/include/gromacs/timing/wallcycle.h @ ee69e670
// Ported from: src/gromacs/gmxlib/nrnb.cpp @ ee69e670

//! What the parts of a run cost: wall time per activity, and the table of it that ends the
//! log.
//!
//! # Differences from upstream
//!
//! * Times are those of the clock of the system in nanoseconds, not cycles of the processor.
//!   The column with giga-cycles has giga-ticks of that clock.
//! * Only what the port does has a counter. The parts of the forces, which upstream counts
//!   when it is built with `GMX_CYCLE_SUBCOUNTERS`, always have.
//! * The count of floating-point operations (`nrnb`) is not ported, nor what
//!   `GMX_DETAILED_PERF_STATS` adds.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// An activity (`WallCycleCounter`, and from `SearchLocal` on `WallCycleSubCounter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Counter {
    /// All steps.
    Run,
    /// Construction of virtual sites.
    VsiteConstruct,
    /// Pair search, and putting atoms into the box.
    PairSearch,
    /// Work given to a graphics card.
    LaunchGpu,
    /// All forces but those from the mesh.
    Force,
    /// Forces from the mesh.
    PmeMesh,
    /// Splines, and spreading on the grid.
    PmeSpread,
    /// Forces from the grid.
    PmeGather,
    /// Fourier transforms.
    PmeFft,
    /// Lennard-Jones potential in reciprocal space.
    PmeSolveLj,
    /// Coulomb potential in reciprocal space.
    PmeSolve,
    /// Waiting for a graphics card.
    WaitGpu,
    /// Forces of virtual sites.
    VsiteSpread,
    /// Pulling.
    Pull,
    /// Trajectories and checkpoints.
    Trajectory,
    /// Integration.
    Update,
    /// Constraints.
    Constraints,
    /// Kinetic energy, temperature and pressure.
    KineticEnergy,
    /// Clusters of atoms for the search.
    GridLocal,
    /// Search for pairs, without what comes before.
    SearchLocal,
    /// Listed forces.
    Listed,
    /// The kernel for pairs.
    NonbondedKernel,
    /// Choice of the pairs in range from a longer list.
    NonbondedPruning,
    /// The kernel for perturbed pairs.
    NonbondedFep,
    /// Corrections for the Ewald sum.
    EwaldCorrection,
    /// Copies of positions for the kernel for pairs.
    BufferOps,
}

use Counter as C;

/// The counters in the order of the table with their names.
const ACTIVITIES: [(Counter, &str); 13] = [
    (C::VsiteConstruct, "Vsite constr."),
    (C::PairSearch, "Neighbor search"),
    (C::LaunchGpu, "Launch PP GPU ops."),
    (C::Force, "Force"),
    (C::PmeMesh, "PME mesh"),
    (C::WaitGpu, "Wait GPU NB local"),
    (C::VsiteSpread, "Vsite spread"),
    (C::Pull, "COM pull force"),
    (C::Trajectory, "Write traj."),
    (C::Update, "Update"),
    (C::Constraints, "Constraints"),
    (C::KineticEnergy, "Kinetic energy"),
    // Not an activity of its own; it closes the table.
    (C::Run, "Total"),
];

const MESH: [(Counter, &str); 5] = [
    (C::PmeSpread, "PME spread"),
    (C::PmeGather, "PME gather"),
    (C::PmeFft, "PME 3D-FFT"),
    (C::PmeSolveLj, "PME solve LJ"),
    (C::PmeSolve, "PME solve Elec"),
];

const PARTS: [(Counter, &str); 8] = [
    (C::GridLocal, "NS grid local"),
    (C::SearchLocal, "NS search local"),
    (C::Listed, "Bonded F"),
    (C::NonbondedKernel, "NB F kernel"),
    (C::NonbondedPruning, "NB F pruning"),
    (C::NonbondedFep, "NB FEP"),
    (C::EwaldCorrection, "Ewald F correction"),
    (C::BufferOps, "NB X buffer ops."),
];

const NUM_COUNTERS: usize = C::BufferOps as usize + 1;

const LINE: &str =
    "--------------------------------------------------------------------------------\n";

/// Wall time per activity (`gmx_wallcycle`).
#[derive(Debug, Default)]
pub struct WallCycles {
    count: [AtomicU64; NUM_COUNTERS],
    nanoseconds: [AtomicU64; NUM_COUNTERS],
}

/// Counts the time until it is dropped.
#[derive(Debug)]
#[must_use = "the time ends when this is dropped"]
pub struct Span {
    cycles: Arc<WallCycles>,
    counter: Counter,
    start: Instant,
}

impl Drop for Span {
    fn drop(&mut self) {
        let passed = u64::try_from(self.start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.cycles.nanoseconds[self.counter as usize].fetch_add(passed, Relaxed);
    }
}

impl WallCycles {
    /// Starts to count the time of an activity (`wallcycle_start`).
    pub fn start(self: &Arc<Self>, counter: Counter) -> Span {
        self.count[counter as usize].fetch_add(1, Relaxed);
        self.go_on(counter)
    }

    /// The same for more work of the last call (`wallcycle_start_nocount`).
    pub fn go_on(self: &Arc<Self>, counter: Counter) -> Span {
        Span { cycles: Arc::clone(self), counter, start: Instant::now() }
    }

    /// How often an activity was started.
    #[must_use]
    pub fn count(&self, counter: Counter) -> u64 {
        self.count[counter as usize].load(Relaxed)
    }

    /// Seconds that an activity took. Forces do not contain the mesh, although it is
    /// calculated among them (`wallcycle_sum`).
    #[must_use]
    pub fn seconds(&self, counter: Counter) -> f64 {
        let of = |c: Counter| self.nanoseconds[c as usize].load(Relaxed);
        let mut out = of(counter);
        if counter == C::Force {
            out = out.saturating_sub(of(C::PmeMesh));
        }
        out as f64 * 1e-9
    }

    /// The table for the end of the log (`wallcycle_print`), or nothing when nothing was
    /// counted. All `threads` count as busy.
    #[must_use]
    pub fn table(&self, threads: usize) -> String {
        let total = self.seconds(C::Run);
        if total <= 0.0 {
            return String::new();
        }
        let line = |name: &str, seconds: f64, count: Option<u64>| {
            if seconds <= 0.0 {
                return String::new();
            }
            let all = seconds * threads as f64;
            let (ranks, threads, calls) = match count {
                Some(n) => ("1", threads.to_string(), format!("{n:10}")),
                None => ("", String::new(), String::new()),
            };
            let percent = 100.0 * seconds / total;
            format!(
                " {name:<22} {ranks:>4} {threads:>4} {calls:>10}  {seconds:10.3} {all:14.3} \
                 {percent:5.1}\n"
            )
        };
        let each = if threads > 1 {
            format!(", each using {threads} OpenMP threads")
        } else {
            String::new()
        };
        let mut out = format!(
            "\n      R E A L   C Y C L E   A N D   T I M E   A C C O U N T I N G\n\n\
             On 1 MPI rank{each}\n\n \
             Activity:              Num   Num      Call    Wall time         Giga-Ticks\n                        \
             Ranks Threads  Count      (s)         total sum    %\n",
        );
        out += LINE;
        let mut rest = total;
        for (counter, name) in ACTIVITIES.iter().filter(|a| a.0 != C::Run) {
            let seconds = self.seconds(*counter);
            rest -= seconds;
            out += &line(name, seconds, Some(self.count(*counter)));
        }
        out += &line("Rest", rest, None);
        out += LINE;
        out += &line("Total", total, None);
        out += LINE;
        let groups = [("PME mesh", &MESH[..]), ("PP / PME", &PARTS[..])];
        for (title, parts) in groups {
            if parts.iter().any(|p| self.count(p.0) > 0) {
                out += &format!(" Breakdown of {title} activities\n{LINE}");
                for (counter, name) in parts {
                    out += &line(name, self.seconds(*counter), Some(self.count(*counter)));
                }
                out += LINE;
            }
        }
        out
    }
}

/// The performance of a run (`print_perf`): `seconds` of wall time for `num_steps` steps of
/// `time_step` ps with `num_atoms` atoms. All `threads` are taken to be busy all the time.
#[must_use]
pub fn performance(
    seconds: f64,
    num_steps: i64,
    time_step: f64,
    num_atoms: usize,
    threads: usize,
) -> String {
    if seconds.is_nan() || seconds <= 0.0 {
        return "\n".to_owned();
    }
    let steps = num_steps as f64;
    let mut out = format!(
        "\n{:>12} {:>12} {:>12} {:>10}\n{:>12} {:12.3} {seconds:12.3} {:10.1}\n",
        "",
        "Core t (s)",
        "Wall t (s)",
        "(%)",
        "Time:",
        seconds * threads as f64,
        100.0 * threads as f64
    );
    let (mut units, mut values) = (format!("{:>12} ", ""), format!("{:>12} ", "Performance:"));
    if time_step > 0.0 {
        let simulated = steps * time_step;
        units += &format!("{:>12} {:>12} ", "(ns/day)", "(hour/ns)");
        values += &format!(
            "{:12.3} {:12.3} ",
            simulated * 24.0 * 3.6 / seconds,
            1000.0 * seconds / (3600.0 * simulated)
        );
    } else {
        units += &format!("{:>14} ", "(steps/hour)");
        values += &format!("{:14.1} ", steps * 3600.0 / seconds);
    }
    if num_steps > 0 {
        units += &format!("{:>12} {:>16} ", "(ms/step)", "(Matom*steps/s)");
        values += &format!(
            "{:12.3} {:16.3} ",
            1000.0 * seconds / steps,
            steps * num_atoms as f64 / (1e6 * seconds)
        );
    }
    out += &format!("{units}\n{values}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(times: &[(Counter, u64)]) -> WallCycles {
        let out = WallCycles::default();
        for &(c, t) in times {
            out.nanoseconds[c as usize].store(t, Relaxed);
            out.count[c as usize].store(5, Relaxed);
        }
        out
    }

    #[test]
    fn spans_count() {
        let cycles = Arc::new(WallCycles::default());
        drop(cycles.start(C::Update));
        let long = cycles.start(C::Update);
        std::thread::sleep(std::time::Duration::from_millis(2));
        drop(long);
        drop(cycles.go_on(C::Update));
        assert_eq!(cycles.count(C::Update), 2);
        assert!(cycles.seconds(C::Update) >= 0.002);
        assert_eq!(cycles.count(C::Force), 0);
    }

    #[test]
    fn the_table_is_that_of_the_original() {
        assert_eq!(WallCycles::default().table(1), "");
        let cycles = with(&[
            (C::Run, 4_000_000_000),
            (C::Force, 3_000_000_000),
            (C::PmeMesh, 1_000_000_000),
            (C::PmeFft, 400_000_000),
        ]);
        let table = cycles.table(1);
        // Lines as `print_cycles` writes them.
        for line in [
            " Force                     1    1          5       2.000          2.000  50.0\n",
            " PME mesh                  1    1          5       1.000          1.000  25.0\n",
            " Rest                                              1.000          1.000  25.0\n",
            " Total                                             4.000          4.000 100.0\n",
            " PME 3D-FFT                1    1          5       0.400          0.400  10.0\n",
        ] {
            assert!(table.contains(line), "{line}{table}");
        }
        let table_of_4 = cycles.table(4);
        let line =
            " Force                     1    4          5       2.000          8.000  50.0\n";
        assert!(table_of_4.contains(line), "{table_of_4}");
        assert!(!table.contains("Update") && !table.contains("PP / PME"));
    }

    #[test]
    fn performance_has_the_units_of_the_original() {
        let text = performance(10.0, 1000, 0.002, 5000, 1);
        let want = "\n               Core t (s)   Wall t (s)        (%)\n       \
                    Time:       10.000       10.000      100.0\n                 \
                    (ns/day)    (hour/ns)    (ms/step)  (Matom*steps/s) \nPerformance:       \
                    17.280        1.389       10.000            0.500 \n";
        assert_eq!(text, want);
        assert!(performance(10.0, 1000, 0.0, 5000, 1).contains("(steps/hour)"));
        assert_eq!(performance(0.0, 0, 0.0, 1, 1), "\n");
    }
}
