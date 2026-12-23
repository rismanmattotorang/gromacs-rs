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
// Ported from: src/gromacs/mdrun/runner.cpp, src/gromacs/mdrun/legacymdrunoptions.cpp,
//   src/gromacs/mdrunutility/handlerestart.cpp, src/gromacs/mdlib/mdoutf.cpp,
//   src/gromacs/mdlib/checkpointhandler.cpp, src/gromacs/mdlib/stophandler.cpp,
//   src/gromacs/fileio/gmxfio.cpp @ ee69e670

//! `gmx mdrun`: runs the simulation of a run input file.
//!
//! The names of the options and files are those of upstream, and so is how a run goes on
//! from a checkpoint: files are truncated to what they were at the checkpoint, after a check
//! that they still are the same (`-append`), or new files with the number of the part are
//! written (`-noappend`).
//!
//! The interval between searches for pairs and the cut-off of the pair list are chosen anew
//! ([`gmx_integrate::list_tuning`]), with the clusters of the kernel that is used.
//!
//! One process computes everything, with short-range forces and PME on a graphics card if `-nb gpu`
//! and `-pme gpu` ask for it. Then runs are not reproducible to the last bit. `auto` stays with the processor, unlike
//! upstream, until it is known on which cards that is slower. Options that ask for what
//! is not there are refused.
//!
//! SIGINT and SIGTERM end the run at the next search for pairs, a second signal at the next
//! step, and a third at once.
//!
//! Not ported: the timings at the end, the parameters of the run in the log file, `.tng` and `.h5md`
//! trajectories, structures at the end in other formats than `.gro`, and all that
//! [`gmx_integrate::dynamics`] does not do.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gmx_accel::{Class, DeviceInfo, devices};
use gmx_bonded::table_files::{TableKind, TableReport, read_bonded_tables};
use gmx_core::timing::{Counter, performance};
use gmx_core::{GmxError, GmxResult, RVec};
use gmx_integrate::dynamics::{
    Continuation, Dynamics, DynamicsOptions, DynamicsOutput, DynamicsState, Minimization, Notice,
    TrajectoryFrame, writes_dhdl_file,
};
use gmx_integrate::energy::dhdl::dhdl_header;
use gmx_integrate::list_tuning::{
    GPU_CLUSTERS, clusters, pbc_type, tune_pair_list, uses_vector_kernel,
};
use gmx_integrate::pull::output::{PullFile, header as pull_header, writes_file};
use gmx_integrate::walls::read_wall_tables;
use gmx_io::cpt::{Checkpoint, OutputFile};
use gmx_io::ctext::format_general;
use gmx_io::edr::{self, EdrFrame};
use gmx_io::gro::{self, GroAtom};
use gmx_io::kvt::KvtValue;
use gmx_io::md5::md5;
use gmx_io::tpr::{self, InputRec};
use gmx_io::trr::{self, TrrFrame, TrrVecs};
use gmx_io::xdr::XdrWriter;
use gmx_io::xtc;
use gmx_io::xvg::{self, XvgFormat};
use gmx_topology::Mtop;
use gmx_topology::mtop::AtomGroupType;
use gmx_topology::whole::make_molecules_whole;

use crate::options::{Kind, Opt, Options, help, say};

const OPTIONS: [Opt; 34] = [
    Opt { name: "s", kind: Kind::Value(Some("topol.tpr")), help: "run input" },
    Opt { name: "cpi", kind: Kind::OptionalValue("state.cpt"), help: "checkpoint to go on from" },
    Opt { name: "o", kind: Kind::Value(Some("traj.trr")), help: "trajectory" },
    Opt { name: "x", kind: Kind::Value(Some("traj_comp.xtc")), help: "compressed trajectory" },
    Opt { name: "cpo", kind: Kind::Value(Some("state.cpt")), help: "checkpoint" },
    Opt { name: "c", kind: Kind::Value(Some("confout.gro")), help: "final structure" },
    Opt { name: "e", kind: Kind::Value(Some("ener.edr")), help: "energies" },
    Opt { name: "dhdl", kind: Kind::Value(Some("dhdl.xvg")), help: "dH/dlambda and energies" },
    Opt { name: "px", kind: Kind::Value(Some("pullx.xvg")), help: "pull coordinates" },
    Opt { name: "pf", kind: Kind::Value(Some("pullf.xvg")), help: "forces of pulling" },
    Opt { name: "g", kind: Kind::Value(Some("md.log")), help: "log" },
    Opt {
        name: "table",
        kind: Kind::Value(Some("table.xvg")),
        help: "table_*_*.xvg are those of walls",
    },
    Opt { name: "tableb", kind: Kind::Values(None), help: "tables of bonded interactions" },
    Opt { name: "deffnm", kind: Kind::Value(None), help: "name for all files not given" },
    Opt { name: "nsteps", kind: Kind::Value(Some("-2")), help: "steps, -1: no end, -2: input" },
    Opt { name: "nstlist", kind: Kind::Value(Some("0")), help: "steps between pair searches" },
    Opt { name: "cpt", kind: Kind::Value(Some("15")), help: "minutes between checkpoints" },
    Opt { name: "cpnum", kind: Kind::Switch(false), help: "keep and number checkpoints" },
    Opt { name: "append", kind: Kind::Switch(true), help: "go on in the files of the run" },
    Opt {
        name: "confout",
        kind: Kind::Switch(true),
        help: "write structure and checkpoint at end",
    },
    Opt { name: "maxh", kind: Kind::Value(Some("-1")), help: "stop after 0.99 times these hours" },
    Opt { name: "v", kind: Kind::Switch(false), help: "tell about the progress" },
    Opt { name: "stepout", kind: Kind::Value(Some("100")), help: "steps between such messages" },
    Opt { name: "nt", kind: Kind::Value(Some("0")), help: "threads in total; 0: one per core" },
    Opt { name: "ntmpi", kind: Kind::Value(Some("0")), help: "ranks: 0 or 1" },
    Opt {
        name: "ntomp",
        kind: Kind::Value(Some("0")),
        help: "threads; 0: the value of OMP_NUM_THREADS, or one per core",
    },
    Opt { name: "nb", kind: Kind::Value(Some("auto")), help: "auto, cpu or gpu" },
    Opt { name: "gpu_id", kind: Kind::Value(None), help: "number of the graphics card" },
    Opt { name: "pme", kind: Kind::Value(Some("auto")), help: "auto, cpu or gpu" },
    Opt { name: "bonded", kind: Kind::Value(Some("auto")), help: "auto, cpu or gpu" },
    Opt { name: "update", kind: Kind::Value(Some("auto")), help: "auto, cpu or gpu" },
    Opt {
        name: "reprod",
        kind: Kind::Switch(false),
        help: "the same bits each time; so without a card",
    },
    Opt { name: "h", kind: Kind::Switch(false), help: "show this text" },
    Opt { name: "tunepme", kind: Kind::Switch(false), help: "not done" },
];

pub(crate) const VERSION: &str = concat!("gromacs-rs ", env!("CARGO_PKG_VERSION"));

/// Bytes at the end of a file that its checksum covers.
const CHECKSUM_BYTES: u64 = 1 << 20;

fn invalid(m: impl Into<String>) -> GmxError {
    GmxError::InvalidInput(m.into())
}

fn mismatch(m: impl Into<String>) -> GmxError {
    GmxError::InconsistentInput(m.into())
}

pub(crate) fn failed(what: &str, path: &Path) -> impl FnOnce(std::io::Error) -> GmxError {
    let path = path.display().to_string();
    let what = what.to_owned();
    move |e| GmxError::FileIo(format!("cannot {what} {path}: {e}"))
}

const PULL_FILES: [PullFile; 2] = [PullFile::Coordinates, PullFile::Forces];

/// The names of the files of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Names {
    input: PathBuf,
    /// Checkpoint to go on from.
    from: Option<PathBuf>,
    checkpoint: PathBuf,
    trajectory: PathBuf,
    compressed: PathBuf,
    structure: PathBuf,
    energies: PathBuf,
    free_energy: PathBuf,
    /// Coordinates and forces of pulling, before [`Self::pull_files`].
    pull: [PathBuf; 2],
    /// One of these was given.
    pull_is_set: bool,
    log: PathBuf,
    /// The tables of walls have this name with those of the groups added.
    wall_tables: PathBuf,
}

impl Names {
    fn new(options: &Options) -> GmxResult<Self> {
        let name = |option: &str, extension: &str| -> GmxResult<PathBuf> {
            let base = options.value("deffnm").filter(|_| !options.is_set(option));
            let value = match base {
                Some(base) => format!("{base}.{extension}"),
                None => options.value(option).unwrap_or_default().to_owned(),
            };
            let path = PathBuf::from(&value);
            match path.extension() {
                None if path.file_name().is_some() => Ok(format!("{value}.{extension}").into()),
                Some(e) if e == extension => Ok(path),
                _ => {
                    Err(invalid(format!("option '-{option}' needs a .{extension} file: '{value}'")))
                }
            }
        };
        let from = match options.value("cpi") {
            None => None,
            // Without a value the name is that of `-deffnm`.
            Some(_) if options.is_bare("cpi") => match options.value("deffnm") {
                Some(base) => Some(PathBuf::from(format!("{base}.cpt"))),
                None => Some(name("cpi", "cpt")?),
            },
            Some(_) => Some(name("cpi", "cpt")?),
        };
        Ok(Self {
            input: name("s", "tpr")?,
            from,
            checkpoint: name("cpo", "cpt")?,
            trajectory: name("o", "trr")?,
            compressed: name("x", "xtc")?,
            structure: name("c", "gro")?,
            energies: name("e", "edr")?,
            free_energy: name("dhdl", "xvg")?,
            pull: [name("px", "xvg")?, name("pf", "xvg")?],
            pull_is_set: options.is_set("px") || options.is_set("pf"),
            log: name("g", "log")?,
            wall_tables: name("table", "xvg")?,
        })
    }

    /// The output files, but for checkpoints, get the number of the part in their name.
    fn number(&mut self, part: i32) {
        let [pull_x, pull_f] = &mut self.pull;
        for path in [
            pull_x,
            pull_f,
            &mut self.trajectory,
            &mut self.compressed,
            &mut self.structure,
            &mut self.energies,
            &mut self.free_energy,
            &mut self.log,
        ] {
            let extension = path.extension().unwrap_or_default().to_owned();
            let mut end = std::ffi::OsString::from(format!("part{part:04}."));
            end.push(extension);
            path.set_extension(end);
        }
    }

    /// The files for the coordinates and the forces of pulling, as far as the run has them
    /// (`init_pull_output_files`).
    fn pull_files(&self, ir: &InputRec) -> GmxResult<[Option<PathBuf>; 2]> {
        let Some(params) = ir.pull_params.as_ref().filter(|_| ir.pull) else {
            return Ok([None, None]);
        };
        let [x, f] = &self.pull;
        let wanted = PULL_FILES.map(|file| writes_file(params, file));
        if wanted == [true; 2] && x == f {
            if self.pull_is_set {
                let name = x.display();
                return Err(invalid(format!(
                    "Identical pull_x and pull_f output filenames {name}"
                )));
            }
            // The name is that of `-deffnm`.
            let with = |suffix: &str| {
                let mut name = x.file_stem().unwrap_or_default().to_owned();
                name.push(suffix);
                Some(x.with_file_name(name))
            };
            return Ok([with("_pullx.xvg"), with("_pullf.xvg")]);
        }
        Ok([wanted[0].then(|| x.clone()), wanted[1].then(|| f.clone())])
    }
}

/// Whether the name has the number of a part (`hasSuffixFromNoAppend`).
fn is_numbered(name: &str) -> bool {
    let Some((base, _)) = name.rsplit_once('.') else { return false };
    let digits = base.rsplit_once(".part").map_or("", |(_, digits)| digits);
    digits.len() == 4 && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Gives an existing file another name, `#name.1#` and so on (`make_backup`).
pub(crate) fn back_up(path: &Path, messages: &mut dyn Write) -> GmxResult<()> {
    // A number that cannot be read counts as 0, a negative one, too.
    let most = std::env::var("GMX_MAXBACKUP").map_or(99, |v| v.trim().parse::<u32>().unwrap_or(0));
    if most == 0 || !path.exists() {
        return Ok(());
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let free = (1..=most)
        .map(|i| path.with_file_name(format!("#{name}.{i}#")))
        .find(|p| !p.exists())
        .ok_or_else(|| {
            GmxError::FileIo(format!("there are {most} backups of {name} already, delete some"))
        })?;
    std::fs::rename(path, &free).map_err(failed("rename", path))?;
    say(messages, &format!("Back Off! I just backed up {name} to {}\n", free.display()))
}

/// Checksum of the last megabyte before `length`, with its size.
fn checksum(file: &mut File, length: u64, path: &Path) -> GmxResult<(usize, [u8; 16])> {
    let size = length.min(CHECKSUM_BYTES);
    file.seek(SeekFrom::Start(length - size)).map_err(failed("read", path))?;
    let mut data = Vec::new();
    file.take(size).read_to_end(&mut data).map_err(failed("read", path))?;
    Ok((data.len(), md5(&data)))
}

/// An output file that a checkpoint knows.
#[derive(Debug)]
struct Output {
    path: PathBuf,
    file: BufWriter<File>,
    length: u64,
}

impl Output {
    fn create(path: &Path, messages: &mut dyn Write) -> GmxResult<Self> {
        back_up(path, messages)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(failed("create", path))?;
        Ok(Self { path: path.to_owned(), file: BufWriter::new(file), length: 0 })
    }

    /// Opens a file of a checkpoint.
    fn open(known: &OutputFile) -> GmxResult<Self> {
        let path = PathBuf::from(&known.name);
        let length = u64::try_from(known.offset)
            .map_err(|_| mismatch(format!("the checkpoint has no length of {}", known.name)))?;
        let file =
            OpenOptions::new().read(true).write(true).open(&path).map_err(failed("open", &path))?;
        Ok(Self { path, file: BufWriter::new(file), length })
    }

    /// Checks that the file starts with what it had at the checkpoint (`checkOutputFile`).
    fn check(&mut self, known: &OutputFile) -> GmxResult<()> {
        let (length, path) = (self.length, &self.path);
        let file = self.file.get_mut();
        let now = file.metadata().map_err(failed("read", path))?.len();
        let changed = || {
            mismatch(format!(
                "{} has been replaced or changed since the checkpoint; use -noappend to write \
                 new files",
                known.name
            ))
        };
        if now < length {
            return Err(changed());
        }
        if known.checksum_size != -1 {
            let (size, sum) = checksum(file, length, path)?;
            if i32::try_from(size).ok() != Some(known.checksum_size) || sum != known.checksum {
                return Err(changed());
            }
        }
        Ok(())
    }

    /// Removes what was written after the checkpoint.
    fn truncate(&mut self) -> GmxResult<()> {
        let length = self.length;
        let file = self.file.get_mut();
        file.set_len(length)
            .and_then(|()| file.seek(SeekFrom::Start(length)))
            .map(|_| ())
            .map_err(failed("truncate", &self.path))
    }

    fn write(&mut self, data: &[u8]) -> GmxResult<()> {
        self.file.write_all(data).map_err(failed("write", &self.path))?;
        self.length += data.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> GmxResult<()> {
        self.file.flush().map_err(failed("write", &self.path))
    }

    /// What a checkpoint stores of the file, which is on disk afterwards.
    fn position(&mut self) -> GmxResult<OutputFile> {
        self.flush()?;
        let (length, path) = (self.length, &self.path);
        let file = self.file.get_mut();
        file.sync_all().map_err(failed("write", path))?;
        let (size, checksum) = checksum(file, length, path)?;
        file.seek(SeekFrom::Start(length)).map_err(failed("write", path))?;
        let too_large = |_| GmxError::Range(format!("{} is too large", path.display()));
        Ok(OutputFile {
            name: path.to_string_lossy().into_owned(),
            offset: i64::try_from(length).map_err(too_large)?,
            checksum_size: i32::try_from(size).map_err(too_large)?,
            checksum,
        })
    }
}

/// The date and time (UTC) of a point in time.
fn date(at: SystemTime) -> String {
    let seconds = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, second) = (seconds / 86_400, seconds % 86_400);
    // Days of the civil calendar, counted from 1 March of the year 0.
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 { shifted_month + 3 } else { shifted_month - 9 };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    let (h, m, s) = (second / 3600, second / 60 % 60, second % 60);
    format!("{year}-{month:02}-{day:02} {h:02}:{m:02}:{s:02} UTC")
}

/// When to write checkpoints and when to stop.
#[derive(Debug, Clone, Copy)]
struct Limits {
    start: Instant,
    /// Seconds between checkpoints, none if negative.
    checkpoint_period: f64,
    next_checkpoint: u32,
    keep_all: bool,
    at_end: bool,
    /// Seconds after which the run stops, none if not positive.
    most: f64,
}

impl Limits {
    fn checkpoint_is_due(&self) -> bool {
        let period = self.checkpoint_period;
        period == 0.0
            || period > 0.0
                && self.start.elapsed().as_secs_f64() >= f64::from(self.next_checkpoint) * period
    }

    fn time_is_up(&self) -> bool {
        self.most > 0.0 && self.start.elapsed().as_secs_f64() > self.most
    }
}

/// All that a run writes.
struct Files<'a> {
    messages: &'a mut (dyn Write + Send),
    names: Names,
    log: Output,
    trajectory: Option<Output>,
    compressed: Option<Output>,
    energies: Output,
    free_energy: Option<Output>,
    pull: [Option<Output>; 2],
    precision: f32,
    /// Atoms in the compressed trajectory, if not all.
    compressed_atoms: Option<Vec<usize>>,
    limits: Limits,
    last: Option<DynamicsState>,
}

impl Files<'_> {
    fn outputs(&mut self) -> impl Iterator<Item = &mut Output> {
        [Some(&mut self.log), self.trajectory.as_mut(), self.compressed.as_mut()]
            .into_iter()
            .chain([Some(&mut self.energies), self.free_energy.as_mut()])
            .chain(self.pull.iter_mut().map(Option::as_mut))
            .flatten()
    }
}

/// The name of a checkpoint with something before its extension.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_stem().unwrap_or_default().to_owned();
    name.push(format!("{suffix}.cpt"));
    path.with_file_name(name)
}

impl DynamicsOutput for Files<'_> {
    fn trajectory(&mut self, frame: &TrajectoryFrame<'_>) -> GmxResult<()> {
        if let (Some(out), Some(x)) = (&mut self.compressed, frame.x_compressed) {
            let mut w = XdrWriter::new();
            let part: Vec<RVec>;
            let x = if let Some(atoms) = &self.compressed_atoms {
                part = atoms.iter().map(|&i| x[i]).collect();
                &part
            } else {
                x
            };
            let time = frame.time as f32;
            xtc::write_frame(&mut w, frame.step, time, frame.box_, x, self.precision)?;
            out.write(w.as_bytes())?;
            // For programs that show the run while it goes on.
            out.flush()?;
        }
        if frame.x.is_none() && frame.v.is_none() && frame.f.is_none() {
            return Ok(());
        }
        let Some(out) = &mut self.trajectory else { return Ok(()) };
        let single = |v: Option<&[RVec]>| v.map(|v| TrrVecs::Single(v.to_vec()));
        let natoms = [frame.x, frame.v, frame.f].into_iter().flatten().map(<[RVec]>::len).max();
        let mut w = XdrWriter::new();
        trr::write_frame(
            &mut w,
            &TrrFrame {
                double: false,
                natoms: natoms.unwrap_or(0),
                // The format has 32 bits for it.
                step: frame.step as i32,
                time: frame.time,
                lambda: f64::from(frame.lambda),
                box_: Some(frame.box_.map(|v| v.map(f64::from))),
                x: single(frame.x),
                v: single(frame.v),
                f: single(frame.f),
            },
        )?;
        out.write(w.as_bytes())
    }

    fn energies(&mut self, frame: &EdrFrame) -> GmxResult<()> {
        let mut w = XdrWriter::new();
        edr::write_frame(&mut w, frame, false)?;
        self.energies.write(w.as_bytes())?;
        self.energies.flush()
    }

    fn free_energy(&mut self, line: &str) -> GmxResult<()> {
        self.free_energy.as_mut().map_or(Ok(()), |out| out.write(line.as_bytes()))
    }

    fn pull(&mut self, file: PullFile, line: &str) -> GmxResult<()> {
        let files = PULL_FILES.iter().zip(&mut self.pull);
        let out = files.filter(|(f, _)| **f == file).find_map(|(_, out)| out.as_mut());
        out.map_or(Ok(()), |out| out.write(line.as_bytes()))
    }

    fn log(&mut self, text: &str) -> GmxResult<()> {
        self.log.write(text.as_bytes())?;
        self.log.flush()
    }

    fn wants_checkpoint(&mut self, _step: i64, last: bool) -> bool {
        self.limits.checkpoint_is_due() || last && self.limits.at_end
    }

    fn checkpoint(&mut self, mut checkpoint: Checkpoint) -> GmxResult<()> {
        self.limits.next_checkpoint = self.limits.next_checkpoint.saturating_add(1);
        let step = checkpoint.header.step;
        let now = date(SystemTime::now());
        self.log(&format!("Writing checkpoint, step {step} at {now}\n\n"))?;
        VERSION.clone_into(&mut checkpoint.header.version);
        "gmx mdrun".clone_into(&mut checkpoint.header.program);
        checkpoint.header.time_stamp = now;
        checkpoint.output_files = self.outputs().map(Output::position).collect::<GmxResult<_>>()?;

        // There is always a complete checkpoint, whatever happens.
        let path = self.names.checkpoint.clone();
        let new = with_suffix(&path, &format!("_step{step}"));
        let mut file = File::create(&new).map_err(failed("create", &new))?;
        file.write_all(&checkpoint.to_bytes()?)
            .and_then(|()| file.sync_all())
            .map_err(failed("write", &new))?;
        if self.limits.keep_all {
            return Ok(());
        }
        if path.exists() {
            // A copy, so that there is a checkpoint of this name at any time.
            let old = with_suffix(&path, "_prev");
            std::fs::copy(&path, old).map_err(failed("copy", &path))?;
        }
        std::fs::rename(&new, &path).map_err(failed("rename", &new))
    }

    fn last_state(&mut self, _step: i64, _time: f64, state: &DynamicsState) -> GmxResult<()> {
        self.last = Some(state.clone());
        Ok(())
    }

    fn message(&mut self, text: &str) -> GmxResult<()> {
        say(self.messages, text)
    }

    fn notice(&mut self, step: i64, notice: Notice) {
        let text = format!("\nStep {step}: {}", describe(&notice));
        // A run does not end because nobody reads its messages.
        let _ = self.log(&text).and_then(|()| say(self.messages, &text));
    }
}

/// The number of threads that is asked for, or 0 (`checkAndUpdateHardwareOptions`).
fn wanted_threads(options: &Options, omp_num_threads: Option<&str>) -> GmxResult<usize> {
    let number = |name| match options.number::<i64>(name)? {
        Some(n @ 0..=MAX_THREADS) => Ok(n as usize),
        _ => Err(invalid(format!("-{name} takes a number from 0 to {MAX_THREADS}"))),
    };
    let (total, mut threads) = (number("nt")?, number("ntomp")?);
    if let Some(text) = omp_num_threads {
        // As `sscanf` reads it: "4,1" is a list for nested levels.
        let number = text.trim_start();
        let end = number.find(|c: char| !c.is_ascii_digit()).unwrap_or(number.len());
        let wanted = number[..end].parse().ok().filter(|n| (1..=MAX_THREADS as usize).contains(n));
        let wanted =
            wanted.ok_or_else(|| invalid(format!("OMP_NUM_THREADS is invalid: \"{text}\"")))?;
        if threads > 0 && threads != wanted {
            return Err(invalid(format!(
                "-ntomp asks for {threads} threads and OMP_NUM_THREADS for {wanted}"
            )));
        }
        threads = wanted;
    }
    if total > 0 && threads > 0 && total != threads {
        return Err(invalid(format!(
            "-nt asks for {total} threads, but there are {threads} for the only rank"
        )));
    }
    Ok(total.max(threads))
}

/// `GMX_OPENMP_MAX_THREADS`.
const MAX_THREADS: i64 = 128;

/// Refuses what one process on a CPU cannot do.
fn check_hardware(options: &Options) -> GmxResult<()> {
    if !matches!(options.number::<i64>("ntmpi")?, Some(0 | 1)) {
        return Err(GmxError::NotImplemented("more than one rank (-ntmpi)".into()));
    }
    for name in ["nb", "pme", "bonded", "update"] {
        match options.value(name) {
            Some("auto" | "cpu" | "gpu") => {}
            _ => return Err(invalid(format!("option '-{name}' takes auto, cpu or gpu"))),
        }
    }
    if options.switch("tunepme") {
        return Err(GmxError::NotImplemented("tuning of PME (-tunepme)".into()));
    }
    Ok(())
}

/// The graphics card for short-range forces, if the user wants one
/// (`decideWhetherToUseGpusForNonbonded`).
fn wanted_card(options: &Options, ir: &InputRec) -> GmxResult<Option<DeviceInfo>> {
    let id = options.number::<usize>("gpu_id")?;
    if options.value("nb") != Some("gpu") {
        return Ok(None);
    }
    if ir.opts.ngener - ir.nwall > 1 {
        return Err(mismatch(
            "short-range forces on a graphics card (-nb gpu) are not possible with several \
             energy groups",
        ));
    }
    if ir.efep != 0 {
        return Err(GmxError::NotImplemented(
            "free-energy perturbation with short-range forces on a graphics card (-nb gpu)".into(),
        ));
    }
    if options.switch("reprod") {
        return Err(mismatch(
            "short-range forces on a graphics card (-nb gpu) are not reproducible (-reprod)",
        ));
    }
    let mut cards = devices();
    if cards.is_empty() {
        return Err(mismatch("-nb gpu asks for a graphics card, but none was found"));
    }
    let id = id.unwrap_or(0);
    if id >= cards.len() {
        let known: Vec<_> = cards.iter().map(|c| format!("{}: {}", c.id, c.name)).collect();
        return Err(mismatch(format!("there is no graphics card {id}, but {}", known.join(", "))));
    }
    Ok(Some(cards.swap_remove(id)))
}

/// Whether `what`, which the option `name` is for, is wanted on the card, too
/// (`decideWhetherToUseGpusForPme` and others). What systems it is possible for is checked with
/// the forces.
fn wants_on_card(options: &Options, name: &str, what: &str, card: bool) -> GmxResult<bool> {
    let wanted = options.value(name) == Some("gpu");
    if wanted && !card {
        return Err(mismatch(format!(
            "{what} on a graphics card (-{name} gpu) needs short-range forces there, too (-nb gpu)"
        )));
    }
    Ok(wanted)
}

/// The checkpoint to go on from, and whether in the same files (`chooseStartingBehavior`).
fn starting_point(
    options: &Options,
    names: &Names,
    ir: &InputRec,
) -> GmxResult<Option<(Checkpoint, bool)>> {
    let must_append = options.is_set("append") && options.switch("append");
    let Some(path) = &names.from else { return Ok(None) };
    if !path.exists() {
        // The first part of a run may be started with -cpi, too.
        if must_append {
            return Err(mismatch(format!(
                "cannot go on in the same files: there is no checkpoint {}",
                path.display()
            )));
        }
        return Ok(None);
    }
    let checkpoint = Checkpoint::read(path)?;
    if !options.switch("append") {
        return Ok(Some((checkpoint, false)));
    }
    let files = &checkpoint.output_files;
    let pull = names.pull_files(ir)?;
    let own = [&names.log, &names.trajectory, &names.compressed, &names.energies];
    let own: Vec<&PathBuf> =
        own.into_iter().chain([&names.free_energy]).chain(pull.iter().flatten()).collect();
    let missing: Vec<&str> = files
        .iter()
        .map(|f| f.name.as_str())
        .filter(|name| !own.contains(&&PathBuf::from(name)) || !Path::new(name).exists())
        .collect();
    let Some(log) = files.first().filter(|f| f.name.ends_with(".log")) else {
        return Err(mismatch("the first output file in the checkpoint is not a log file"));
    };
    let numbered = is_numbered(&log.name);
    if !missing.is_empty() {
        return Err(mismatch(format!(
            "some output files of the checkpoint are not there or not named as the output files \
             of this run: {}. Name the files as before, or use -noappend to write new ones",
            missing.join(", ")
        )));
    }
    if !files.iter().any(|f| Path::new(&f.name) == names.energies) {
        return Err(mismatch("the checkpoint does not know the energy file"));
    }
    let other_precision = checkpoint.header.double_precision == Some(true);
    if must_append && (numbered || other_precision) {
        return Err(mismatch(
            "cannot go on in the same files: the run before had other precision or numbered files",
        ));
    }
    Ok(Some((checkpoint, !numbered && !other_precision)))
}

/// A parameter of the output.
fn setting<'a>(ir: &'a InputRec, key: &str) -> Option<&'a KvtValue> {
    ir.params.get_path(&["output-control", key])
}

/// What a run tells its user.
fn describe(notice: &Notice) -> String {
    match notice {
        Notice::Constraints(report) => {
            let mut out = String::new();
            if let Some(lincs) = &report.lincs {
                if let Some(d) = &lincs.deviations {
                    out += &format!("LINCS: relative deviations of the constraints: {d:?}\n");
                }
                for w in &lincs.warnings {
                    out += &format!("LINCS: a bond rotated too much: {w:?}\n");
                }
            }
            if report.settle_failed {
                out += "A water molecule could not be settled. Check for bad contacts and \
                        reduce the time step if appropriate.\n";
            }
            if report.shake_failed {
                out += "SHAKE did not converge.\n";
            }
            if out.is_empty() { "The constraints are not fulfilled.\n".to_owned() } else { out }
        }
        Notice::CenterOfMass(w) => {
            let mut out = String::new();
            if let Some(t) = w.temperature {
                out += &format!("Large centre of mass motion of group {}: {t:.3} K\n", w.group);
            }
            if let Some(e) = w.rotation {
                out += &format!("Large rotation of group {}: {e:.3} kJ/mol\n", w.group);
            }
            out
        }
        Notice::LargePressureScaling => "Pressure coupling changes the box by more than 1%. \
             This may mean that the system is far from equilibrium.\n"
            .to_owned(),
        Notice::BoxCorrected => {
            "The box was too skewed; it is replaced by an equivalent one.\n".to_owned()
        }
    }
}

/// The path of a file here or in a directory of `GMXLIB` (`findLibraryFile`).
fn library_file(name: &str) -> PathBuf {
    let path = PathBuf::from(name);
    if path.exists() {
        return path;
    }
    let directories = std::env::var_os("GMXLIB").unwrap_or_default();
    std::env::split_paths(&directories).map(|d| d.join(name)).find(|p| p.exists()).unwrap_or(path)
}

/// What the log tells of a table that was read (`read_tables`).
fn describe_table(t: &TableReport) -> String {
    let general = |v: f64| format_general(v, 6, false);
    let mut out = format!("Read user tables from {} with {} data points.\n", t.file, t.points);
    if matches!(t.kind, TableKind::Bond | TableKind::Wall) {
        out += &format!("Tabscale = {} points/nm\n", general(t.scale));
    }
    for &(k, start, end, fitted) in &t.forces_made {
        out += &format!(
            "Generating forces for table {}, boundary conditions: V''' at {}, {} at {}\n",
            k + 1,
            general(start),
            if fitted { "V'''" } else { "V'=0" },
            general(end)
        );
    }
    if t.all_zero {
        out += &format!("\nNOTE: All elements in table {} are zero\n\n", t.file);
    }
    out
}

/// Warnings about forces that are not those of the potential.
fn table_warnings(t: &TableReport) -> impl Iterator<Item = String> {
    t.deviation.iter().map(|(k, n, percent)| {
        format!(
            "\nWARNING: For the {n} non-zero entries for table {k} in {} the forces deviate on \
             average {percent}% from minus the numerical derivative of the potential\n\n",
            t.file
        )
    })
}

/// Runs `gmx mdrun`.
///
/// # Errors
/// For options that make no sense or ask for what is not there, for files that cannot be
/// read or written, and when the simulation fails.
pub fn command(args: &[String], messages: &mut (dyn Write + Send)) -> GmxResult<()> {
    let options = Options::parse(&OPTIONS, args)?;
    if options.switch("h") {
        let text = help("gmx mdrun: runs a simulation of molecular dynamics.", &OPTIONS);
        return say(messages, &text);
    }
    check_hardware(&options)?;
    let omp_num_threads = std::env::var("OMP_NUM_THREADS").ok();
    let threads = wanted_threads(&options, omp_num_threads.as_deref())?;
    let positive = |name: &str| -> GmxResult<f64> {
        options
            .number::<f64>(name)?
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(format!("option '-{name}' needs a number")))
    };
    let limits = Limits {
        start: Instant::now(),
        checkpoint_period: positive("cpt")? * 60.0,
        next_checkpoint: 1,
        keep_all: options.switch("cpnum"),
        at_end: options.switch("confout"),
        most: positive("maxh")? * 0.99 * 3600.0,
    };
    let steps_wanted = options.number::<i64>("nsteps")?.unwrap_or(-2);
    if steps_wanted < -2 {
        return Err(invalid(format!("invalid number of steps: {steps_wanted}")));
    }
    let step_out = options.number::<i64>("stepout")?.filter(|&n| n > 0);
    let step_out = step_out.ok_or_else(|| invalid("option '-stepout' needs a positive number"))?;

    let interval = options.number::<i32>("nstlist")?.filter(|&steps| steps > 0);

    let mut names = Names::new(&options)?;
    let input = tpr::read_file(&names.input)?;
    let (Some(mut ir), Some(mtop)) = (input.ir, input.mtop) else {
        return Err(mismatch(format!("{} has no parameters or topology", names.input.display())));
    };
    let start = starting_point(&options, &names, &ir)?;
    let minimizes = Minimization::is_wanted(&ir);
    if minimizes && start.is_some() {
        return Err(invalid("an energy minimization does not go on from a checkpoint"));
    }
    if steps_wanted > -2 && start.is_some() {
        // The number counts from the checkpoint.
        ir.nsteps = -1;
    }
    let mut continuation = match &start {
        Some((checkpoint, append)) => Some(Continuation::new(&ir, checkpoint, *append)?),
        None => None,
    };
    if steps_wanted > -2 {
        match &mut continuation {
            Some(c) => c.set_num_steps(steps_wanted),
            None => ir.nsteps = steps_wanted,
        }
    }
    let vector_kernel = ["GMX_DISABLE_SIMD_KERNELS", "GMX_NOOPTIMIZEDKERNELS"]
        .iter()
        .all(|name| std::env::var_os(name).is_none());
    let card = wanted_card(&options, &ir)?;
    let pme_on_gpu = wants_on_card(&options, "pme", "PME", card.is_some())?;
    let bonded_on_gpu = wants_on_card(&options, "bonded", "bonded forces", card.is_some())?;
    let update_on_gpu = wants_on_card(&options, "update", "the update", card.is_some())?;
    let clusters = if card.is_some() { GPU_CLUSTERS } else { clusters(&ir, vector_kernel) };
    let tuning = match (&mut continuation, &input.state.x) {
        (Some(c), _) => c.tune_pair_list(&mtop, interval, clusters)?,
        (None, Some(x)) => {
            tune_pair_list(&mut ir, &mtop, x, &input.state.box_, interval, clusters)?
        }
        (None, None) => return Err(mismatch("a run needs positions")),
    };
    let run_input = continuation.as_ref().map_or(&ir, Continuation::input);
    let append = start.as_ref().is_some_and(|(_, append)| *append);
    if start.is_some() && !append {
        names.number(run_input.simulation_part);
    } else if !options.switch("append") {
        names.number(1);
    }

    let writes = |keys: &[&str]| {
        keys.iter().any(|key| matches!(setting(run_input, key), Some(KvtValue::Int(1..))))
    };
    // An energy minimization writes its last point in any case, and nothing compressed.
    let with_trajectory = minimizes || writes(&["nstxout", "nstvout", "nstfout"]);
    let with_compressed = !minimizes && writes(&["nstxout-compressed"]);
    let with_extension = |file: &String| match Path::new(file).extension() {
        None => format!("{file}.xvg"),
        Some(_) => file.clone(),
    };
    let table_files: Vec<String> = options.list("tableb").iter().map(with_extension).collect();
    let read_table = |file: &str| {
        let path = library_file(file);
        xvg::read(&std::fs::read(&path).map_err(failed("read", &path))?)
    };
    let wall_file = names.wall_tables.to_string_lossy().into_owned();
    if options.is_set("table") && !library_file(&wall_file).exists() {
        // It only gives the names of the others, but upstream wants to have it.
        return Err(invalid(format!("File '{wall_file}' does not exist or is not accessible.")));
    }
    let (wall_tables, mut tables) = read_wall_tables(run_input, &mtop, &wall_file, read_table)?;
    let reading_walls = (!wall_tables.is_empty()).then(|| {
        let (groups, walls) = (wall_tables[0].len(), wall_tables.len());
        format!("Reading user tables for {groups} energy groups with {walls} walls\n")
    });
    let (bonded_tables, of_bonds) = read_bonded_tables(&mtop, &table_files, read_table)?;
    tables.extend(of_bonds);
    let dynamics_options = DynamicsOptions {
        bonded_tables,
        wall_tables,
        vector_kernel,
        gpu: card.as_ref().map(|c| c.id),
        pme_on_gpu,
        bonded_on_gpu,
        update_on_gpu,
        dynamic_pruning: std::env::var_os("GMX_DISABLE_DYNAMICPRUNING").is_none(),
        threads,
        ..DynamicsOptions::default()
    };

    // Everything is tried without output first, so that no file changes for a run that
    // cannot start.
    let (state, trial_options) = (&input.state, dynamics_options.clone());
    let trial = match &continuation {
        _ if minimizes => None,
        Some(c) => Some(Dynamics::resume(c, &mtop, state, trial_options, &mut ())?),
        None => Some(Dynamics::new(&ir, &mtop, state, trial_options, &mut ())?),
    };
    let threads = match &trial {
        Some(trial) => trial.threads(),
        None => {
            let options = dynamics_options.clone();
            Minimization::new(&ir, &mtop, state, options, false, &mut ())?.threads()
        }
    };
    // Lines for these are written in dynamics only.
    let pull_names = if minimizes { [None, None] } else { names.pull_files(run_input)? };

    let with_dhdl = !minimizes && writes_dhdl_file(run_input);
    let (log, trajectory, compressed, energies);
    let (mut free_energy, mut pull);
    if append {
        let known = start.iter().flat_map(|(c, _)| &c.output_files);
        let mut open: Vec<Output> = known.map(Output::open).collect::<GmxResult<_>>()?;
        if let Some(file) = open.first() {
            lock(file)?;
        }
        for (file, known) in open.iter_mut().zip(start.iter().flat_map(|(c, _)| &c.output_files)) {
            file.check(known)?;
        }
        open.iter_mut().try_for_each(Output::truncate)?;
        let mut take =
            |path: &Path| open.iter().position(|o| o.path == path).map(|i| open.swap_remove(i));
        let missing = || mismatch("the checkpoint does not know the log and the energy file");
        log = take(&names.log).ok_or_else(missing)?;
        energies = take(&names.energies).ok_or_else(missing)?;
        // The run input may have changed what is written.
        let mut trajectory_file = |path: &Path, wanted: bool| match take(path) {
            Some(file) => Ok(wanted.then_some(file)),
            None => wanted.then(|| Output::create(path, messages)).transpose(),
        };
        trajectory = trajectory_file(&names.trajectory, with_trajectory)?;
        compressed = trajectory_file(&names.compressed, with_compressed)?;
        free_energy = trajectory_file(&names.free_energy, with_dhdl)?;
        pull = [None, None];
        for (out, name) in pull.iter_mut().zip(&pull_names) {
            *out = name.as_ref().map(|n| trajectory_file(n, true)).transpose()?.flatten();
        }
    } else {
        let mut create = |path: &Path| Output::create(path, messages);
        log = create(&names.log)?;
        lock(&log)?;
        trajectory = with_trajectory.then(|| create(&names.trajectory)).transpose()?;
        compressed = with_compressed.then(|| create(&names.compressed)).transpose()?;
        energies = create(&names.energies)?;
        free_energy = with_dhdl.then(|| create(&names.free_energy)).transpose()?;
        pull = [None, None];
        for (out, name) in pull.iter_mut().zip(&pull_names) {
            *out = name.as_ref().map(|n| create(n)).transpose()?;
        }
    }
    let comment = format!("Created by {VERSION}\n");
    if let Some(out) = free_energy.as_mut().filter(|_| !append) {
        out.write(dhdl_header(run_input, false, &comment, XvgFormat::Xmgrace)?.as_bytes())?;
    }
    if let Some(pulling) = trial.as_ref().and_then(Dynamics::pull).filter(|_| !append) {
        for (out, file) in pull.iter_mut().zip(PULL_FILES) {
            if let Some(out) = out {
                out.write(pull_header(pulling, file, &comment, XvgFormat::Xmgrace)?.as_bytes())?;
            }
        }
    }
    drop(trial);
    let compressed_group = AtomGroupType::CompressedPositionOutput;
    let in_group: Vec<usize> = (0..input.state.x.as_ref().map_or(0, Vec::len))
        .filter(|&i| mtop.groups.group_of(compressed_group, i) == 0)
        .collect();
    let all = in_group.len() == input.state.x.as_ref().map_or(0, Vec::len);
    let precision = match setting(run_input, "x-compression-precision") {
        Some(KvtValue::Float(p)) => *p,
        Some(KvtValue::Double(p)) => *p as f32,
        _ => 1000.0,
    };
    let mut files = Files {
        messages,
        names,
        log,
        trajectory,
        compressed,
        energies,
        free_energy,
        pull,
        precision,
        compressed_atoms: (!all).then_some(in_group),
        limits,
        last: None,
    };
    let end = if run_input.nsteps < 0 {
        "no end".to_owned()
    } else {
        format!("until step {}", run_input.init_step.saturating_add(run_input.nsteps))
    };
    let title = format!(
        "{}{VERSION}: gmx mdrun, started at {}\nRun input {}, '{}', {} atoms\n",
        if append {
            "\nRestarting from checkpoint, appending to previous log file.\n\n"
        } else {
            ""
        },
        date(SystemTime::now()),
        files.names.input.display(),
        mtop.name,
        mtop.natoms,
    ) + &format!(
        "Part {}, from step {}, {end}\n\n",
        run_input.simulation_part, run_input.init_step
    );
    files.log(&title)?;
    say(files.messages, &title)?;
    let kernel = match gmx_simd::Level::widest().width() {
        _ if card.is_some() => "GPU",
        _ if !uses_vector_kernel(run_input, vector_kernel) => "plain-C",
        16 => "SIMD2xMM",
        _ => "SIMD4xM",
    };
    files.log(&format!(
        "Using {kernel} {}x{} nonbonded short-range kernels\n\n",
        clusters.i, clusters.j
    ))?;
    if let Some(card) = &card {
        let more =
            [(bonded_on_gpu, "bonded forces"), (pme_on_gpu, "PME"), (update_on_gpu, "the update")];
        let more: Vec<&str> = more.iter().filter(|m| m.0).map(|m| m.1).collect();
        let parts = match more.split_last() {
            None => String::new(),
            Some((last, [])) => format!(" and {last}"),
            Some((last, others)) => format!(", {} and {last}", others.join(", ")),
        };
        let on = format!(
            "Short-range forces{parts} are computed on card {}: {} ({})\n\n",
            card.id, card.name, card.interface
        );
        files.log(&on)?;
        say(files.messages, &on)?;
        if card.class == Class::Software {
            let slow = "NOTE: This is not a graphics card but a program that runs its kernels on \
                        the processor.\n      It is for tests, and much slower than -nb cpu.\n\n";
            files.log(slow)?;
            say(files.messages, slow)?;
        }
    }
    files.log(&format!("Using {threads} thread{}\n\n", if threads == 1 { "" } else { "s" }))?;
    for message in tuning {
        let message = message + "\n\n";
        files.log(&message)?;
        say(files.messages, &message)?;
    }
    if let Some(text) = reading_walls {
        files.log(&text)?;
    }
    for table in &tables {
        files.log(&describe_table(table))?;
        for warning in table_warnings(table) {
            files.log(&warning)?;
            say(files.messages, &warning)?;
        }
    }
    let mut signals = Signals::new(options.switch("reprod"))?;

    if minimizes {
        let verbose = options.switch("v");
        let mut run =
            Minimization::new(&ir, &mtop, &input.state, dynamics_options, verbose, &mut files)?;
        if !run.pair_lists().is_empty() {
            files.log(&format!("{}\n", run.pair_lists()))?;
        }
        let mut w = XdrWriter::new();
        edr::write_names(&mut w, run.energy_names())?;
        files.energies.write(w.as_bytes())?;
        // A signal ends the search; the lowest point so far is written.
        while !signals.arrived() && run.step(&mut files)? {}
        run.finish(&mut files)?;
        write_structure(&mut files, &ir, &mtop, false)?;
        run.report(&mut files)?;
        let steps = run.steps_done();
        let accounting = run.wall_cycles().table(threads);
        drop(run);
        let seconds = files.limits.start.elapsed().as_secs_f64();
        files.log(&format!(
            "{accounting}\nFinished mdrun after {steps} steps and {seconds:.1} s, {}\n",
            date(SystemTime::now())
        ))?;
        files.outputs().try_for_each(Output::flush)?;
        return say(files.messages, &format!("Finished after {steps} steps and {seconds:.1} s\n"));
    }
    let mut run = match &continuation {
        Some(c) => Dynamics::resume(c, &mtop, &input.state, dynamics_options, &mut files)?,
        None => Dynamics::new(&ir, &mtop, &input.state, dynamics_options, &mut files)?,
    };
    if !run.pair_lists().is_empty() {
        files.log(&format!("{}\n", run.pair_lists()))?;
    }
    if !append {
        let mut w = XdrWriter::new();
        edr::write_names(&mut w, run.energy_names())?;
        files.energies.write(w.as_bytes())?;
    }
    let verbose = options.switch("v");
    let mut stopped = false;
    loop {
        let step = run.next_step();
        let every = i64::from(run_input.nstlist);
        let search = every <= 0 || step % every == 0;
        if signals.arrived() {
            let when = if signals.at_once() { "at" } else { "at the next search for pairs from" };
            let text = format!("\n\nReceived a signal, stopping {when} step {step}\n\n");
            files.log(&text)?;
            say(files.messages, &text)?;
        }
        let time_is_up = search && files.limits.time_is_up();
        let stop = !stopped && (time_is_up || search && signals.count > 0 || signals.at_once());
        if stop {
            stopped = true;
            let why = if time_is_up { "the time is up, " } else { "" };
            let text = format!("\nStep {step}: {why}this is the last step\n");
            files.log(&text)?;
            say(files.messages, &text)?;
        }
        if verbose && step % step_out == 0 {
            say(files.messages, &format!("step {step}\n"))?;
        }
        if !run.step(stop, &mut files)? {
            break;
        }
    }
    let summary = run.log_summary()?;
    let last_step = run.next_step() - 1;
    let spent = run.wall_cycles().seconds(Counter::Run);
    let accounting = run.wall_cycles().table(threads)
        + &performance(spent, run.steps_done(), run_input.delta_t, mtop.natoms as usize, threads);
    let complete = run_input.nsteps >= 0 && last_step == run_input.init_step + run_input.nsteps;
    drop(run);
    if complete && options.switch("confout") {
        write_structure(&mut files, run_input, &mtop, true)?;
    }
    let seconds = files.limits.start.elapsed().as_secs_f64();
    files.log(&format!(
        "{summary}{accounting}\nFinished mdrun at step {last_step} after {seconds:.1} s, {}\n",
        date(SystemTime::now())
    ))?;
    files.outputs().try_for_each(Output::flush)?;
    say(files.messages, &format!("Finished at step {last_step} after {seconds:.1} s\n"))
}

/// Makes sure that no other run writes to the same files (`lockLogFile`). The lock is of the
/// kind that upstream uses, so that both programs respect each other. It ends when any
/// handle of the file is closed.
fn lock(log: &Output) -> GmxResult<()> {
    if try_lock(log.file.get_ref()).map_err(failed("lock", &log.path))? {
        return Ok(());
    }
    Err(GmxError::FileIo(format!(
        "{} is locked. Is the simulation running already?",
        log.path.display()
    )))
}

/// Whether the file could be locked; `false` if another program has the lock.
#[cfg(unix)]
fn try_lock(file: &File) -> std::io::Result<bool> {
    use rustix::fs::{FlockOperation, fcntl_lock};
    use rustix::io::Errno;
    match fcntl_lock(file, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => Ok(true),
        Err(Errno::ACCESS | Errno::AGAIN) => Ok(false),
        Err(e) => Err(e.into()),
    }
}

#[cfg(not(unix))]
fn try_lock(file: &File) -> std::io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(std::fs::TryLockError::WouldBlock) => Ok(false),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Signals that ask the run to end (`StopConditionSignal`).
struct Signals {
    /// Set by a signal, and taken back when the loop has seen it.
    caught: Arc<AtomicBool>,
    /// The next signal ends the program.
    last: Arc<AtomicBool>,
    count: u32,
    /// Only stop where the run can go on exactly.
    exact: bool,
}

impl Signals {
    fn new(exact: bool) -> GmxResult<Self> {
        let out = Self { caught: Arc::default(), last: Arc::default(), count: 0, exact };
        #[cfg(unix)]
        for signal in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
            use signal_hook::flag;
            flag::register_conditional_default(signal, Arc::clone(&out.last))
                .and_then(|_| flag::register(signal, Arc::clone(&out.caught)))
                .map_err(|e| GmxError::Internal(format!("cannot handle signals: {e}")))?;
        }
        Ok(out)
    }

    /// Whether a signal came since the last call.
    fn arrived(&mut self) -> bool {
        let arrived = self.caught.swap(false, Ordering::Relaxed);
        if arrived {
            self.count += 1;
            self.last.store(self.count >= 2, Ordering::Relaxed);
        }
        arrived
    }

    /// The run ends with this step, wherever that is.
    fn at_once(&self) -> bool {
        self.count >= 2 && !self.exact
    }
}

/// The structure at the end, with whole molecules unless the box deforms.
fn write_structure(
    files: &mut Files<'_>,
    ir: &InputRec,
    mtop: &Mtop,
    dynamics: bool,
) -> GmxResult<()> {
    let Some(state) = files.last.take() else { return Ok(()) };
    let (mut x, b) = (state.x, state.barostat.box_);
    // An energy minimization writes its positions as they are, and has told about it.
    if dynamics && !ir.periodic_mols && ir.deform == [[0.0; 3]; 3] {
        make_molecules_whole(mtop, pbc_type(ir)?, &b, &mut x, None)?;
    }
    let atoms: Vec<GroAtom> = mtop
        .residue_of_atoms()
        .into_iter()
        .zip(mtop.atoms())
        .map(|((resnr, resname), atom)| GroAtom {
            resnr,
            resname: resname.to_owned(),
            name: atom.name.to_owned(),
        })
        .collect();
    if dynamics {
        say(files.messages, "\nWriting final coordinates.\n")?;
    }
    let path = files.names.structure.clone();
    back_up(&path, files.messages)?;
    gro::write_file(&path, &mtop.name, &atoms, &x, dynamics.then_some(&state.v[..]), &b)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn names(line: &str) -> GmxResult<Names> {
        let args: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        Names::new(&Options::parse(&OPTIONS, &args)?)
    }

    #[test]
    fn files_get_their_names() {
        let n = names("").unwrap();
        assert_eq!(n.input, Path::new("topol.tpr"));
        assert_eq!((n.from, n.log), (None, "md.log".into()));
        let mut n = names("-deffnm dir/run.a -cpi -c end -s x.tpr").unwrap();
        assert_eq!(n.input, Path::new("x.tpr"));
        assert_eq!(n.from.as_deref(), Some(Path::new("dir/run.a.cpt")));
        assert_eq!(n.energies, Path::new("dir/run.a.edr"));
        n.number(2);
        assert_eq!(n.structure, Path::new("end.part0002.gro"));
        assert_eq!(n.energies, Path::new("dir/run.a.part0002.edr"));
        assert_eq!(n.checkpoint, Path::new("dir/run.a.cpt"));
        assert!(is_numbered("dir/run.a.part0002.log"));
        assert!(!is_numbered("run.a.log") && !is_numbered("part0002"));
        assert!(names("-o a.xtc").is_err() && names("-c a.pdb").is_err());
        assert_eq!(names("-cpi b.cpt").unwrap().from.as_deref(), Some(Path::new("b.cpt")));
    }

    #[test]
    fn dates_are_those_of_the_calendar() {
        let at = |s| date(UNIX_EPOCH + Duration::from_secs(s));
        assert_eq!(at(0), "1970-01-01 00:00:00 UTC");
        assert_eq!(at(951_782_399), "2000-02-28 23:59:59 UTC");
        assert_eq!(at(951_782_400), "2000-02-29 00:00:00 UTC");
        assert_eq!(at(1_798_761_599), "2026-12-31 23:59:59 UTC");
    }

    #[test]
    fn numbers_of_threads() {
        let wanted = |args: &str, variable: Option<&str>| {
            let args: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
            wanted_threads(&Options::parse(&OPTIONS, &args).unwrap(), variable).ok()
        };
        assert_eq!(wanted("", None), Some(0));
        assert_eq!(wanted("-nt 3", None), Some(3));
        assert_eq!(wanted("-ntomp 3 -nt 3", Some("3")), Some(3));
        for (text, number) in [("4", Some(4)), (" 4,1", Some(4)), ("0", None), ("-2", None)] {
            assert_eq!(wanted("", Some(text)), number, "{text}");
        }
        for args in ["-nt 2 -ntomp 3", "-nt 200", "-ntomp -1"] {
            assert_eq!(wanted(args, None), None, "{args}");
        }
        assert_eq!(wanted("-ntomp 2", Some("4")), None);
        assert_eq!(wanted("-nt 2", Some("4")), None);
    }
}
