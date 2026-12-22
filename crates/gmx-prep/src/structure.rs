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
// Ported from: src/gromacs/fileio/confio.cpp @ ee69e670
// Ported from: src/gromacs/fileio/trxio.cpp @ ee69e670
// Ported from: src/gromacs/gmxpreprocess/grompp.cpp @ ee69e670
//! The files that a run can take its positions and velocities from.
//!
//! # Differences from GROMACS
//! * Structures in mmCIF and ESPResSo files, and trajectories in TNG and H5MD files, are not
//!   implemented.

use std::path::Path;

use gmx_core::math::is_triclinic;
use gmx_core::{GmxError, GmxResult, Matrix3, RVec};
use gmx_io::cpt::Checkpoint;
use gmx_io::edr::EdrReader;
use gmx_io::tpr::InputRec;
use gmx_io::trr::{self, TrrFrame};
use gmx_io::xdr::XdrReader;
use gmx_io::{g96, gro, pdb, tpr};
use gmx_topology::mtop::{AtomGroupType, SimulationGroups};

use crate::groups::all_atoms;
use crate::mdp::general;
use crate::parameter_checks::{barostat, is_velocity_verlet, thermostat};

pub(crate) fn read_file(path: &Path) -> GmxResult<Vec<u8>> {
    std::fs::read(path)
        .map_err(|e| GmxError::FileIo(format!("Cannot read {}: {e}", path.display())))
}

pub(crate) fn extension(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// A structure (`read_tps_conf`).
#[derive(Debug, Clone, Default)]
pub(crate) struct Structure {
    /// The names of the atoms.
    pub(crate) names: Vec<String>,
    /// Their positions.
    pub(crate) x: Vec<RVec>,
    /// Their velocities, zero if the file has none.
    pub(crate) v: Vec<RVec>,
    pub(crate) box_: Matrix3,
}

/// Reads a structure file of the format that its name says.
///
/// # Errors
/// The file cannot be read, or not in this format.
pub(crate) fn read(path: &Path) -> GmxResult<Structure> {
    let data = read_file(path)?;
    let still = |n: usize| vec![[0.0; 3]; n];
    Ok(match extension(path).as_str() {
        "gro" => {
            let f = gro::read_conf(&data)?;
            let names = f.atoms.into_iter().map(|a| a.name).collect();
            Structure { names, x: f.x, v: f.v, box_: f.box_ }
        }
        "g96" => {
            let (_, f) = g96::read_conf(&data)?;
            let n = f.x.len();
            let names =
                f.atoms.map_or(vec![String::new(); n], |a| a.into_iter().map(|a| a.name).collect());
            let v = f.v.unwrap_or_else(|| still(n));
            Structure { names, x: f.x, v, box_: f.box_.unwrap_or_default() }
        }
        "pdb" | "ent" | "brk" => {
            let m = pdb::read_conf(&data)?;
            let names = m.atoms.into_iter().map(|a| a.name).collect();
            Structure { names, v: still(m.x.len()), x: m.x, box_: m.box_ }
        }
        "tpr" => {
            let t = tpr::read_without_inputrec(&data)?;
            let atoms = t.mtop.as_ref().map(all_atoms).transpose()?.unwrap_or_default();
            let n = atoms.len();
            Structure {
                names: atoms.atomname,
                x: t.state.x.unwrap_or_else(|| still(n)),
                v: t.state.v.unwrap_or_else(|| still(n)),
                box_: t.state.box_,
            }
        }
        "cif" | "esp" => {
            return Err(GmxError::NotImplemented(format!(
                "Reading {} as a structure",
                path.display()
            )));
        }
        _ => {
            return Err(GmxError::InvalidInput(format!(
                "The name of {} is not that of a structure file",
                path.display()
            )));
        }
    })
}

/// What a run goes on from.
#[derive(Debug, Clone)]
pub(crate) struct Start {
    pub(crate) x: Vec<RVec>,
    pub(crate) v: Option<Vec<RVec>>,
    pub(crate) box_: Option<Matrix3>,
    pub(crate) time: f64,
}

const INCOMPLETE: &str = "Can not start from an incomplete frame";

/// The frame of a trajectory to start from: the last, or the first at `time` or later.
fn choose_frame(data: &[u8], path: &Path, velocities: bool, time: f32) -> GmxResult<Start> {
    let mut r = XdrReader::new(data);
    let mut chosen: Option<TrrFrame> = None;
    let single = |t: f64| f64::from(t as f32);
    let is_early = |f: &TrrFrame| time == -1.0 || single(f.time) < f64::from(time);
    while chosen.as_ref().is_none_or(is_early) {
        match trr::read_frame(&mut r) {
            Ok(None) => break,
            Ok(Some(f)) if f.x.is_none() || (velocities && f.v.is_none()) => {}
            Ok(Some(f)) => {
                if chosen.as_ref().is_some_and(|c| c.natoms != f.natoms) {
                    return Err(GmxError::InconsistentInput(format!(
                        "The number of atoms changes in {}",
                        path.display()
                    )));
                }
                chosen = Some(f);
            }
            // What comes before a frame that is cut short can be used.
            Err(GmxError::FileIo(_)) if chosen.is_some() => break,
            Err(GmxError::FileIo(_)) => return Err(GmxError::InvalidInput(INCOMPLETE.into())),
            Err(e) => return Err(e),
        }
    }
    let frame = chosen.ok_or_else(|| no_frame(path))?;
    let v = frame.v.map(|v| v.to_f32()).filter(|_| velocities);
    Ok(Start {
        x: frame.x.map(|x| x.to_f32()).unwrap_or_default(),
        v,
        box_: frame.box_.map(|b| b.map(|v| v.map(|c| c as f32))),
        time: single(frame.time),
    })
}

fn no_frame(path: &Path) -> GmxError {
    GmxError::InvalidInput(format!(
        "Did not find a frame with coordinates in file {}",
        path.display()
    ))
}

/// Reads a checkpoint or a trajectory. The velocities are left out if they are not wanted
/// or there is no frame with them.
///
/// # Errors
/// The file cannot be read, or has no frame with positions.
pub(crate) fn read_start(
    path: &Path,
    velocities: bool,
    time: f32,
    log: &mut Vec<String>,
) -> GmxResult<Start> {
    let data = read_file(path)?;
    let start = match extension(path).as_str() {
        "cpt" => {
            let c = Checkpoint::from_bytes(&data)?;
            if c.header.modular_simulator {
                return Err(GmxError::NotImplemented(
                    "Starting from a checkpoint of the modular simulator".into(),
                ));
            }
            Start {
                x: c.state.x.ok_or_else(|| no_frame(path))?,
                v: c.state.v.filter(|_| velocities),
                box_: c.state.box_,
                time: c.header.time,
            }
        }
        "trr" => {
            let with = if velocities { Some(choose_frame(&data, path, true, time)) } else { None };
            match with {
                Some(Ok(start)) => start,
                Some(Err(e)) if e.message() == INCOMPLETE => return Err(e),
                Some(Err(_)) | None => choose_frame(&data, path, false, time)?,
            }
        }
        "tng" | "h5md" => {
            return Err(GmxError::NotImplemented(format!(
                "Reading {} as a trajectory",
                path.display()
            )));
        }
        _ => {
            return Err(GmxError::InvalidInput(format!(
                "The name of {} is not that of a trajectory with full precision",
                path.display()
            )));
        }
    };
    if velocities && start.v.is_none() {
        log.push(format!(
            "WARNING: Did not find a frame with velocities in file {},\n         all velocities \
             will be set to zero!",
            path.display()
        ));
    }
    log.push(format!("Using frame at t = {} ps", general(start.time)));
    Ok(start)
}

/// The box velocities at a time, from an energy file (`get_enx_state`). The variables of the
/// thermostat must be there, too, but run input files do not have them.
///
/// # Errors
/// The file cannot be read, or something is not in it.
pub(crate) fn box_velocities(
    path: &Path,
    time: f64,
    groups: &SimulationGroups,
    ir: &InputRec,
) -> GmxResult<Option<Matrix3>> {
    const ELEMENTS: [(&str, usize, usize); 6] =
        [("XX", 0, 0), ("YY", 1, 1), ("ZZ", 2, 2), ("YX", 1, 0), ("ZX", 2, 0), ("ZY", 2, 1)];
    let data = read_file(path)?;
    let mut reader = EdrReader::new(&data)?;
    let names = reader.names().to_vec();
    let frame = loop {
        match reader.next_frame()? {
            // GROMACS has the time in single precision.
            Some(f) if f.t == f64::from(time as f32) => break f,
            Some(_) => {}
            None => {
                return Err(GmxError::InvalidInput(format!(
                    "Could not find frame with time {} in '{}'",
                    gmx_io::ctext::fmt_f(f64::from(time as f32), 0, 6),
                    path.display()
                )));
            }
        }
    };
    let mut velocities = None;
    if ir.epc == barostat::PARRINELLO_RAHMAN {
        let count = if is_triclinic(&ir.compress) { 6 } else { 3 };
        let mut v = Matrix3::default();
        for (name, i, j) in &ELEMENTS[..count] {
            v[*i][*j] = frame.energy(&names, &format!("Box-Vel-{name}"))?.e as f32;
        }
        velocities = Some(v);
    }
    if ir.etc == thermostat::NOSE_HOOVER {
        let has_chains = is_velocity_verlet(ir.e_i) && ir.epc != barostat::MTTK;
        for group in &groups.groups[AtomGroupType::TemperatureCoupling as usize] {
            let group = usize::try_from(*group).ok().and_then(|g| groups.group_names.get(g));
            let group = group.map_or("", String::as_str);
            for link in 0..ir.opts.nhchainlength {
                let link = if has_chains { format!("-{link}") } else { String::new() };
                frame.energy(&names, &format!("Xi{link}-{group}"))?;
                frame.energy(&names, &format!("vXi{link}-{group}"))?;
            }
        }
    }
    Ok(velocities)
}
