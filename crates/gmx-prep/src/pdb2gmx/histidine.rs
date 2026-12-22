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
// Ported from: src/gromacs/gmxpreprocess/hizzie.cpp @ ee69e670

//! Which nitrogens of a histidine have a hydrogen, by the hydrogen bonds that they can make.

use gmx_core::math::{add, norm2, scale, sub};
use gmx_core::{GmxResult, RVec};

use super::dialog::Dialog;
use super::invalid;
use super::model::Model;

/// Atoms of proteins and water that accept hydrogen bonds.
const ACCEPTORS: [&str; 9] = ["O", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "OW"];

/// The cosine of the angle between two vectors (`cos_angle`).
pub(super) fn cos_angle(a: RVec, b: RVec) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (a, b) in a.map(f64::from).into_iter().zip(b.map(f64::from)) {
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    let product: f64 = aa * bb;
    let cos = if product > 0.0 { (ab * (1.0 / product.sqrt())) as f32 } else { 1.0 };
    cos.clamp(-1.0, 1.0)
}

/// Where a hydrogen would be on a ring atom between two others (`calc_ringh`).
fn ring_hydrogen(at: RVec, b: RVec, c: RVec) -> RVec {
    let out = add(sub(at, b), sub(at, c));
    let factor = (0.1 / f64::from(norm2(out).sqrt())) as f32;
    add(scale(factor, out), at)
}

/// Whether a ring nitrogen with a hydrogen at `h` makes a hydrogen bond (`chk_hbonds`).
fn makes_bond(model: &Model, nitrogen: usize, h: RVec, min_angle: f32, max_dist: f32) -> bool {
    let from = &model.atoms[nitrogen];
    model.atoms.iter().enumerate().any(|(j, a)| {
        // No acceptor is in a ring.
        j != nitrogen && ACCEPTORS.contains(&a.name.as_str()) && {
            let cos = cos_angle(sub(from.x, h), sub(a.x, h));
            let angle = (180.0 / std::f64::consts::PI * f64::from(cos.acos())) as f32;
            norm2(sub(from.x, a.x)) < max_dist * max_dist && angle > min_angle
        }
    })
}

/// Chooses the building block for each residue `HIS` (`set_histp`): `HISH` if both nitrogens
/// make hydrogen bonds to an acceptor closer than `max_dist` (nm) at more than `min_angle`
/// (degrees), `HISD` if only ND1 does, and else `HISE`.
///
/// # Errors
/// `InvalidInput` if a ring is not complete.
pub(super) fn choose_histidines(
    model: &mut Model,
    min_angle: f32,
    max_dist: f32,
    dialog: &mut Dialog,
) -> GmxResult<()> {
    for r in 0..model.residues.len() {
        if !model.residues[r].info.name.eq_ignore_ascii_case("HIS") || model.first_atom(r).is_none()
        {
            continue;
        }
        let number = model.residues[r].info.nr;
        let find = |name: &str| {
            model
                .atoms
                .iter()
                .rposition(|a| a.residue() == r && a.name == name)
                .ok_or_else(|| invalid(format!("Incomplete ring in HIS{number}")))
        };
        let [cg, cd2, ce1, nd1, ne2] =
            [find("CG"), find("CD2"), find("CE1"), find("ND1"), find("NE2")];
        let [cg, cd2, ce1, nd1, ne2] = [cg?, cd2?, ce1?, nd1?, ne2?];
        let x = |i: usize| model.atoms[i].x;
        let bonds =
            |i, b, c| makes_bond(model, i, ring_hydrogen(x(i), x(b), x(c)), min_angle, max_dist);
        let block = match (bonds(nd1, cg, ce1), bonds(ne2, ce1, cd2)) {
            (true, true) => "HISH",
            (true, false) => "HISD",
            (false, _) => "HISE",
        };
        dialog.say(&format!("Will use {block} for residue {number}"))?;
        model.residues[r].block = Some(block.to_owned());
    }
    Ok(())
}
