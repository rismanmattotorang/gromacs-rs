// SPDX-License-Identifier: LGPL-2.1-or-later
//! File formats of gromacs-rs (layer L0).
//!
//! Phase 2a builds this crate one port unit at a time. Present so far:
//!
//! * [`xdr`]: the XDR (RFC 4506) primitives all binary GROMACS formats are made of;
//! * [`xdr3d`]: the lossy compressed coordinate block of XTC files (`xdr3dfcoord`),
//!   bit-exact with GROMACS in both directions;
//! * [`xtc`]: XTC trajectory frames and files;
//! * [`gro`]: GRO structure files and trajectories;
//! * [`g96`]: GROMOS-96 structure files and trajectories;
//! * [`index`]: index files, default index groups and residue types;
//! * [`edr`], [`cpt`], [`pdb`]: energy files, checkpoints and PDB files;
//! * [`xvg`]: headers and legends of graph files;
//! * [`trr`]: TRR trajectory frames and files, single and double precision;
//! * [`tpr`]: the run input file reader (topology, coordinates, simulation parameters),
//!   file versions 58 to 140.
//!
//! Everything works on byte buffers in memory; opening, seeking and file locking belong
//! to the frame-level readers and writers that come next.
#![forbid(unsafe_code)]

pub mod atom_properties;
pub mod cpt;
pub mod ctext;
pub mod edr;
pub mod g96;
pub mod gro;
pub mod index;
pub mod kvt;
pub mod md5;
pub mod pdb;
mod serializer;
pub mod tpr;
pub mod trr;
pub mod xdr;
pub mod xdr3d;
pub mod xtc;
pub mod xvg;

pub use xdr::{XdrReader, XdrWriter};
