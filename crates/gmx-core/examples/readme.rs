//! The example shown in the README: a minimum-image distance and a per-atom random stream.
#![allow(clippy::print_stdout)]

use gmx_core::GmxResult;
use gmx_core::pbc::{Pbc, PbcType};
use gmx_core::random::{RandomDomain, ThreeFry2x64, UniformRealDistribution};

fn main() -> GmxResult<()> {
    // Minimum-image distance in a rhombic-dodecahedron-like triclinic box (nm).
    let cell = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [2.5, 2.5, 3.535_534]];
    let pbc = Pbc::new(PbcType::Xyz, &cell)?;
    let dx = pbc.dx([0.1, 0.2, 0.3], [4.9, 4.8, 3.4]);

    // A per-atom random stream: same numbers on any number of ranks, threads or devices.
    let mut rng = ThreeFry2x64::<8>::new(2027, RandomDomain::Thermostat);
    rng.restart(/* step */ 1000, /* global atom index */ 42)?;
    let u: f32 = UniformRealDistribution::standard().sample(&mut rng)?;

    println!("dx = {dx:?} nm, u = {u}");
    Ok(())
}
