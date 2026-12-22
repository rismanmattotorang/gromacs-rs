#!/bin/sh
# Regenerates the forces and energies in this directory with `gmx mdrun` of the pinned
# GROMACS (`cargo xtask oracle build` first). mdrun evaluates the starting coordinates of a
# run input file once, with its own pair search and the plain reference kernels: the SIMD
# kernels compute the Ewald correction analytically and differ from the tabulated one by
# up to 3e-5 of the energy.
# Usage: tests/refdata/mdrun/generate.sh   (from the repository root)
set -eu
ROOT=$(pwd)
GMX="$ROOT/target/oracle/build/bin/gmx"
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
OUT="$ROOT/tests/refdata/mdrun"
export GMX_DISABLE_SIMD_KERNELS=1
export GMXLIB="$ROOT/vendors/gromacs/share/top"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

# No constraints and no velocities change the coordinates before the first forces.
COMMON="integrator=md;nsteps=0;continuation=yes;constraints=none;nstenergy=1;nstcalcenergy=1;tcoupl=no;pcoupl=no;gen-vel=no;ld-seed=1993"

# name system "mdp lines separated by ;"
make() {
    name=$1; sys=$2; mdp=$3
    printf '%s\n' "$COMMON;$mdp" | tr ';' '\n' > "$name.mdp"
    ndx=""
    [ -f "$DB/$sys.ndx" ] && ndx="-n $DB/$sys.ndx"
    conf="$DB/$sys.gro"
    [ -f "$conf" ] || conf="$DB/$sys.g96"
    # Restraints only do something when the atoms are not where they are held.
    "$GMX" -quiet editconf -f "$conf" -o restraints.gro -translate 0.03 -0.02 0.05 \
        > "$name.log" 2>&1
    "$GMX" -quiet grompp -f "$name.mdp" -c "$conf" -p "$DB/$sys.top" $ndx \
        -o "$name.tpr" -po "$name.out.mdp" -maxwarn 20 -r restraints.gro > "$name.log" 2>&1 \
        || { echo "FAIL  $name"; grep -A4 ERROR "$name.log"; exit 1; }
    cp "$name.tpr" "$OUT/$name.tpr"
    run "$name" "$name.tpr"
}

# Energies at step 0 with all digits of single precision, forces as a .trr file.
run() {
    name=$1; tpr=$2
    "$GMX" -quiet mdrun -s "$tpr" -nsteps 0 -deffnm "$name.run" -ntmpi 1 -ntomp 1 > "$name.md.log" 2>&1 \
        || { echo "FAIL  $name"; tail -30 "$name.md.log"; exit 1; }
    "$GMX" -quiet dump -e "$name.run.edr" 2>/dev/null \
        | grep -E '(\(SR\)|SR:|-14|Bond|U-B|Angle|Dih|recip|Potential|Disper|Pres. DC|Vir-|Position Rest)' | grep -E 'e[+-][0-9]+' \
        > "$OUT/$name.energies" || true
    [ -f "$name.run.trr" ] && cp "$name.run.trr" "$OUT/$name.trr"
    echo "ok    $name"
}

make villin-rf   villin           "nstfout=1;coulombtype=Reaction-Field;epsilon-rf=78;rcoulomb=0.9;rvdw=0.9;vdw-modifier=force-switch;rvdw-switch=0.7"
make spc216-rf   spc216           "nstfout=1;coulombtype=Reaction-Field;epsilon-rf=0;rcoulomb=0.85;rvdw=0.85"
make methanol-pme spc-and-methanol "coulombtype=PME;rcoulomb=1.0;rvdw=0.8;fourier-spacing=0.12;energygrps=Methanol SOL"
make spc216-pme  spc216           "nstfout=1;coulombtype=PME;rcoulomb=0.85;rvdw=0.85;fourier-spacing=0.12"
make villin-pme  villin           "nstfout=1;coulombtype=PME;rcoulomb=0.9;rvdw=0.9;fourier-spacing=0.12;pme-order=6"
make spc216-3dc  spc216           "nstfout=1;coulombtype=PME;rcoulomb=0.85;rvdw=0.85;fourier-spacing=0.12;ewald-geometry=3dc"
make spc216-ljpme spc216          "nstfout=1;coulombtype=PME;vdwtype=PME;rcoulomb=0.85;rvdw=0.85;fourier-spacing=0.12;pme-order=5"
make spc216-ljpme-lb spc216       "nstfout=1;coulombtype=PME;vdwtype=PME;lj-pme-comb-rule=Lorentz-Berthelot;rcoulomb=0.85;rvdw=0.85;fourier-spacing=0.12"
make spc216-disp  spc216          "coulombtype=Reaction-Field;epsilon-rf=0;rcoulomb=0.85;rvdw=0.85;DispCorr=EnerPres"
make villin-disp  villin          "coulombtype=Reaction-Field;epsilon-rf=78;rcoulomb=0.9;rvdw=0.9;vdw-modifier=force-switch;rvdw-switch=0.7;DispCorr=AllEnerPres"
make spc216-ewald spc216          "nstfout=1;coulombtype=Ewald;rcoulomb=0.85;rvdw=0.85;fourier-spacing=0.2"
run  argon5832-ljpme "$ROOT/tests/refdata/tpr/argon5832-ljpme.tpr"
# With domain decomposition, which one rank uses too when it has PME, the short-range forces of the first step
# are those of the virtual sites where the input has them (F-77).
export GMX_DD_SINGLE_RANK=0
make alanine-field alanine_vsite_solvated "nstfout=1;define=-DPOSRES_WATER;refcoord-scaling=all;coulombtype=PME;rcoulomb=0.9;rvdw=0.9;fourier-spacing=0.12;electric-field-x=2 0 0 0;electric-field-z=1.5 3 0.1 0.2"
ls -la "$OUT" | awk '{s+=$5} END {print s " bytes in all"}'
