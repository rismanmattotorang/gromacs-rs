#!/bin/sh
# Regenerates the run input files in this directory with the pinned GROMACS
# (`cargo xtask oracle build` first). Inputs are the systems of
# vendors/gromacs/src/testutils/simulationdatabase; the .mdp files are written here.
# Usage: tests/refdata/tpr/generate.sh   (from the repository root)
set -eu
ROOT=$(pwd)
GMX="$ROOT/target/oracle/build/bin/gmx"
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
OUT="$ROOT/tests/refdata/tpr"
export GMXLIB="$ROOT/vendors/gromacs/share/top"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

# name system "mdp lines separated by ;" [extra grompp arguments]
make() {
    name=$1; sys=$2; mdp=$3; shift 3
    case "$mdp" in *ld-seed=*) ;; *) mdp="$mdp;ld-seed=1993" ;; esac
    printf '%s\n' "$mdp" | tr ';' '\n' > "$name.mdp"
    rm -f "$OUT/$name.tpr"
    ndx=""
    [ -f "$DB/$sys.ndx" ] && ndx="-n $DB/$sys.ndx"
    conf="$DB/$sys.gro"
    [ -f "$conf" ] || conf="$DB/$sys.g96"
    if "$GMX" -quiet grompp -f "$name.mdp" -c "$conf" -r "$conf" -p "$DB/$sys.top" $ndx \
        -o "$OUT/$name.tpr" -po "$name.out.mdp" -maxwarn 20 "$@" > "$name.log" 2>&1; then
        echo "ok    $name"
    else
        echo "FAIL  $name"; grep -A5 -E "^ERROR|^Fatal error|^Condition" "$name.log" | head -30
    fi
}

PME="coulombtype=PME;rcoulomb=0.9;rvdw=0.9;fourier-spacing=0.12"
make spc2-md            spc2            "integrator=md;nsteps=20;dt=0.002;rcoulomb=0.7;rvdw=0.7;nstenergy=5"
make spc2-sd-pme        spc2            "integrator=sd;nsteps=10;tc-grps=System;tau-t=1;ref-t=298;ld-seed=7;coulombtype=PME;rcoulomb=0.7;rvdw=0.7"
make spc216-pme-npt     spc216          "integrator=md;nsteps=50;$PME;tcoupl=v-rescale;tc-grps=System;tau-t=0.5;ref-t=300;pcoupl=c-rescale;tau-p=2;compressibility=4.5e-5;ref-p=1;constraints=h-bonds"
make spc216-rf-nh       spc216          "integrator=md-vv;nsteps=4;coulombtype=Reaction-Field;epsilon-rf=78;rcoulomb=0.9;rvdw=0.9;tcoupl=nose-hoover;nh-chain-length=4;tc-grps=System;tau-t=1;ref-t=300;vdw-modifier=force-switch;rvdw-switch=0.7"
make alanine-posres     alanine_vsite_solvated "integrator=md;nsteps=4;$PME;define=-DPOSRES_WATER;refcoord-scaling=com;pcoupl=berendsen;tau-p=1;compressibility=4.5e-5;ref-p=1;tcoupl=berendsen;tc-grps=System;tau-t=0.5;ref-t=300"
make argon12-md         argon12         "integrator=md;nsteps=16;rcoulomb=0.7;rvdw=0.7;gen-vel=yes;gen-temp=80;gen-seed=42"
make argon5832-ljpme    argon5832       "integrator=md;nsteps=2;vdwtype=PME;rvdw=1.0;rcoulomb=1.0;coulombtype=PME;fourier-spacing=0.2"
make glycine-vacuo      glycine_vacuo   "integrator=md;nsteps=10;comm-mode=linear;nstcomm=1;rcoulomb=0.9;rvdw=0.9;nstcalcenergy=1;coulombtype=PME;ewald-geometry=3dc;epsilon-surface=1;userint1=7;userreal3=2.5"
make glycine-nocons     glycine_no_constraints_vacuo "integrator=steep;nsteps=5;emtol=10;emstep=0.02"
make alanine-vsite      alanine_vsite_solvated "integrator=md;nsteps=8;dt=0.004;$PME;constraints=all-bonds;lincs-order=6;lincs-iter=2"
make alanine-vacuo      alanine_vacuo   "integrator=bd;nsteps=6;bd-fric=1000;tc-grps=System;tau-t=1;ref-t=300;ld-seed=3;constraints=h-angles;constraint-algorithm=shake;shake-tol=1e-5"
make nonanol-fep        nonanol_vacuo   "integrator=sd;nsteps=6;tc-grps=System;tau-t=1;ref-t=298;free-energy=yes;couple-moltype=nonanol;couple-lambda0=vdw-q;couple-lambda1=none;couple-intramol=yes;fep-lambdas=0 0.5 1;coul-lambdas=0 0.25 1;sc-coul=yes;init-lambda-state=1;sc-alpha=0.5;sc-power=1;nstdhdl=2;calc-lambda-neighbors=-1;ld-seed=11"
make nonanol-expanded   nonanol_vacuo   "integrator=md-vv;nsteps=6;tcoupl=v-rescale;tc-grps=System;tau-t=1;ref-t=298;free-energy=expanded;couple-moltype=nonanol;couple-lambda0=vdw-q;couple-lambda1=none;fep-lambdas=0 0.5 1;init-lambda-state=0;nstexpanded=2;lmc-stats=wang-landau;lmc-move=metropolis;lmc-seed=5;init-lambda-weights=0 1 2;nstdhdl=2;nstcalcenergy=1;ld-seed=11"
make spc-methanol       spc-and-methanol "integrator=md;nsteps=10;$PME;tcoupl=berendsen;tc-grps=Methanol SOL;tau-t=0.1 0.2;ref-t=298 310;energygrps=Methanol SOL;annealing=single no;annealing-npoints=2 0;annealing-time=0 1;annealing-temp=298 320"
make villin-pme         villin          "integrator=md;nsteps=4;$PME;constraints=h-bonds;define=-DPOSRES;refcoord-scaling=com;pcoupl=parrinello-rahman;tau-p=2;compressibility=4.5e-5;ref-p=1;tcoupl=v-rescale;tc-grps=System;tau-t=0.5;ref-t=300"
make vsite-test         vsite_test      "integrator=md;nsteps=4;rcoulomb=0.9;rvdw=0.9;freezegrps=System;freezedim=Y N Y"
make tip5p              one-tip5p       "integrator=md;nsteps=4;rcoulomb=0.5;rvdw=0.5;rlist=0.5;verlet-buffer-tolerance=-1"
make sw-dimer           sw-dimer        "integrator=md;nsteps=4;rcoulomb=0.5;rvdw=0.5;emtol=1;niter=30"
make orires             orires_1lvz     "integrator=md;nsteps=4;rcoulomb=0.9;rvdw=0.9;orire=yes;orire-fc=1;orire-tau=0;nstorireout=1;orire-fitgrp=System"
make efield-mts         spc216          "integrator=md;nsteps=8;$PME;mts=yes;mts-levels=2;mts-level2-forces=longrange-nonbonded;mts-level2-factor=2;nstcalcenergy=2;nstenergy=2;nstlog=2;electric-field-x=1 0.1 0 0;wall-type=9-3;nwall=0;nstfout=2"
# A system written here: tabulated bonds, angles and dihedrals, distance restraints with
# shared labels, and interactions between molecules. No such system is in the database.
mkdir -p custom
cat > custom/restraints.top <<'TOP'
[ defaults ]
1 1 no 1.0 1.0
[ atomtypes ]
AR 39.948 0.0 A 0.34 0.99
[ moleculetype ]
chain 1
[ atoms ]
1 AR 1 CHN A1 1 0.0
2 AR 1 CHN A2 2 0.0
3 AR 1 CHN A3 3 0.0
4 AR 1 CHN A4 4 0.0
[ bonds ]
1 2 8 0 500.0 0 700.0
2 3 9 1 300.0
3 4 1 0.2 1000
[ angles ]
1 2 3 8 0 50.0 0 60.0
[ dihedrals ]
1 2 3 4 8 0 5.0 0 6.0
[ distance_restraints ]
1 3 1 0 1 0.1 0.3 0.4 1.0
1 4 1 0 1 0.1 0.3 0.4 1.0
2 4 1 1 2 0.2 0.4 0.5 2.0
[ system ]
two chains
[ molecules ]
chain 2
[ intermolecular_interactions ]
[ bonds ]
1 5 6 0.5 100
[ angles ]
1 5 6 1 100 20
TOP
cat > custom/restraints.gro <<'GRO'
two chains
    8
    1CHN     A1    1   1.000   1.000   1.000
    1CHN     A2    2   1.200   1.000   1.000
    1CHN     A3    3   1.300   1.180   1.000
    1CHN     A4    4   1.500   1.200   1.100
    2CHN     A1    5   1.000   1.500   1.000
    2CHN     A2    6   1.200   1.500   1.000
    2CHN     A3    7   1.300   1.680   1.000
    2CHN     A4    8   1.500   1.700   1.100
   3.00000   3.00000   3.00000
GRO
DB="$WORK/custom"
make custom-restraints  restraints      "integrator=md;nsteps=4;rcoulomb=0.9;rvdw=0.9;disre=simple;disre-fc=1000;disre-weighting=equal;nstdisreout=1;comm-mode=none"

ls -la "$OUT" | awk '{s+=$5} END {print s " bytes in all"}'
