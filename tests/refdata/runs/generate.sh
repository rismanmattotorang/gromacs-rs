#!/bin/sh
# Regenerates the short runs in this directory with `gmx mdrun` of the pinned GROMACS
# (`cargo xtask oracle build` first): run input, energies of all steps, and positions and
# velocities at the start and the end.
#
# The step loop that is ported is the one of the legacy simulator, without domain
# decomposition, which keeps the atoms in order. The interval and the radius of the pair
# list are those of the input.
# Usage: tests/refdata/runs/generate.sh [name...]   (from the repository root)
set -eu
ROOT=$(pwd)
GMX="$ROOT/target/oracle/build/bin/gmx"
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
OUT="$ROOT/tests/refdata/runs"
export GMX_DISABLE_SIMD_KERNELS=1 GMX_DISABLE_MODULAR_SIMULATOR=1 GMX_DD_SINGLE_RANK=0
export GMXLIB="$ROOT/vendors/gromacs/share/top"
ONLY=" $* "
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

COMMON="dt=0.002;nsteps=20;nstxout=20;nstvout=20;nstenergy=1;nstcalcenergy=1;nstlog=10;\
verlet-buffer-tolerance=-1;nstlist=10;rlist=0.9;rcoulomb=0.8;rvdw=0.8;\
coulombtype=Reaction-Field;epsilon-rf=0;gen-vel=yes;gen-temp=300;gen-seed=1993;ld-seed=1993;\
nstcomm=10;ref-t=300;tau-t=0.1;tc-grps=System;tau-p=1;ref-p=1;compressibility=4.5e-5"

# name system "mdp lines separated by ;", which replace those above
make() {
    name=$1; sys=$2; mdp=$3
    case "$ONLY" in "  ") ;; *" $name "*) ;; *) return 0 ;; esac
    printf '%s\n' "$COMMON;$mdp" | tr ';' '\n' \
        | awk -F= '{ if (!($1 in v)) k[++n] = $1; v[$1] = $0 } END { for (i = 1; i <= n; i++) print v[k[i]] }' \
        > "$name.mdp"
    ndx=""
    [ -f "$DB/$sys.ndx" ] && ndx="-n $DB/$sys.ndx"
    conf="$DB/$sys.gro"
    [ -f "$conf" ] || conf="$DB/$sys.g96"
    "$GMX" -quiet editconf -f "$conf" -o restraints.gro -translate 0.003 -0.002 0.005 \
        > "$name.log" 2>&1
    "$GMX" -quiet grompp -f "$name.mdp" -c "$conf" -p "$DB/$sys.top" $ndx \
        -o "$name.tpr" -po "$name.out.mdp" -maxwarn 20 -r restraints.gro > "$name.log" 2>&1 \
        || { echo "FAIL  $name"; grep -A4 -i ERROR "$name.log" || true; return 0; }
    "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$name.run" -ntmpi 1 -ntomp 1 -reprod \
        > "$name.md.log" 2>&1 \
        || { echo "FAIL  $name"; tail -30 "$name.md.log"; return 0; }
    cp "$name.tpr" "$OUT/$name.tpr"
    cp "$name.run.edr" "$OUT/$name.edr"
    cp "$name.run.trr" "$OUT/$name.trr"
    cp "$name.run.log" "${KEEP_LOGS:-$WORK}/$name.log" 2>/dev/null || true
    echo "ok    $name"
}

PME="coulombtype=PME;fourier-spacing=0.12"
FLEXIBLE="define=-DFLEXIBLE;dt=0.0005"
SOLUTE="constraints=h-bonds;tc-grps=Protein Water;tau-t=0.1 0.1;ref-t=300 300"

make md-nve           spc216 "integrator=md;$PME"
make md-vrescale      spc216 "integrator=md;tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=5;nstpcouple=5;nstcalcenergy=5;nstenergy=10"
make md-berendsen     spc216 "integrator=md;tcoupl=berendsen;pcoupl=berendsen;pcoupltype=semiisotropic;compressibility=4.5e-5 0;ref-p=1 1;nsttcouple=2;nstpcouple=4;nstcalcenergy=4;nstenergy=4"
make md-nosehoover    spc216 "integrator=md;tcoupl=nose-hoover;pcoupl=parrinello-rahman;nsttcouple=5;nstpcouple=5;$PME;DispCorr=EnerPres"
make md-pr-each-step  spc216 "integrator=md;tcoupl=v-rescale;pcoupl=parrinello-rahman;pcoupltype=anisotropic;compressibility=4.5e-5 4.5e-5 4.5e-5 0 0 0;ref-p=1 1 1 0 0 0;nsttcouple=1;nstpcouple=1"
make md-solute        alanine_vsite_solvated "integrator=md;$SOLUTE;define=-DPOSRES_WATER;refcoord-scaling=com;$PME;tcoupl=v-rescale;pcoupl=c-rescale;energygrps=Protein Water"
make md-shake         alanine_vsite_solvated "integrator=md;$SOLUTE;constraint-algorithm=shake;constraints=all-bonds;tcoupl=berendsen"
make md-annealing     spc216 "integrator=md;tcoupl=v-rescale;annealing=single;annealing-npoints=2;annealing-time=0 0.04;annealing-temp=300 400"
make md-cosine        spc216 "integrator=md;cos-acceleration=0.1;tcoupl=v-rescale"
make md-deform        spc216 "integrator=md;deform=0 0 0 0.5 0 0;tcoupl=v-rescale;deform-init-flow=yes"
make md-groups        spc-and-methanol "integrator=md;$PME;acc-grps=Methanol;accelerate=0.5 0 0.2;freezegrps=SOL;freezedim=N N Y;comm-mode=linear-acceleration-correction"
make md-angular       spc216 "integrator=md;comm-mode=angular;nstcomm=1"
make sd               spc216 "integrator=sd;tau-t=1;pcoupl=parrinello-rahman;nstpcouple=10"
make sd-flexible      spc216 "integrator=sd;tau-t=1;$FLEXIBLE;pcoupl=berendsen"
make bd               spc216 "integrator=bd;tau-t=0.02;define=-DFLEXIBLE;dt=0.00005;bd-fric=0"
make bd-friction      alanine_vsite_solvated "integrator=bd;bd-fric=2000;$PME"
make vv-nve           spc216 "integrator=md-vv;$PME"
make vv-nosehoover    spc216 "integrator=md-vv;tcoupl=nose-hoover;nsttcouple=1;nh-chain-length=4"
make vv-mttk          spc216 "integrator=md-vv;$FLEXIBLE;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=1;nstpcouple=1;nh-chain-length=4;DispCorr=Ener"
make vv-vrescale      spc216 "integrator=md-vv;tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=5;nstpcouple=5"
make vv-andersen      spc216 "integrator=md-vv;tcoupl=andersen-massive;tau-t=0.01;nstcomm=0;comm-mode=none"
make avek-nve         spc216 "integrator=md-vv-avek;nsttcouple=1;nstpcouple=1"
make avek-nosehoover  spc216 "integrator=md-vv-avek;nsttcouple=1;nstpcouple=1;tcoupl=nose-hoover;nsttcouple=1;nh-chain-length=4"
make avek-mttk        spc216 "integrator=md-vv-avek;nsttcouple=1;nstpcouple=1;$FLEXIBLE;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=1;nstpcouple=1;nh-chain-length=4"
ls -la "$OUT" | awk '{s+=$5} END {print s " bytes in all"}'
