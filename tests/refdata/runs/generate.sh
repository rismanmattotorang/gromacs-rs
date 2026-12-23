#!/bin/sh
# Regenerates the short runs in this directory with `gmx mdrun` of the pinned GROMACS
# (`cargo xtask oracle build` first): run input, energies of all steps, and positions and
# velocities (of some runs also forces) at the start and the end.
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
PLAIN=$COMMON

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
    part=""
    if [ -n "${HALF:-}" ]; then
        "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$name.run" -ntmpi 1 -ntomp 1 -reprod \
            -nsteps "$HALF" -noappend > "$name.md.log" 2>&1 \
            || { echo "FAIL  $name"; tail -30 "$name.md.log"; return 0; }
        cp "$name.run.cpt" "$OUT/$name.cpt"
        part=".part0002"
    fi
    "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$name.run" -ntmpi 1 -ntomp 1 -reprod \
        ${TABLES:+-tableb $TABLES} ${WALLS:+-table $WALLS} \
        ${HALF:+-cpi "$name.run.cpt" -noappend} > "$name.md.log" 2>&1 \
        || { echo "FAIL  $name"; tail -30 "$name.md.log"; return 0; }
    cp "$name.tpr" "$OUT/$name.tpr"
    cp "$name.run$part.edr" "$OUT/$name.edr"
    cp "$name.run$part.trr" "$OUT/$name.trr"
    for ext in ${MORE:-}; do cp "$name.run$part.$ext" "$OUT/$name.$ext"; done
    # The comments tell of the time and the directory.
    for file in ${PULL:-}; do sed '/^#/d' "$name.run${part}_$file.xvg" > "$OUT/$name.$file.xvg"; done
    cp "$name.run$part.log" "${KEEP_LOGS:-$WORK}/$name.log" 2>/dev/null || true
    echo "ok    $name"
}

PME="coulombtype=PME;fourier-spacing=0.12"
FLEXIBLE="define=-DFLEXIBLE;dt=0.0005"
SOLUTE="constraints=h-bonds;tc-grps=Protein Water;tau-t=0.1 0.1;ref-t=300 300"

make md-nve           spc216 "integrator=md;$PME"
make md-vrescale      spc216 "integrator=md;tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=5;nstpcouple=5;nstcalcenergy=5;nstenergy=10"
make md-berendsen     spc216 "integrator=md;tcoupl=berendsen;pcoupl=berendsen;pcoupltype=semiisotropic;compressibility=4.5e-5 0;ref-p=1 1;nsttcouple=2;nstpcouple=4;nstcalcenergy=4;nstenergy=4"
make md-p3m           spc216 "integrator=md;$PME;coulombtype=P3M-AD"
make md-p3m-ljpme     spc216 "integrator=md;$PME;coulombtype=P3M-AD;pme-order=6;vdwtype=PME;vdw-modifier=potential-shift;tcoupl=v-rescale;pcoupl=c-rescale"
make md-nosehoover    spc216 "integrator=md;tcoupl=nose-hoover;pcoupl=parrinello-rahman;nsttcouple=5;nstpcouple=5;$PME;DispCorr=EnerPres"
make md-pr-each-step  spc216 "integrator=md;tcoupl=v-rescale;pcoupl=parrinello-rahman;pcoupltype=anisotropic;compressibility=4.5e-5 4.5e-5 4.5e-5 0 0 0;ref-p=1 1 1 0 0 0;nsttcouple=1;nstpcouple=1"
make md-solute        alanine_vsite_solvated "integrator=md;$SOLUTE;define=-DPOSRES_WATER;refcoord-scaling=com;$PME;tcoupl=v-rescale;pcoupl=c-rescale;energygrps=Protein Water"
make md-shake         alanine_vsite_solvated "integrator=md;$SOLUTE;constraint-algorithm=shake;constraints=all-bonds;tcoupl=berendsen"
make md-annealing     spc216 "integrator=md;tcoupl=v-rescale;annealing=single;annealing-npoints=2;annealing-time=0 0.04;annealing-temp=300 400"
make md-cosine        spc216 "integrator=md;cos-acceleration=0.1;tcoupl=v-rescale"
make md-deform        spc216 "integrator=md;deform=0 0 0 0.5 0 0;tcoupl=v-rescale;deform-init-flow=yes"
make md-groups        spc-and-methanol "integrator=md;$PME;acc-grps=Methanol;accelerate=0.5 0 0.2;freezegrps=SOL;freezedim=N N Y;comm-mode=linear-acceleration-correction;energygrps=SOL Methanol"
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

# Runs that start somewhere else than at step 0, or are continued.
make md-init-step     spc216 "integrator=md;tcoupl=v-rescale;pcoupl=parrinello-rahman;nsttcouple=5;nstpcouple=5;nstcalcenergy=5;nstenergy=10;init-step=7;tinit=3;nsteps=21;nstxout=14;nstvout=14;nstfout=14"
make md-continuation  spc216 "integrator=md;tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=5;nstpcouple=5;nstcalcenergy=5;nstenergy=5;continuation=yes;gen-vel=no;init-step=3;nsteps=17"
make vv-init-step     spc216 "integrator=md-vv;tcoupl=nose-hoover;nsttcouple=5;nstcalcenergy=5;nstenergy=10;init-step=7;nstcomm=5;nsteps=21;nstxout=14;nstvout=14"
make vv-continuation  spc216 "integrator=md-vv;tcoupl=v-rescale;nsttcouple=4;nstcalcenergy=6;nstenergy=6;nstlog=5;continuation=yes;gen-vel=no;nstcomm=7;pcoupl=berendsen;nstpcouple=3"
make md-vsite-step    alanine_vsite_solvated "integrator=md;$SOLUTE;tcoupl=v-rescale;init-step=990;nsttcouple=5;nstfout=20"

# Intervals that are no multiples of each other.
make md-intervals     spc216 "integrator=md;tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=4;nstpcouple=6;nstcalcenergy=3;nstenergy=9;nstlog=7;nstcomm=5;nsteps=19;nstxout=19;nstvout=19"
make md-intervals-pr  spc216 "integrator=md;tcoupl=nose-hoover;pcoupl=parrinello-rahman;nsttcouple=4;nstpcouple=8;nstcalcenergy=10;nstenergy=10;nstlog=0;nstcomm=7;nsteps=23;nstxout=23;nstvout=23;$PME"
make md-no-energies   spc216 "integrator=md;nstcalcenergy=0;nstenergy=0;nstlog=0;pcoupl=parrinello-rahman;nstpcouple=5"
make md-short         spc216 "integrator=md;tcoupl=v-rescale;nsttcouple=10;nstcalcenergy=10;nstenergy=10;nstlog=0;nsteps=7;nstxout=7;nstvout=7"
make vv-mttk-intervals spc216 "integrator=md-vv;$FLEXIBLE;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=5;nstpcouple=5;nstcalcenergy=5;nstenergy=5;nstlog=0;nh-chain-length=4;DispCorr=EnerPres"

make md-com-groups    alanine_vsite_solvated "integrator=md;$SOLUTE;tcoupl=nose-hoover;comm-grps=Protein Water;nstcomm=3"
make md-angular-solute alanine_vsite_solvated "integrator=md;$SOLUTE;comm-mode=angular;nstcomm=1"

# Molecules that are broken over the boundary in the input.
mkdir broken
cp "$DB/spc216.top" broken/broken.top
printf 'integrator=md\nrlist=0.9\nrcoulomb=0.8\nrvdw=0.8\n' > broken.mdp
"$GMX" -quiet grompp -f broken.mdp -c "$DB/spc216.gro" -p "$DB/spc216.top" -o broken.tpr \
    -po broken.out.mdp -maxwarn 9 > broken.log 2>&1
echo System | "$GMX" -quiet trjconv -f "$DB/spc216.gro" -s broken.tpr -pbc atom \
    -trans 0.3 0.4 0.5 -o broken/broken.gro > broken.log 2>&1
DB="$WORK/broken"
make md-broken        broken "integrator=md;deform=0 0 0 0.5 0 0;tcoupl=v-rescale;deform-init-flow=yes"

# A box tilted by nearly half its length, which passes that limit and is made compact again.
mkdir tilted
cp "$DB/broken.top" tilted/tilted.top
awk 'NR == FNR { last = FNR; next }
    FNR < 3 { print; next }
    FNR == last { printf "%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f%10.5f\n", $1, $2, $3, 0, 0, 0, 0, 0, 0.927; next }
    { if (substr($0, 13, 3) == " OW") by = substr($0, 37, 8) / 1.86206 * 0.927
      printf "%s%8.3f%s\n", substr($0, 1, 28), substr($0, 29, 8) + by, substr($0, 37, 8) }' \
    "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/spc216.gro" \
    "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/spc216.gro" > tilted/start.gro
printf 'integrator=steep\nnsteps=300\nrlist=0.9\nrcoulomb=0.8\nrvdw=0.8\n' > tilted.mdp
"$GMX" -quiet grompp -f tilted.mdp -c tilted/start.gro -p tilted/tilted.top -o tilted.tpr \
    -po tilted.out.mdp -maxwarn 9 > tilted.log 2>&1
"$GMX" -quiet mdrun -s tilted.tpr -deffnm tilted.run -c tilted/tilted.gro -ntmpi 1 -ntomp 1 \
    > tilted.log 2>&1
DB="$WORK/tilted"
make md-tilted        tilted "integrator=md;deform=0 0 0 0 0 0.2;tcoupl=v-rescale;deform-init-flow=yes;nstlist=5;nsteps=25;nstxout=25;nstvout=25;nstfout=25"

# Runs that go on from a checkpoint at step 10; the files are those of the second part.
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
MORE="xtc gro"
make mdrun-files      alanine_vsite_solvated "integrator=md;$SOLUTE;tcoupl=v-rescale;nstxout-compressed=5;compressed-x-grps=Protein;compressed-x-precision=2000;nstfout=20"
MORE=""
make mdrun-no-xtc     alanine_vsite_solvated "integrator=md;$SOLUTE;tcoupl=v-rescale"

HALF=10
make cpt-md           spc216 "integrator=md;tcoupl=v-rescale;pcoupl=parrinello-rahman;nsttcouple=5;nstpcouple=5;nstcalcenergy=5;nstenergy=5"
make cpt-solute       alanine_vsite_solvated "integrator=md;$SOLUTE;$PME;tcoupl=nose-hoover;pcoupl=c-rescale;comm-grps=Protein Water"
make cpt-cosine       spc216 "integrator=md;cos-acceleration=0.1;tcoupl=berendsen;pcoupl=berendsen"
make cpt-deform       spc216 "integrator=md;deform=0 0 0 0.5 0 0;tcoupl=v-rescale;deform-init-flow=yes"
make cpt-sd           spc216 "integrator=sd;tau-t=1;pcoupl=parrinello-rahman;nstpcouple=10"
make cpt-bd           spc216 "integrator=bd;tau-t=0.02;define=-DFLEXIBLE;dt=0.00005;bd-fric=0"
make cpt-vv           spc216 "integrator=md-vv;tcoupl=nose-hoover;nsttcouple=1;nh-chain-length=4"
make cpt-vv-vrescale  spc216 "integrator=md-vv;tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=5;nstpcouple=5;$PME"
make cpt-vv-mttk      spc216 "integrator=md-vv;$FLEXIBLE;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=1;nstpcouple=1;nh-chain-length=4;DispCorr=EnerPres"
make cpt-avek         spc216 "integrator=md-vv-avek;tcoupl=nose-hoover;nsttcouple=1;nstpcouple=1;nh-chain-length=4"
make cpt-avek-mttk    spc216 "integrator=md-vv-avek;$FLEXIBLE;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=1;nstpcouple=1;nh-chain-length=4"
HALF=""

# Pulling. Water molecules near each other are the groups in the first system, and a peptide with
# virtual sites in the second.
mkdir pull
cp "$DB/spc216.gro" pull/spc216.gro
cp "$DB/spc216.top" pull/spc216.top
cp "$DB/alanine_vsite_solvated.gro" pull/alanine.gro
cp "$DB/alanine_vsite_solvated.top" pull/alanine.top
cp "$DB"/*.itp pull
awk 'FNR == 1 { file++ }
    file == 1 && FNR > 2 && NF > 4 {
        for (g = 1; g <= 6; g++) {
            split(centres, c, " ")
            d = 0
            for (k = 0; k < 3; k++) { x = substr($0, 21 + 8 * k, 8) - c[3 * g - 2 + k]; d += x * x }
            if (d < 0.09) group[g] = group[g] " " FNR - 2
        }
        all = all " " FNR - 2
    }
    END {
        print "[ System ]"; n = split(all, a, " "); for (i = 1; i <= n; i++) print a[i]
        for (g = 1; g <= 6; g++) { print "[ " substr("ABCDEF", g, 1) " ]"; n = split(group[g], a, " "); for (i = 1; i <= n; i++) print a[i] }
    }' centres="0.5 0.5 0.5 1.1 0.6 0.5 1.2 1.3 0.6 0.5 1.3 1.0 1.4 0.5 1.3 0.4 0.6 1.4" \
    pull/spc216.gro > pull/spc216.ndx
printf 'r 60\nq\n' | "$GMX" -quiet make_ndx -f pull/alanine.gro -o pull/alanine.ndx > pull.log 2>&1
DB="$WORK/pull"
# number type geometry groups "more, with commas"
coord() {
    printf ';pull-coord%s-type=%s;pull-coord%s-geometry=%s;pull-coord%s-groups=%s' \
        "$1" "$2" "$1" "$3" "$1" "$4"
    for item in $5; do printf ';pull-coord%s-%s' "$1" "$(echo "$item" | tr , ' ')"; done
}
# number of coordinates, "settings"
pull() {
    printf 'pull=yes;pull-ngroups=7;pull-group1-name=A;pull-group2-name=B;pull-group3-name=C;pull-group4-name=D;pull-group5-name=E;pull-group6-name=F;pull-group7-name=System;pull-ncoords=%s;%s' "$1" "$2"
}
PRINT="pull-print-com=yes;pull-print-ref-value=yes;pull-print-components=yes;pull-nstxout=2;pull-nstfout=5"
PULL="pullx pullf"
make pull-distances   spc216 "integrator=md;$PME;tcoupl=v-rescale;pcoupl=c-rescale;$(pull 4 "$PRINT")\
$(coord 1 umbrella distance '1 2' 'start=yes k=1000 rate=2')\
$(coord 2 flat-bottom distance '3 4' 'init=0.1 k=500 dim=Y,Y,N')\
$(coord 3 constant-force distance '2 3' 'k=-300')\
$(coord 4 flat-bottom-high direction '5 6' 'init=2 k=400 vec=1,1,0.5')"
make pull-angles      spc216 "integrator=md;nstcalcenergy=5;nstenergy=5;$(pull 3 "$PRINT")\
$(coord 1 umbrella angle '2 1 2 3' 'init=80 k=300')\
$(coord 2 umbrella dihedral '1 2 2 3 3 4' 'init=170 rate=50 k=200')\
$(coord 3 umbrella angle-axis '5 6' 'init=20 k=250 vec=1,0,1')"
make pull-cylinder    spc216 "integrator=md;$PME;$(pull 2 "$PRINT;pull-cylinder-r=0.6")\
$(coord 1 umbrella cylinder '7 1' 'start=yes k=1000 rate=1 vec=0,0,1')\
$(coord 2 umbrella direction-periodic '2 3' 'init=1.5 k=300 vec=0,1,0')"
make pull-cosine      spc216 "integrator=md;$PME;$(pull 1 "$PRINT;pull-group7-pbcatom=-1")\
$(coord 1 umbrella distance '7 1' 'init=0.3 k=1000 dim=N,N,Y')"
make pull-absolute    spc216 "integrator=md;$(pull 1 "$PRINT;pull-group1-weights=$(seq -s ' ' 1 9)")\
$(coord 1 umbrella distance '0 2' 'origin=1,1,1 init=0.2 k=1000')"
make pull-constraint  spc216 "integrator=md;$PME;tcoupl=v-rescale;pcoupl=c-rescale;$(pull 3 "$PRINT")\
$(coord 1 constraint distance '1 2' 'start=yes rate=2')\
$(coord 2 constraint direction '3 4' 'start=yes vec=0,1,1')\
$(coord 3 umbrella distance '5 6' 'start=yes k=1000')"
# No other constraints in the system.
make pull-only-constraint spc216 "integrator=sd;tau-t=1;$FLEXIBLE;$(pull 1 "$PRINT")\
$(coord 1 constraint distance '1 2' 'start=yes rate=2')"
make pull-sd          spc216 "integrator=sd;tau-t=1;pcoupl=parrinello-rahman;nstpcouple=10;$(pull 1 "$PRINT")\
$(coord 1 constraint distance '1 2' 'start=yes')"
make pull-vv          spc216 "integrator=md-vv;tcoupl=v-rescale;$(pull 2 "$PRINT;pull-pbc-ref-prev-step-com=yes;pull-group7-pbcatom=324")\
$(coord 1 constraint distance '1 2' 'start=yes')\
$(coord 2 umbrella distance '3 7' 'start=yes k=1000')"
make pull-mttk        spc216 "integrator=md-vv;$FLEXIBLE;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=1;nstpcouple=1;$(pull 1 "$PRINT")\
$(coord 1 constraint distance '1 2' 'start=yes rate=1')"
make pull-bd          spc216 "integrator=bd;tau-t=0.02;define=-DFLEXIBLE;dt=0.00005;bd-fric=0;$(pull 1 "$PRINT")\
$(coord 1 umbrella distance '1 2' 'start=yes k=1000')"
make pull-peptide     alanine "integrator=md;$SOLUTE;$PME;tcoupl=v-rescale;define=-DPOSRES_WATER;pull=yes;pull-ngroups=2;pull-group1-name=Protein;pull-group2-name=r_60;pull-ncoords=1;$PRINT\
$(coord 1 umbrella distance '1 2' 'start=yes k=2000 rate=5')"
make pull-fep         spc216 "integrator=md;$PME;free-energy=yes;init-lambda-state=1;fep-lambdas=0 0.4 1;restraint-lambdas=0 0.5 1;nstdhdl=5;separate-dhdl-file=no;$(pull 2 "$PRINT")\
$(coord 1 umbrella distance '1 2' 'init=0.5 k=1000 kb=2000')\
$(coord 2 constant-force direction '3 4' 'k=100 kb=0 vec=1,0,0')"
HALF=10
make cpt-pull         spc216 "integrator=md;tcoupl=v-rescale;$(pull 2 "$PRINT;pull-nstxout=4;pull-nstfout=3;pull-xout-average=yes;pull-fout-average=yes;pull-pbc-ref-prev-step-com=yes;pull-group7-pbcatom=324")\
$(coord 1 constraint distance '1 2' 'start=yes')\
$(coord 2 umbrella distance '3 7' 'start=yes k=1000 rate=1')"
make cpt-vv-pull      spc216 "integrator=md-vv;tcoupl=v-rescale;$(pull 2 "$PRINT;pull-pbc-ref-prev-step-com=yes;pull-group7-pbcatom=324")\
$(coord 1 constraint distance '1 2' 'start=yes rate=1')\
$(coord 2 umbrella distance '3 7' 'start=yes k=1000 rate=1')"
HALF=""
PULL=""
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"

# Distance and orientation restraints: a protein in vacuum, with some distances to restrain.
mkdir nmr
cp "$DB/orires_1lvz.gro" nmr/nmr.gro
cp "$DB/orires_1lvz.ndx" nmr/nmr.ndx
awk '/^\[ orientation_restraints/ {
        print "[ distance_restraints ]"
        split("5 40 61 90 100 12 77 130 30 8 99 57 21 71", a); split("50 44 70 20 111 80 31 65 33 60 90 119 1 140", b)
        split("0 0 1 2 2 2 3 3 4 5 6 7 7 8", label); split("1 1 1 1 1 1 2 2 1 1 2 1 1 2", type)
        for (i = 1; i <= 14; i++) {
            low = 0.2 + 0.04 * label[i]
            print a[i], b[i], 1, label[i], type[i], low, low + 0.1, low + 0.3, 1.0 }
        print "" }
    { print }' "$DB/orires_1lvz.top" > nmr/nmr.top
DB="$WORK/nmr"
NMR="constraints=h-bonds;disre=simple;disre-fc=1000;nstdisreout=10;orire=yes;orire-fc=10;orire-fitgrp=backbone;nstorireout=5"
TAU="disre-tau=0.02;orire-tau=0.05"
make md-nmr           nmr "integrator=md;$NMR"
# The protein broken over the boundary, and linked to a water molecule that passes half a box
# length from the protein (at step 3) between two pair searches.
mkdir linked
awk '{ print } /^ 201 / { getline; print; print "[ FitTwo ]"; print fit; print 213 }
    /^\[ Backbone/ { on = 1; next } /^\[/ { on = 0 } on { fit = fit " " $0 }' nmr/nmr.ndx > linked/linked.ndx
{ cat nmr/nmr.top; printf '\n[ intermolecular_interactions ]\n[ bonds ]\n9 213 10 0 5 6 0\n'; } > linked/linked.top
printf 'integrator=md\nrlist=0.9\nrcoulomb=0.8\nrvdw=0.8\n' > whole.mdp
"$GMX" -quiet grompp -f whole.mdp -c nmr/nmr.gro -p nmr/nmr.top -o whole.tpr -po whole.out.mdp \
    -maxwarn 9 > whole.log 2>&1
echo System | "$GMX" -quiet trjconv -f nmr/nmr.gro -s whole.tpr -pbc atom -trans 1.9 1.2 0.7 \
    -o broken/nmr.gro > whole.log 2>&1
cp nmr/nmr.gro linked/linked.gro
DB="$WORK/linked"
make md-nmr-linked    linked "integrator=md;$NMR;$TAU;orire-fitgrp=FitTwo;nstorireout=1;nstenergy=5;nstcalcenergy=5"
mv nmr/nmr.gro whole.gro && cp broken/nmr.gro nmr/nmr.gro
DB="$WORK/nmr"
make md-nmr-averages  nmr "integrator=md;$NMR;$TAU;disre-weighting=equal"
mv whole.gro nmr/nmr.gro
# Tabulated bonds, angles and dihedrals in the same protein. The forces of one of the tables
# are left to mdrun.
mkdir tables
awk 'BEGIN {
        for (i = 0; i <= 300; i++) { r = i / 100; printf "%.2f %.10g %.10g\n", r, 5 * (r - 0.6) ^ 2, -10 * (r - 0.6) > "tables/table_b0.xvg" }
        for (i = 0; i <= 300; i++) { r = i / 100; printf "%.2f %.10g 0\n", r, 3 * sin(2 * r + 0.3) > "tables/table_b2.xvg" }
        d = atan2(0, -1) / 180
        for (i = 0; i <= 180; i++) printf "%d %.10g %.10g\n", i, cos(i * d), d * sin(i * d) > "tables/table_a1.xvg"
        for (i = -180; i <= 180; i += 2) printf "%d %.10g %.10g\n", i, 1 + cos(3 * i * d + 1), 3 * d * sin(3 * i * d + 1) > "tables/table_d0.xvg"
    }'
awk '/^\[ orientation_restraints/ {
        print "[ bonds ]\n5 50 8 0 20\n61 70 8 2 7\n40 44 9 2 11\n90 111 9 0 30"
        print "[ angles ]\n5 30 60 8 1 12\n12 80 99 8 1 25"
        print "[ dihedrals ]\n5 30 60 90 8 0 8\n21 77 100 130 8 0 14\n" }
    { print }' nmr/nmr.top > tables/tables.top
cp nmr/nmr.gro tables/tables.gro
cp nmr/nmr.ndx tables/tables.ndx
DB="$WORK/tables"
TABLES="tables/table_d0.xvg tables/table_a1.xvg tables/table_b2.xvg tables/table_b0.xvg"
make md-nmr-tables    tables "integrator=md;$NMR"
[ ! -f "$OUT/md-nmr-tables.tpr" ] || cp $TABLES "$OUT"
TABLES=""
DB="$WORK/nmr"
make vv-nmr           nmr "integrator=md-vv;$NMR;$TAU;disre-weighting=conservative;disre-mixed=yes"
HALF=10
make cpt-nmr          nmr "integrator=md;$NMR;$TAU;disre-weighting=conservative"
make cpt-vv-nmr       nmr "integrator=md-vv;$NMR;$TAU"
HALF=""

# Free-energy perturbation, with the systems of the tests of GROMACS.
# name system "lines that replace those of the system"
fep() {
    if [ ! -d "fep-$2" ]; then
        cp -R "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/freeenergy/$2" "fep-$2"
        mv "fep-$2/conf.gro" "fep-$2/fep.gro"
        mv "fep-$2/topol.top" "fep-$2/fep.top"
    fi
    DB="$WORK/fep-$2"
    # The names in the files have either kind of dash.
    COMMON=$(sed 's/;.*//; /^ *$/d' "$DB/grompp.mdp" \
        | awk -F= '{ gsub(/[ \t]/, "", $1); gsub("_", "-", $1); sub(/^[ \t]*/, "", $2); printf "%s=%s;", tolower($1), $2 }')
    case "$3" in *separate-dhdl-file=no*) MORE="" ;; *) MORE="xvg" ;; esac
    make "$1" fep "verlet-buffer-tolerance=-1;rlist=1.05;rcoulomb=0.9;rcoulomb-switch=0.89;rvdw=0.9;separate-dhdl-file=yes;$3"
    # The comments tell of the time and the directory.
    [ -z "$MORE" ] || [ ! -f "$OUT/$1.xvg" ] || sed -i.bak '/^#/d' "$OUT/$1.xvg"
    rm -f "$OUT/$1.xvg.bak"
    MORE=""
}
fep fep-cmap          cmap-perturbation "separate-dhdl-file=no"
fep fep-intramol      coulandvdwintramol "nstdhdl=5"
fep fep-coul          coulandvdwsequential_coul "nstdhdl=5"
fep fep-vdw           coulandvdwsequential_vdw "nstdhdl=5"
fep fep-together      coulandvdwtogether "nstdhdl=5"
fep fep-counter-charge coulandvdwtogether-decouple-counter-charge "nstdhdl=5"
fep fep-net-charge    coulandvdwtogether-net-charge "nstdhdl=5"
fep fep-relative      relative ""
fep fep-posres        relative-position-restraints "separate-dhdl-file=no"
fep fep-restraints    restraints "nstdhdl=5;dhdl-print-energy=total"
fep fep-a-to-b        transformAtoB ""
fep fep-vdw-alone     vdwalone ""
fep fep-sd            transformAtoB "separate-dhdl-file=no;dh-hist-size=20;integrator=sd;tau-t=1;tcoupl=no;pcoupl=c-rescale;tau-p=1;ref-p=1;compressibility=4.5e-5;nstdhdl=5;nstcalcenergy=5;nstenergy=5"
fep fep-vv            transformAtoB "integrator=md-vv;tcoupl=v-rescale;nstdhdl=5"
# The same molecule in water with harmonic bonds.
cp -R "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/freeenergy/transformAtoB" fep-flexible
mv fep-flexible/conf.gro fep-flexible/fep.gro
awk '/settles/ { print "[ bonds ]\n1 2 1 0.1 345000\n1 3 1 0.1 345000\n[ angles ]\n2 1 3 1 109.47 383"; skip = 1; next }
    /^\[/ { skip = 0 } !skip' fep-flexible/topol.top > fep-flexible/fep.top
fep fep-vv-mttk       flexible "integrator=md-vv;tcoupl=nose-hoover;constraints=none;dt=0.0005;pcoupl=mttk;tau-p=1;ref-p=1;compressibility=4.5e-5;nstdhdl=5"
fep fep-slow-growth   transformAtoB "init-lambda-state=1;delta-lambda=0.02;constraint-algorithm=shake;nstdhdl=5"
fep fep-slow-lincs    relative "delta-lambda=0.005;nstdhdl=5"
fep fep-gapsys        coulandvdwtogether "sc-function=gapsys;sc-alpha=0.7;sc-coul=yes;nstdhdl=5"
fep fep-linear        relative "sc-alpha=0;coulomb-type=reaction-field;epsilon-rf=78;vdw-modifier=potential-shift;dispcorr=no"
fep fep-ljpme         vdwalone "vdw-type=pme;vdw-modifier=potential-shift;lj-pme-comb-rule=geometric"
# The same molecule with constraints that have another length in state B.
cp -R "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/freeenergy/transformAtoB" fep-lengths
mv fep-lengths/conf.gro fep-lengths/fep.gro
awk '/^\[/ { bonds = /bonds/ } bonds && /^ +1 +[234] +1/ { $0 = $0 " 0.109 284512 0.115 250000" }
    bonds && /^ +7 +[89] +1/ { $0 = $0 " 0.101 363171 0.095 363171" } { print }' \
    fep-lengths/topol.top > fep-lengths/fep.top
fep fep-lengths-md    lengths "init-lambda-state=1;bonded-lambdas=0 0.1 0.3 0.6 1;sc-coul=yes;nstdhdl=5"
fep fep-lengths-sd    lengths "init-lambda-state=2;integrator=sd;tcoupl=no;tau-t=1;delta-lambda=0.01;nstdhdl=5"
fep fep-lengths-shake lengths "init-lambda-state=1;constraint-algorithm=shake;delta-lambda=0.02;nstdhdl=5"
fep fep-lengths-vv    lengths "init-lambda-state=1;integrator=md-vv;tcoupl=v-rescale;delta-lambda=0.01;nstdhdl=5"
# A decoupled molecule of two atoms that are a bit farther apart than the radius of the list.
cp -R "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/freeenergy/transformAtoB" fep-long
awk 'NR == 1 { print } NR == 2 { print $1 - 7; next } NR == 3 { print; x = substr($0, 21, 8); y = substr($0, 29, 8) }
    NR == 4 { printf "%s%8.3f%8.3f%s\n", substr($0, 1, 20), x - 1.08, y, z }
    NR == 3 { z = substr($0, 37, 8) } NR > 11' fep-long/conf.gro > fep-long/fep.gro
awk '/moleculetype/ && !done { print "[ moleculetype ]\nLNG 1\n[ atoms ]\n1 opls_136 1 ASN CB 1 0.5 12.011\n2 opls_140 1 ASN HB1 1 -0.5 12.011"
        print "[ bonds ]\n1 2 1 1.08 50000"; done = 1; skip = 1; next }
    /moleculetype/ { skip = 0 } !skip { sub(/^ASN/, "LNG"); print }' fep-long/topol.top > fep-long/fep.top
LONG="couple-moltype=LNG;couple-intramol=no;couple-lambda0=vdw-q;couple-lambda1=none;init-lambda-state=2;sc-coul=yes;constraints=none;nstdhdl=5"
fep fep-long          long "$LONG"
fep fep-bd            flexible "integrator=bd;tcoupl=no;tau-t=0.02;bd-fric=0;dt=0.00005;init-lambda-state=1;delta-lambda=0.02;nstdhdl=5"
fep fep-frozen        flexible "init-lambda-state=1;delta-lambda=0.02;freezegrps=Protein;freezedim=Y N Y;comm-mode=none;dt=0.0005;constraints=none;nstdhdl=5"
fep fep-slab          coulandvdwtogether-net-charge "ewald-geometry=3dc;nstdhdl=5"
HALF=10
fep cpt-fep-vv        transformAtoB "integrator=md-vv;tcoupl=v-rescale;init-lambda-state=1;delta-lambda=0.02;nstdhdl=5"
fep cpt-fep           transformAtoB "init-lambda-state=1;delta-lambda=0.02;nstdhdl=5"
HALF=""

# Systems between two walls, with some space at both ends: file, space (nm), new file.
slab() {
    awk -v space="$2" 'NR == FNR { last = FNR; next }
        FNR == last { printf "%10.5f%10.5f%10.5f\n", $1, $2, $3 + 2 * space; next }
        FNR < 3 { print; next }
        { printf "%s%8.3f%s\n", substr($0, 1, 36), substr($0, 37, 8) + space, substr($0, 45) }' \
        "$1" "$1" > "$3"
}
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
mkdir walls
for sys in spc216 spc-and-methanol; do
    slab "$DB/$sys.gro" 0.25 "walls/$sys.gro"
    cp "$DB/$sys.top" "$DB/$sys.ndx" walls/
done
SLAB="pbc=xy;nwall=2;wall-density=60 80;ewald-geometry=3dc"
WATER="$SLAB;wall-atomtype=opls_116 opls_135"
DB="$WORK/walls"
COMMON=$PLAIN
make md-walls         spc216 "integrator=md;$PME;$WATER;tcoupl=v-rescale;nstfout=20"
make md-walls-ewald   spc-and-methanol "integrator=md;coulombtype=Ewald;fourier-spacing=0.3;$SLAB;wall-atomtype=OW CMet;wall-type=10-4;wall-ewald-zfac=2;energygrps=SOL Methanol;tcoupl=berendsen;pcoupl=c-rescale;pcoupltype=semiisotropic;compressibility=4.5e-5 0;ref-p=1 1;nstpcouple=5"
make vv-walls         spc216 "integrator=md-vv;$WATER;wall-type=12-6;wall-r-linpot=0.35;tcoupl=nose-hoover;nsttcouple=1;pcoupl=no"
make vv-walls-mttk    spc216 "integrator=md-vv;$FLEXIBLE;$WATER;wall-type=12-6;wall-r-linpot=0.35;tcoupl=nose-hoover;pcoupl=mttk;nsttcouple=1;nstpcouple=1;nh-chain-length=4"
# The tables have the shape of 9-3 and the size of 12-6 interactions, one without forces.
for wall in 0 1; do
    awk -v made="$wall" 'BEGIN { for (i = 0; i <= 300; i++) { r = i * 0.01; s = r < 0.1 ? 0.1 : r
        d = r < 0.1 ? 0 : 1
        printf "%.3f 0 0 %.8e %.8e %.8e %.8e\n", r, -30 / s^3, made ? 0 : -90 * d / s^4,
            5 / s^9, 45 * d / s^10 } }' > "$OUT/table_System_wall$wall.xvg"
done
# This file has to be there, too, though it is not used.
WALLS="$OUT/table.xvg"
touch "$WALLS"
make sd-walls-tables  spc216 "integrator=sd;tau-t=1;$PME;$WATER;wall-type=table;energygrps=System;nstfout=20"
rm "$WALLS"
WALLS=""
fep_slab() {
    [ -d "fep-$2" ] || {
        cp -R "$ROOT/vendors/gromacs/src/testutils/simulationdatabase/freeenergy/$1" "fep-$2"
        slab "fep-$2/conf.gro" 0.25 "fep-$2/fep.gro"
        mv "fep-$2/topol.top" "fep-$2/fep.top"
    }
}
fep_slab coulandvdwtogether-net-charge net-charge-slab
fep fep-walls         net-charge-slab "$SLAB;wall-atomtype=opls_116 opls_136;nstdhdl=5"

# Walks over the states of an expanded ensemble, with weights and moves of each kind.
EXPANDED="free-energy=expanded;integrator=md-vv;tcoupl=v-rescale;nstexpanded=1;nstcalcenergy=1;nstdhdl=1;lmc-seed=52435;lmc-weights-equil=no;weight-equil-wl-delta=-1"
fep fep-expanded      expanded "nsteps=20;$EXPANDED;lmc-stats=wang-landau;init-wl-delta=5"
fep fep-expanded-wwl  expanded "nsteps=20;$EXPANDED;lmc-stats=weighted-wang-landau;lmc-move=gibbs;init-wl-delta=10;separate-dhdl-file=no"
fep fep-expanded-bar  transformAtoB "$EXPANDED;init-lambda-state=0;fep-lambdas=0 0.02 0.04 0.06 0.08;sc-coul=yes;lmc-stats=barker-transition;lmc-move=barker;lmc-repeats=3;weight-c-range=2;lmc-forced-nstart=1"
# The masses stay those of the first state.
fep fep-expanded-minvar relative "$EXPANDED;lmc-forced-nstart=1;init-lambda-state=0;lmc-stats=minvar;lmc-move=metropolis;mininum-var-min=1;weight-c-range=1;fep-lambdas=0 0.01 0.02 0.03;mass-lambdas=0 0.1 0.3 1;coul-lambdas=0 0.02 0.04 0.06;vdw-lambdas=0 0 0 0;bonded-lambdas=0 0.01 0.02 0.03"
# Simulated tempering, without and with free-energy perturbation.
TEMPERING="integrator=md-vv;nstexpanded=1;nstcalcenergy=1;nstdhdl=1;lmc-seed=52435;lmc-weights-equil=no;weight-equil-wl-delta=-1;sim-temp-high=304;tc-grps=Protein SOL;tau-t=0.5 0.5;ref-t=300 300"
fep fep-tempering     simtemp "$TEMPERING;tcoupl=berendsen;init-wl-delta=1"
fep fep-tempering-both transformAtoB "$TEMPERING;$EXPANDED;tcoupl=v-rescale;pcoupl=c-rescale;tau-p=1;ref-p=1;compressibility=4.5e-5;init-lambda-state=2;simulated-tempering=yes;simulated-tempering-scaling=linear;sim-temp-low=300;fep-lambdas=0 0.01 0.02 0.03 0.04;temperature-lambdas=0 0.2 0.5 0.8 1;sc-coul=yes;lmc-stats=weighted-wang-landau;init-wl-delta=3;lmc-move=metropolized-gibbs;separate-dhdl-file=no"
# The velocities of the thermostat's and the barostat's chains change with the temperature.
fep fep-tempering-chains simtemp "$TEMPERING;tcoupl=nose-hoover;nh-chain-length=3;tau-p=0;pcoupl=no;tau-t=0.05 0.05;init-wl-delta=1;sim-temp-high=330"
fep fep-tempering-mttk flexible "$TEMPERING;$EXPANDED;constraints=none;dt=0.0005;tc-grps=System;tau-t=0.005;ref-t=300;tcoupl=nose-hoover;nh-chain-length=3;pcoupl=mttk;tau-p=0.2;ref-p=1;compressibility=4.5e-5;ensemble-temperature-setting=constant;ensemble-temperature=300;nsttcouple=1;nstpcouple=1;init-lambda-state=2;simulated-tempering=yes;simulated-tempering-scaling=linear;sim-temp-low=300;sim-temp-high=600;fep-lambdas=0 0 0 0 0;temperature-lambdas=0 0.2 0.5 0.8 1;sc-coul=yes;lmc-stats=weighted-wang-landau;init-wl-delta=3;lmc-move=metropolized-gibbs;separate-dhdl-file=no"

# Energy minimization: the run input, the energies and positions of the accepted steps, the
# final structure, and what `mdrun -v` says of every step that was tried.
em() {
    name=$1; sys=$2; mdp=$3; again=${4:-}
    case "$ONLY" in "  ") ;; *" $name "*) ;; *) return 0 ;; esac
    printf '%s\n' "$EM;$mdp" | tr ';' '\n' \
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
    "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$name.run" -ntmpi 1 -ntomp 1 -reprod -v \
        > /dev/null 2> "$name.err" || { echo "FAIL  $name"; tail -30 "$name.err"; return 0; }
    if [ -n "$again" ]; then
        # Once more from where the first run ended, so that few steps are left.
        mv "$name.run.trr" "$name.first.trr"
        rm -f "$name.run.gro" "$name.run.edr" "$name.run.log"
        printf '%s\n' "$EM;$mdp;$again" | tr ';' '\n' \
            | awk -F= '{ if (!($1 in v)) k[++n] = $1; v[$1] = $0 } END { for (i = 1; i <= n; i++) print v[k[i]] }' \
            > "$name.mdp"
        "$GMX" -quiet grompp -f "$name.mdp" -c "$conf" -t "$name.first.trr" -p "$DB/$sys.top" \
            $ndx -o "$name.tpr" -po "$name.out.mdp" -maxwarn 20 -r restraints.gro \
            > "$name.log" 2>&1 || { echo "FAIL  $name"; return 0; }
        "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$name.run" -ntmpi 1 -ntomp 1 -reprod -v \
            > /dev/null 2> "$name.err" || { echo "FAIL  $name"; tail -30 "$name.err"; return 0; }
    fi
    cp "$name.tpr" "$OUT/$name.tpr"
    cp "$name.run.edr" "$OUT/$name.edr"
    cp "$name.run.trr" "$OUT/$name.trr"
    cp "$name.run.gro" "$OUT/$name.gro"
    tr '\r' '\n' < "$name.err" | sed -n '/^[A-Za-z-]*[ A-Za-z]*:$/,$p' > "$OUT/$name.txt"
    # The count of evaluations is only in the log.
    grep 'energy evaluations in total' "$name.run.log" >> "$OUT/$name.txt" || true
    echo "ok    $name"
}
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
cd "$WORK"
EM="integrator=steep;nsteps=30;emtol=10;emstep=0.01;nstxout=5;nstfout=5;nstenergy=1;nstlog=1;\
verlet-buffer-tolerance=-1;nstlist=10;rlist=0.9;rcoulomb=0.8;rvdw=0.8;\
coulombtype=Reaction-Field;epsilon-rf=0"
em em-steep           spc216 "$PME;define=-DFLEXIBLE"
em em-steep-settle    spc216 "nsteps=20"
em em-steep-solute    alanine_vsite_solvated "constraints=h-bonds;define=-DPOSRES_WATER;refcoord-scaling=com;$PME;nstxout=3;nstfout=4"
em em-steep-frozen    spc-and-methanol "freezegrps=SOL;freezedim=N N Y;$PME;rlist=0.8;nstfout=0"
em em-steep-done      spc216 "define=-DFLEXIBLE;emtol=1500;nsteps=-1;nstxout=0"
em em-steep-small     spc-and-methanol "emtol=0.001;nsteps=-1;nstxout=0;nstfout=0;rlist=0.8" "nsteps=500;nstxout=4"
# Converged at the last step: both texts, and a trajectory although none is asked for.
# Moves that SETTLE cannot make.
em em-steep-last      spc216 "define=-DFLEXIBLE;emtol=1e6;nsteps=0;nstxout=0;nstfout=0"
em em-steep-wild      spc216 "emstep=1;nsteps=5"
# Minimizers do not ask for dV/dl: only some of its parts are there.
em em-steep-fep       nonanol_vacuo "$PME;nsteps=12;constraints=all-bonds;free-energy=yes;\
init-lambda-state=3;coul-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;vdw-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;\
bonded-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;mass-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;sc-alpha=0.5;\
sc-power=1;sc-sigma=0.3;sc-coul=yes;nstdhdl=1;calc-lambda-neighbors=-1;couple-moltype=nonanol;\
couple-lambda0=vdw-q;couple-lambda1=none;separate-dhdl-file=no"

# Conjugate gradients: with flexible and rigid water, constraints of bonds, virtual sites,
# position restraints and frozen dimensions; a steepest-descent step every third step; ends
# by the forces, by the number of steps and by the precision.
CG="integrator=cg;nsteps=25;nstcgsteep=1000"
em em-cg              spc216 "$CG;$PME;define=-DFLEXIBLE"
em em-cg-settle       spc216 "$CG;nsteps=15;emstep=0.0001"
em em-cg-solute       alanine_vsite_solvated "$CG;constraints=h-bonds;define=-DPOSRES_WATER;refcoord-scaling=com;$PME;nstxout=3;nstfout=4;nstenergy=2;nstlog=3"
em em-cg-frozen       spc-and-methanol "$CG;freezegrps=SOL;freezedim=N N Y;$PME;rlist=0.8;nstfout=0;nstcgsteep=3"
# The last step is one that writes positions and the log, but no energies.
em em-cg-even         spc216 "$CG;define=-DFLEXIBLE;nsteps=24;nstenergy=5;nstlog=3"
em em-cg-done         spc216 "$CG;define=-DFLEXIBLE;emtol=1500;nsteps=-1;nstxout=0"
em em-cg-small        spc-and-methanol "$CG;emtol=0.001;nsteps=-1;nstxout=0;nstfout=0;rlist=0.8" "nsteps=500;nstxout=4"
em em-cg-last         spc216 "$CG;define=-DFLEXIBLE;emtol=1e6;nsteps=0;nstxout=0;nstfout=0"
em em-cg-fep          nonanol_vacuo "$CG;$PME;nsteps=12;constraints=all-bonds;free-energy=yes;\
init-lambda-state=3;coul-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;vdw-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;\
bonded-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;mass-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;sc-alpha=0.5;\
sc-power=1;sc-sigma=0.3;sc-coul=yes;nstdhdl=1;calc-lambda-neighbors=-1;couple-moltype=nonanol;\
couple-lambda0=vdw-q;couple-lambda1=none;separate-dhdl-file=no"

# L-BFGS, which upstream does without constraints only: flexible water, virtual sites,
# frozen dimensions, memories of 10, 3 and 1 steps, and the ends as above.
LB="integrator=l-bfgs;nsteps=25;define=-DFLEXIBLE"
em em-lbfgs           spc216 "$LB;$PME"
em em-lbfgs-vsite     vsite_test "$LB;$PME;nstxout=3;nstfout=4;nstenergy=2;nstlog=3;rlist=1.0;rcoulomb=0.9;rvdw=0.9"
em em-lbfgs-frozen    spc_and_methane "$LB;freezegrps=SOL;freezedim=N N Y;rlist=0.8;nstfout=0;nbfgscorr=3"
em em-lbfgs-even      spc216 "$LB;nsteps=24;nstenergy=5;nstlog=3;nbfgscorr=1"
em em-lbfgs-done      spc216 "$LB;emtol=1500;nsteps=-1;nstxout=0"
em em-lbfgs-small     spc_and_methane "$LB;emtol=0.001;nsteps=-1;nstxout=0;nstfout=0;rlist=0.8"
em em-lbfgs-last      spc216 "$LB;emtol=1e6;nsteps=0;nstxout=0;nstfout=0"
# A line that needs a second point between its ends, for which upstream keeps the slopes of
# the first two; and a search that finds no lower point, drops its memory and goes on along
# the whole force, with which the frozen atoms move (twice, after steps 10 and 12; with
# other settings the builds of GROMACS part ways before they get there).
em em-lbfgs-between   angles1 "integrator=l-bfgs;nsteps=200;emtol=0.0001;emstep=10"
em em-lbfgs-reset     spc_and_methane "$LB;nsteps=18;emtol=0.0001;emstep=10;nstxout=0;nstfout=0;nstenergy=1;nstlog=1;rlist=0.8;freezegrps=SOL;freezedim=Y Y N;nbfgscorr=2"
# Two atoms at one place, with which the energy is not a number: upstream ends with a fatal
# error, and only the run input is kept.
for kind in cg lbfgs; do
    name=em-$kind-overlap
    case "$ONLY" in "  ") ;; *" $name "*) ;; *) continue ;; esac
    awk 'NR == 3 { place = substr($0, 21) } NR == 4 { $0 = substr($0, 1, 20) place } { print }' \
        "$DB/argon12.gro" > overlap.gro
    printf '%s\n' "$EM;integrator=$kind;nsteps=10;rlist=0.5;rcoulomb=0.4;rvdw=0.4" \
        | sed 's/=lbfgs/=l-bfgs/' | tr ';' '\n' \
        | awk -F= '{ if (!($1 in v)) k[++n] = $1; v[$1] = $0 } END { for (i = 1; i <= n; i++) print v[k[i]] }' \
        > "$name.mdp"
    "$GMX" -quiet grompp -f "$name.mdp" -c overlap.gro -p "$DB/argon12.top" -o "$name.tpr" \
        -po "$name.out.mdp" -maxwarn 20 > "$name.log" 2>&1 || { echo "FAIL  $name"; continue; }
    if "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$name.run" -ntmpi 1 -ntomp 1 -reprod \
        > /dev/null 2> "$name.err"; then
        echo "FAIL  $name (no error)"
    elif grep -q 'which is not finite' "$name.err"; then
        cp "$name.tpr" "$OUT/$name.tpr"
        echo "ok    $name"
    else
        echo "FAIL  $name"; tail -30 "$name.err"
    fi
done
em em-lbfgs-fep       nonanol_vacuo "$LB;$PME;nsteps=12;free-energy=yes;\
init-lambda-state=3;coul-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;vdw-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;\
bonded-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;mass-lambdas=0 0.2 0.4 0.5 0.6 0.8 1;sc-alpha=0.5;\
sc-power=1;sc-sigma=0.3;sc-coul=yes;nstdhdl=1;calc-lambda-neighbors=-1;couple-moltype=nonanol;\
couple-lambda0=vdw-q;couple-lambda1=none;separate-dhdl-file=no"

ls -la "$OUT" | awk '{s+=$5} END {print s " bytes in all"}'
