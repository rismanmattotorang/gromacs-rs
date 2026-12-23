#!/bin/sh
# Regenerates the reference runs on several ranks in this directory with `gmx mdrun -ntmpi N`
# of the pinned GROMACS (`cargo xtask oracle build` first), and measures how far its runs on
# N ranks are from its run on one (`differences.txt`): the tolerance for the port on ranks.
#
# Kept for each system: the run input, the energies of all steps for each number of ranks,
# positions and velocities of the last step on one rank, and what the log says about the
# domain decomposition (`*.dd.txt`): the grid, the limits of the cell size and their reasons.
# Dynamic load balancing is off and there are no ranks for PME only, so that the cells are
# the same on every machine.
# Usage: tests/refdata/ranks/generate.sh [name...]   (from the repository root)
set -eu
ROOT=$(pwd)
GMX="$ROOT/target/oracle/build/bin/gmx"
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
OUT="$ROOT/tests/refdata/ranks"
export GMX_DISABLE_SIMD_KERNELS=1 GMX_DISABLE_MODULAR_SIMULATOR=1
export GMXLIB="$ROOT/vendors/gromacs/share/top" GMX_MAXBACKUP=-1
ONLY=" $* "
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
RANKS="1 2 3 4 8"

COMMON="integrator=md;dt=0.002;nsteps=20;nstxout=20;nstvout=20;nstenergy=1;nstcalcenergy=1;\
nstlog=10;verlet-buffer-tolerance=-1;nstlist=10;rlist=0.9;rcoulomb=0.8;rvdw=0.8;\
coulombtype=PME;fourier-spacing=0.12;gen-vel=yes;gen-temp=300;gen-seed=1993;ld-seed=1993;\
nstcomm=10;ref-t=300;tau-t=0.1;tc-grps=System;tau-p=1;ref-p=1;compressibility=4.5e-5"

# The largest difference of two columns of numbers, and the root of the mean square. With a
# third file, which has the lengths of a rectangular box, between the nearest images.
differ() {
    paste "$1" "$2" | awk -v box="$(cat "${3:-/dev/null}")" '
        BEGIN { split(box, l, " ") }
        { n = NF / 2; for (i = 1; i <= n; i++) { d = $i - $(i + n);
            if (box != "") d -= l[i] * int(d / l[i] + (d < 0 ? -0.5 : 0.5));
            if (d < 0) d = -d; if (d > m) m = d; s += d * d; c++ } }
        END { printf "max %.3e rms %.3e", m, sqrt(s / c) }'
}

# name "configuration" topology "mdp lines separated by ;", which replace those above
ranks() {
    name=$1; conf=$2; top=$3; mdp=$4
    case "$ONLY" in "  ") ;; *" $name "*) ;; *) return 0 ;; esac
    printf '%s\n' "$COMMON;$mdp" | tr ';' '\n' \
        | awk -F= '{ if (!($1 in v)) k[++n] = $1; v[$1] = $0 } END { for (i = 1; i <= n; i++) print v[k[i]] }' \
        > "$name.mdp"
    "$GMX" -quiet grompp -f "$name.mdp" -c "$conf" -p "$top" -o "$name.tpr" \
        -po "$name.out.mdp" -maxwarn 20 > "$name.log" 2>&1 \
        || { echo "FAIL  $name"; grep -A4 -i ERROR "$name.log" || true; return 0; }
    cp "$name.tpr" "$OUT/$name.tpr"
    for n in $RANKS; do
        run="$name-$n"
        # One rank is the run without domain decomposition that the port is verified against.
        GMX_DD_SINGLE_RANK=0 "$GMX" -quiet mdrun -s "$name.tpr" -deffnm "$run" -ntmpi "$n" \
            -ntomp 1 -npme 0 -dlb no -reprod > "$run.out" 2>&1 \
            || { echo "FAIL  $run"; grep -B2 -A12 -i "error\|fatal" "$run.out" | head -40
                 continue; }
        cp "$run.edr" "$OUT/$run.edr"
        # What depends on the machine and the day is left out.
        sed -n '/^Initializing Domain Decomposition/,/^Using [0-9]* MPI thread/p' "$run.log" \
            | sed '/^Using [0-9]* MPI thread/d' > "$OUT/$run.dd.txt"
        [ -s "$OUT/$run.dd.txt" ] || rm -f "$OUT/$run.dd.txt"
        # Positions, velocities and energies as text, to compare them.
        echo 0 | "$GMX" -quiet trjconv -f "$run.trr" -s "$name.tpr" -o "$run.g96" -dump 0.04 \
            -ndec 9 > /dev/null 2>&1
        awk '/^POSITION/ { p = 1; next } /^END/ { p = 0 } p { print $5, $6, $7 }' "$run.g96" > "$run.x"
        awk '/^VELOCITY/ { p = 1; next } /^END/ { p = 0 } p { print $5, $6, $7 }' "$run.g96" > "$run.v"
        awk '/^BOX/ { p = 1; next } /^END/ { p = 0 } p { print $1, $2, $3 }' "$run.g96" > "$run.box"
        echo Potential | "$GMX" -quiet energy -f "$run.edr" -o "$run.xvg" > /dev/null 2>&1
        grep -v '^[#@]' "$run.xvg" | awk '{ print $2 }' > "$run.e"
        if [ "$n" = 1 ]; then
            cp "$run.trr" "$OUT/$run.trr"
            scale=$(awk '{ if ($1 < 0) $1 = -$1; if ($1 > m) m = $1 } END { print m }' "$run.e")
        else
            echo "$name on $n ranks against one: potential energy $(differ "$run.e" "$name-1.e")" \
                "of $scale kJ/mol; positions $(differ "$run.x" "$name-1.x" "$run.box") nm;" \
                "velocities $(differ "$run.v" "$name-1.v") nm/ps" >> "$OUT/differences.new"
        fi
        echo "ok    $run"
    done
}

: > "$OUT/differences.new"
# Water, 5184 atoms: eight boxes of 216 molecules.
"$GMX" -quiet genconf -f "$DB/spc216.gro" -nbox 2 2 2 -o water.gro > genconf.log 2>&1
sed 's/^SOL .*/SOL 1728/' "$DB/spc216.top" > water.top
ranks water      water.gro water.top ""
ranks water-flex water.gro water.top "define=-DFLEXIBLE;dt=0.0005"
ranks water-npt  water.gro water.top "tcoupl=v-rescale;pcoupl=c-rescale;nsttcouple=5;nstpcouple=5"
# Atoms with nothing but Lennard-Jones interactions.
ranks argon "$DB/argon5832.gro" "$DB/argon5832.top" "coulombtype=Cut-off;rcoulomb=0.9;rvdw=0.9;rlist=1.0"
# A protein alone in a large box, with constraints of bonds to hydrogen.
ranks lysozyme "$DB/lysozyme.gro" "$DB/lysozyme.top" "constraints=h-bonds;coulombtype=Reaction-Field;epsilon-rf=0"

if [ "$ONLY" = "  " ]; then
    mv "$OUT/differences.new" "$OUT/differences.txt"
else
    cat "$OUT/differences.new"; rm -f "$OUT/differences.new"
fi
du -sh "$OUT"
