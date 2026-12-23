#!/bin/sh
# Regenerates `grids.txt`: what `gmx mdrun -ntmpi N` of the pinned GROMACS says about the
# domain decomposition of some run inputs for many numbers of ranks, with and without ranks
# for PME only: the limits of the cell size, the grid that is chosen, or why there is none.
# The run inputs are those of this directory and of `tests/refdata/tpr`.
# Usage: tests/refdata/ranks/grids.sh   (from the repository root; takes half an hour. Runs
# that `grids.txt` has are kept, so that it can be made in parts.)
set -eu
ROOT=$(pwd)
GMX="$ROOT/target/oracle/build/bin/gmx"
OUT="$ROOT/tests/refdata/ranks/grids.txt"
export GMX_DISABLE_SIMD_KERNELS=1 GMX_DISABLE_MODULAR_SIMULATOR=1 GMX_MAXBACKUP=-1
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
: > grids.txt
[ -f "$OUT" ] && cp "$OUT" old-all.txt

# One run without steps; the part of the log about the decomposition, and the error if any.
grid() {
    tpr=$1; ranks=$2; npme=$3
    # A run that the file has already is not made again: delete the file for all new.
    if [ -f old-all.txt ] && awk -v head="== $tpr $ranks $npme" '
            $0 == head { on = 1; found = 1; print; next } /^== / { on = 0 } on { print }
            END { exit !found }' old-all.txt > old.txt; then
        cat old.txt >> grids.txt
        return 0
    fi
    echo "== $tpr $ranks $npme" >> grids.txt
    timeout 300 "$GMX" -quiet mdrun -s "$ROOT/tests/refdata/$tpr.tpr" -ntmpi "$ranks" -ntomp 1 \
        -npme "$npme" -dlb no -nsteps 0 -deffnm run > /dev/null 2> err.txt || true
    [ -f run.log ] || : > run.log
    sed -n '/^Initializing Domain Decomposition/,/^Local state does not use filler/p' run.log \
        | { grep -v '^Local state' || true; } >> grids.txt
    sed -n '/^Fatal error:/,/^For more information/p' err.txt \
        | { grep -v '^For more' || true; } >> grids.txt
    rm -f run.log err.txt run.edr run.gro run.trr run.cpt
}

for tpr in ranks/water ranks/water-npt ranks/argon ranks/lysozyme tpr/spc216-pme-npt \
    tpr/spc216-rf-nh tpr/villin-pme tpr/argon5832-ljpme tpr/spc-methanol tpr/alanine-vsite \
    tpr/tip5p; do
    for ranks in 2 3 4 5 6 7 8 9 10 12 14 15 16 18 20 24 27 32; do
        grid "$tpr" "$ranks" 0
    done
    echo "ok    $tpr"
    cp grids.txt "$OUT"
done
for tpr in ranks/water tpr/villin-pme tpr/argon5832-ljpme; do
    grid "$tpr" 8 2
    grid "$tpr" 12 4
    grid "$tpr" 16 4
    grid "$tpr" 16 6
    grid "$tpr" 24 8
done
cp grids.txt "$OUT"
wc -l "$OUT"
