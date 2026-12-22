#!/bin/sh
# Regenerates the checkpoint files in this directory with the pinned GROMACS
# (`cargo xtask oracle build` first): short runs of `gmx mdrun`, which leave a checkpoint
# of their last step. Each file has the time it was written, so that a new one differs.
# Usage: tests/refdata/cpt/generate.sh   (from the repository root)
set -eu
ROOT=$(pwd)
DB="$ROOT/vendors/gromacs/src/testutils/simulationdatabase"
OUT="$ROOT/tests/refdata/cpt"
export GMXLIB="$ROOT/vendors/gromacs/share/top"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
# The files have the path of the program.
cp "$ROOT/target/oracle/build/bin/gmx" gmx
GMX=./gmx
export LD_LIBRARY_PATH="$ROOT/target/oracle/build/lib" DYLD_LIBRARY_PATH="$ROOT/target/oracle/build/lib"
export GMXDATA="$ROOT/vendors/gromacs/share"

# name system simulator "mdp lines separated by ;" [extra mdrun arguments]
make() {
    name=$1; sys=$2; simulator=$3; mdp=$4; shift 4
    case "$mdp" in *nsteps*) ;; *) mdp="$mdp;nsteps=8" ;; esac
    case "$mdp" in *ld-seed*) ;; *) mdp="$mdp;ld-seed=1993;gen-seed=1993" ;; esac
    printf '%s\n' "$mdp" | tr ';' '\n' > in.mdp
    rm -f out.*
    unset GMX_USE_MODULAR_SIMULATOR GMX_DISABLE_MODULAR_SIMULATOR
    case $simulator in
        modular) export GMX_USE_MODULAR_SIMULATOR=ON ;;
        *) export GMX_DISABLE_MODULAR_SIMULATOR=ON ;;
    esac
    ndx=""
    [ -f "$DB/$sys.ndx" ] && ndx="-n $DB/$sys.ndx"
    if "$GMX" -quiet grompp -f in.mdp -c "$DB/$sys.gro" -r "$DB/$sys.gro" -p "$DB/$sys.top" $ndx \
        -o out.tpr -po po.mdp -maxwarn 20 > log 2>&1 &&
        "$GMX" -quiet mdrun -s out.tpr -deffnm out -ntmpi 1 "$@" >> log 2>&1; then
        cp out.cpt "$OUT/$name.cpt"
        echo "ok    $name"
    else
        echo "FAIL  $name"; grep -A8 -E "^ERROR|^Fatal error|^Condition|^Error|^Assertion" log | head -30
    fi
}

SMALL="rcoulomb=0.7;rvdw=0.7;nstcalcenergy=1;nstenergy=5"
VAC="rcoulomb=1.4;rvdw=1.4;nstcalcenergy=1;nstenergy=5"
TC="tc-grps=System;tau-t=0.5;ref-t=300"
make leapfrog-npt spc2          legacy  "$SMALL;tcoupl=v-rescale;$TC;pcoupl=parrinello-rahman;tau-p=2;compressibility=4.5e-5;ref-p=1;gen-vel=yes"
make leapfrog-nh  spc2          modular "$SMALL;tcoupl=nose-hoover;nh-chain-length=1;$TC;pcoupl=c-rescale;tau-p=2;compressibility=4.5e-5;ref-p=1"
make vv-mttk      argon12       legacy  "$SMALL;integrator=md-vv;tcoupl=nose-hoover;nh-chain-length=4;$TC;pcoupl=mttk;tau-p=2;compressibility=4.5e-5;ref-p=1"
make vv-modular   argon12       modular "$SMALL;integrator=md-vv;tcoupl=v-rescale;$TC"
# The legacy simulator writes no checkpoints for expanded ensembles.
make expanded nonanol_vacuo modular "$VAC;integrator=md-vv;tcoupl=v-rescale;$TC;free-energy=expanded;couple-moltype=nonanol;couple-lambda0=vdw-q;couple-lambda1=none;fep-lambdas=0 0.5 1;init-lambda-state=0;nstexpanded=2;lmc-stats=minvar;lmc-move=barker;lmc-seed=5;nstdhdl=2"
make free-energy  nonanol_vacuo legacy  "$VAC;integrator=sd;$TC;free-energy=yes;couple-moltype=nonanol;couple-lambda0=vdw-q;couple-lambda1=none;fep-lambdas=0 0.5 1;init-lambda-state=1;nstdhdl=2;calc-lambda-neighbors=-1;separate-dhdl-file=no;dh-hist-size=0"
make orires       orires_1lvz   legacy  "$VAC;orire=yes;orire-fc=1;orire-tau=1;nstorireout=1;orire-fitgrp=System"
make pull         spc2          legacy  "$SMALL;pull=yes;pull-ncoords=1;pull-ngroups=2;pull-group1-name=FirstWaterMolecule;pull-group2-name=SecondWaterMolecule;pull-coord1-type=umbrella;pull-coord1-geometry=distance;pull-coord1-groups=1 2;pull-coord1-k=1000;pull-coord1-init=0.6;pull-coord1-rate=0.1;pull-nstxout=20;pull-nstfout=20;pull-xout-average=yes;pull-fout-average=yes;pull-pbc-ref-prev-step-com=yes;pull-group1-pbcatom=1;pull-group2-pbcatom=4"
make awh          alanine_vacuo legacy  "$VAC;integrator=sd;$TC;pull=yes;pull-ngroups=4;pull-ncoords=1;pull-group1-name=C_&_r_1;pull-group2-name=N_&_r_2;pull-group3-name=CA;pull-group4-name=C_&_r_2;pull-coord1-geometry=dihedral;pull-coord1-groups=1 2 2 3 3 4;pull-coord1-k=4000;pull-coord1-kB=1000;pull-coord1-type=external-potential;pull-coord1-potential-provider=awh;awh=yes;awh-potential=umbrella;awh-share-multisim=no;awh-nbias=1;awh-nstout=5;awh1-error-init=5;awh1-ndim=1;awh1-dim1-coord-index=1;awh1-dim1-start=-180;awh1-dim1-end=180;awh1-dim1-force-constant=400;awh1-dim1-diffusion=10;awh-nstsample=1;awh-nsamples-update=1"
make ed           essentialdynamics legacy "$(grep -v '^;' $DB/essentialdynamics.mdp | tr '\n' ';')" -ei "$DB/essentialdynamics-linfix.edi"
make swap         OctaneSandwich-z legacy "nsteps=2;dt=0.004;tcoupl=v-rescale;$TC;constraints=all-bonds;swapcoords=Z;swap_frequency=1;split_group0=Ch0;split_group1=Ch1;massw_split0=yes;massw_split1=no;solvent_group=SOL;cyl0_r=0.9;cyl0_up=0.75;cyl0_down=0.75;cyl1_r=0.9;cyl1_up=0.75;cyl1_down=0.75;coupl_steps=1;iontypes=2;iontype0-name=NA+;iontype0-in-A=19;iontype0-in-B=0;iontype1-name=CL-;iontype1-in-A=19;iontype1-in-B=0;threshold=1"
