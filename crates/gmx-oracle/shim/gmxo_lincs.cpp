// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over LINCS of the pinned GROMACS. Same rules as gmxo_shim.cpp. This file is also
// included by gmxo_lincs_plain.cpp, which compiles upstream's lincs.cpp without SIMD.

#ifndef GMXO_LINCS_FUNCTION
#    define GMXO_LINCS_FUNCTION gmxo_lincs
#    include "gmxpre.h"
#endif

#include <cstring>

#include <memory>
#include <vector>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/math/arrayrefwithpadding.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/mdlib/constr.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/lincs.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/idef.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/listoflists.h"

extern "C" {

/*! init_lincs, set_lincs and one constrain_lincs for one molecule of natoms atoms.
 *  iatoms: ncon entries `type, i, j`; those after the first numCoupled are constraints without
 *  coupling in the topology. numFlexible: as passed to init_lincs. setMasses: inverse masses for set_lincs, with
 *  setLambda; invmass and lambda are for constrain_lincs. econq: ConstraintVariable.
 *  prime: xprime (in and out) or the vectors to project (in). proj: null, or the array to
 *  correct when projecting. pbcType < 0: no pbc. v, vir9 may be null.
 *  Returns 1 when constrained, 0 when LINCS failed, negative on an exception.
 */
int GMXO_LINCS_FUNCTION(int ncon, int numCoupled, int numFlexible, const int* iatoms, int ntypes, const float* dA, const float* dB, int natoms,
                        const float* setMasses, float setLambda, const float* invmass, int massPerturbed,
                        int nIter, int nOrder, int dynamics, int fep, double deltaT, float warnAngle, int maxwarn,
                        int pbcType, const float* box9, const float* x, float* prime, float* proj, float lambda,
                        float* dvdl, float invdt, float* v, float* vir9, int econq, int* warncount, float* rmsd)
{
    try
    {
        gmx_mtop_t mtop;
        mtop.ffparams.iparams.resize(ntypes);
        mtop.ffparams.functype.resize(ntypes, InteractionFunction::Constraints);
        for (int i = 0; i < ntypes; i++)
        {
            mtop.ffparams.iparams[i].constr.dA = dA[i];
            mtop.ffparams.iparams[i].constr.dB = dB[i];
        }
        mtop.moltype.resize(1);
        mtop.moltype[0].atoms.nr = natoms;
        mtop.moltype[0].ilist[InteractionFunction::Constraints].iatoms.assign(iatoms, iatoms + 3 * numCoupled);
        mtop.moltype[0].ilist[InteractionFunction::ConstraintsNoCoupling].iatoms.assign(iatoms + 3 * numCoupled,
                                                                                        iatoms + 3 * ncon);
        mtop.molblock.resize(1);
        mtop.molblock[0].type = 0;
        mtop.molblock[0].nmol = 1;
        mtop.natoms           = natoms;
        const std::vector<gmx::ListOfLists<int>> at2con = { gmx::make_at2con(
                mtop.moltype[0], mtop.ffparams.iparams, gmx::flexibleConstraintTreatment(dynamics != 0)) };
        gmx_omp_nthreads_set(ModuleMultiThread::Lincs, 1);
        std::unique_ptr<gmx::Lincs, void (*)(gmx::Lincs*)> li(
                gmx::init_lincs(nullptr, mtop, numFlexible, at2con, false, massPerturbed != 0, nIter, nOrder, nullptr),
                gmx::done_lincs);
        InteractionDefinitions idef(mtop.ffparams);
        idef.il[InteractionFunction::Constraints].iatoms.assign(iatoms, iatoms + 3 * ncon);
        gmx::set_lincs(idef, natoms, gmx::constArrayRefFromArray(setMasses, natoms), setLambda, dynamics != 0,
                       nullptr, li.get());

        t_inputrec ir;
        ir.efep           = fep ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
        ir.delta_t        = deltaT;
        ir.LincsWarnAngle = warnAngle;
        t_pbc  pbc;
        matrix box = { { 0 } };
        if (pbcType >= 0)
        {
            std::memcpy(box, box9, sizeof(box));
            set_pbc(&pbc, static_cast<PbcType>(pbcType), box);
        }
        const size_t                 bytes = 3 * sizeof(float) * natoms;
        gmx::PaddedVector<gmx::RVec> xp(natoms), pp(natoms);
        std::memcpy(static_cast<void*>(xp.data()), x, bytes);
        std::memcpy(static_cast<void*>(pp.data()), prime, bytes);
        std::vector<gmx::RVec> fp(natoms);
        if (proj)
        {
            std::memcpy(static_cast<void*>(fp.data()), proj, bytes);
        }
        const auto vr = v ? gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(v), natoms)
                          : gmx::ArrayRef<gmx::RVec>();
        t_nrnb nrnb;
        tensor vir = { { 0 } };
        if (vir9)
        {
            std::memcpy(vir, vir9, sizeof(vir));
        }
        const bool ok = gmx::constrain_lincs(true, ir, 0, li.get(), gmx::constArrayRefFromArray(invmass, natoms), nullptr,
                                             nullptr, xp.arrayRefWithPadding().constArrayRefWithPadding(),
                                             pp.arrayRefWithPadding(), fp, box, pbcType >= 0 ? &pbc : nullptr, lambda,
                                             dvdl, invdt, vr, vir9 != nullptr, vir,
                                             static_cast<gmx::ConstraintVariable>(econq), &nrnb, maxwarn, warncount,
                                             nullptr);
        std::memcpy(prime, pp.data(), bytes);
        if (proj)
        {
            std::memcpy(proj, fp.data(), bytes);
        }
        if (vir9)
        {
            std::memcpy(vir9, vir, sizeof(vir));
        }
        *rmsd = gmx::lincs_rmsd(li.get());
        return ok ? 1 : 0;
    }
    catch (const std::exception&)
    {
        return -1;
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"
