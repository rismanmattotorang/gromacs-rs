// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the force and engine code of the pinned GROMACS (Phase 3 units). Same rules
// as gmxo_shim.cpp: one call per batch, no ownership crosses the boundary, exceptions are
// caught and returned as a status (-1 std::exception, -2 anything else).

#include "gmxpre.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <memory>
#include <vector>

#include "gromacs/gpu_utils/hostallocator.h"
#include "gromacs/listed_forces/bonded.h"
#include "gromacs/listed_forces/pairs.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/simulation_workload.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/tables/forcetable.h"
#include "gromacs/topology/idef.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/vec.h"
#include "gromacs/utility/vectypes.h"

namespace
{

const rvec* asMatrix(const float* box9)
{
    return reinterpret_cast<const rvec*>(box9);
}

std::vector<t_iparams> makeIparams(const uint32_t* cells, int ntypes)
{
    static_assert(sizeof(t_iparams) == 48, "the union image is twelve 4-byte cells");
    static_assert(sizeof(real) == sizeof(float), "the oracle is a mixed-precision build");
    std::vector<t_iparams> ip(static_cast<std::size_t>(ntypes) + 1);
    if (ntypes > 0)
    {
        std::memcpy(ip.data(), cells, sizeof(t_iparams) * ntypes);
    }
    return ip;
}

//! Forces as rvec4 and shift forces with guard vectors on both sides (a triclinic box can
//! give shift indices outside the 45 vectors).
struct ForceBuffers
{
    static constexpr int guard     = 64;
    static constexpr int numShifts = 45;
    std::vector<real>    f4, fs;

    ForceBuffers(const float* f, int natoms, const float* fshift) :
        f4(4 * static_cast<std::size_t>(natoms) + 4, 0), fs(3 * (numShifts + 2 * guard), 0)
    {
        for (int i = 0; i < natoms; i++)
        {
            for (int d = 0; d < 3; d++)
            {
                f4[4 * i + d] = f[3 * i + d];
            }
        }
        std::memcpy(fs.data() + 3 * guard, fshift, 3 * numShifts * sizeof(real));
    }
    rvec4* force() { return reinterpret_cast<rvec4*>(f4.data()); }
    rvec*  shift() { return reinterpret_cast<rvec*>(fs.data() + 3 * guard); }
    //! Copies back; returns false when a guard vector was written.
    bool finish(float* f, int natoms, float* fshift) const
    {
        for (int i = 0; i < natoms; i++)
        {
            for (int d = 0; d < 3; d++)
            {
                f[3 * i + d] = f4[4 * i + d];
            }
        }
        std::memcpy(fshift, fs.data() + 3 * guard, 3 * numShifts * sizeof(real));
        for (int i = 0; i < 3 * guard; i++)
        {
            uint32_t lo, hi;
            std::memcpy(&lo, &fs[i], 4);
            std::memcpy(&hi, &fs[3 * (guard + numShifts) + i], 4);
            if (lo != 0 || hi != 0)
            {
                return false;
            }
        }
        return true;
    }
};

} // namespace

extern "C" {

/*! cmap_dihs (ftype CMAP) or calculateSimpleBond for a tabulated function type.
 *
 *  CMAP: ntab grids of extent n each, tableData holds n * n * 4 values per grid.
 *  Tabulated: ntab tables of n intervals each (n + 1 points, four values per point) with
 *  the given scale; the same tables serve bonds, angles and dihedrals.
 *  Returns 0, or -4 when a shift force landed outside the shift vectors.
 */
int gmxo_bonded_tables(int ftype, int nbonds, const int* iatoms, const uint32_t* iparamCells, int ntypes, int ntab, int n, float scale, const float* tableData, const float* x, float* f, int natoms, float* fshift, int pbcType, const float* box9, float lambda, float* dvdl, int flavor, float* energy)
{
    try
    {
        std::vector<t_iparams> ip = makeIparams(iparamCells, ntypes);
        t_pbc                  pbc;
        if (pbcType >= 0)
        {
            set_pbc(&pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        }
        const t_pbc* pbcPtr = pbcType >= 0 ? &pbc : nullptr;
        const rvec*  xr     = reinterpret_cast<const rvec*>(x);
        const auto   type   = static_cast<InteractionFunction>(ftype);
        const auto   fl     = static_cast<BondedKernelFlavor>(flavor);
        ForceBuffers buf(f, natoms, fshift);
        if (type == InteractionFunction::DihedralEnergyCorrectionMap)
        {
            CmapGrids grids;
            for (int t = 0; t < ntab; t++)
            {
                CmapGrid g(n, n);
                std::memcpy(g.toArrayRef().data(), tableData + 4 * n * n * t, 4 * n * n * sizeof(real));
                grids.push_back(g);
            }
            *energy = cmap_dihs(nbonds, iatoms, ip.data(), grids, xr, buf.force(), computeVirial(fl) ? buf.shift() : nullptr,
                                pbcPtr, lambda, dvdl, {}, nullptr, nullptr, nullptr, nullptr);
        }
        else
        {
            t_fcdata fcd;
            for (int t = 0; t < ntab; t++)
            {
                bondedtable_t b;
                b.n     = n;
                b.scale = scale;
                b.data.assign(tableData + 4 * (n + 1) * t, tableData + 4 * (n + 1) * (t + 1));
                fcd.bondtab.push_back(b);
                fcd.angletab.push_back(b);
                fcd.dihtab.push_back(b);
            }
            *energy = calculateSimpleBond(type, nbonds, iatoms, ip.data(), xr, buf.force(), buf.shift(), pbcPtr, lambda, dvdl,
                                          {}, &fcd, nullptr, nullptr, nullptr, fl);
        }
        return buf.finish(f, natoms, fshift) ? 0 : -4;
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

/*! The 1-4 pair table of make_tables. sc9 as in gmxo_pairs. Writes at most cap values and
 *  returns the number of values the table has (12 per point).
 */
int gmxo_pair_table(float range, float* out, int cap, float* scale, float* interactionRange)
{
    try
    {
        interaction_const_t ic;
        const auto          table = gmx::make_tables(nullptr, ic, nullptr, range, GMX_MAKETABLES_14ONLY);
        *scale                    = table->scale;
        *interactionRange         = table->interactionRange;
        const int size            = static_cast<int>(table->data.size());
        if (size <= cap)
        {
            std::memcpy(out, table->data.data(), size * sizeof(real));
        }
        return size;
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

/*! do_pairs for one list. mode: 0 forces (scalar analytical kernel when it applies),
 *  2 virial and energy, 3 energy. fep: run with perturbation; sc9: alphaVdw,
 *  alphaCoulomb, sigma6WithInvalidSigma, sigma6Minimum, gapsysScaleLinpointVdW,
 *  gapsysScaleLinpointCoul, gapsysSigma6VdW, Coulomb cut-off, (unused). perturbed holds one
 *  byte per atom, or is null for no perturbed atoms. energies: 2 * ngroups^2, Coulomb then
 *  Van der Waals; dvdl2: Coulomb, Van der Waals.
 */
int gmxo_pairs(int ftype, int nbonds, const int* iatoms, const uint32_t* iparamCells, int ntypes, float range, float epsfac, float fudgeQQ, const float* chargeA, const float* chargeB, const unsigned char* perturbed, const unsigned short* cENER, int ngroups, int fep, int gapsys, int lambdaPower, const float* sc9, const float* lambda2, int listPerturbed, const float* x, float* f, int natoms, float* fshift, int pbcType, const float* box9, int mode, float* energies, float* dvdl2)
{
    try
    {
        std::vector<t_iparams> ip = makeIparams(iparamCells, ntypes);
        t_lambda               fepvals;
        fepvals.sc_r_power   = 6.0;
        fepvals.sc_sigma     = 0.3;
        fepvals.sc_sigma_min = 0.3;
        t_forcerec fr{ gmx::HostAllocationPolicy{} };
        fr.ic                     = std::make_unique<interaction_const_t>();
        fr.ic->softCoreParameters = std::make_unique<interaction_const_t::SoftCoreParameters>(fepvals);
        auto& sc                  = *fr.ic->softCoreParameters;
        sc.alphaVdw               = sc9[0];
        sc.alphaCoulomb           = sc9[1];
        sc.lambdaPower            = lambdaPower;
        sc.sigma6WithInvalidSigma = sc9[2];
        sc.sigma6Minimum          = sc9[3];
        sc.softcoreType           = gapsys ? SoftcoreType::Gapsys : SoftcoreType::Beutler;
        sc.gapsysScaleLinpointVdW  = sc9[4];
        sc.gapsysScaleLinpointCoul = sc9[5];
        sc.gapsysSigma6VdW         = sc9[6];
        fr.ic->coulomb.cutoff      = sc9[7];
        fr.ic->coulomb.epsfac      = epsfac;
        fr.pairsTable              = gmx::make_tables(nullptr, *fr.ic, nullptr, range, GMX_MAKETABLES_14ONLY);
        fr.efep             = fep ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
        fr.fudgeQQ          = fudgeQQ;
        fr.use_simd_kernels = false;
        fr.bMolPBC          = pbcType >= 0;

        t_pbc pbc;
        if (pbcType >= 0)
        {
            set_pbc(&pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        }
        gmx::StepWorkload stepWork;
        stepWork.computeVirial = mode == 2;
        stepWork.computeEnergy = mode != 0;

        ForceBuffers      buf(f, natoms, fshift);
        gmx_grppairener_t grpp(ngroups);
        real              lambda[static_cast<int>(FreeEnergyPerturbationCouplingType::Count)] = { 0 };
        real              dvdl[static_cast<int>(FreeEnergyPerturbationCouplingType::Count)]   = { 0 };
        lambda[static_cast<int>(FreeEnergyPerturbationCouplingType::Coul)] = lambda2[0];
        lambda[static_cast<int>(FreeEnergyPerturbationCouplingType::Vdw)]  = lambda2[1];
        const std::unique_ptr<bool[]> pert(new bool[natoms + 1]());
        for (int i = 0; perturbed != nullptr && i < natoms; i++)
        {
            pert[i] = perturbed[i] != 0;
        }
        do_pairs(static_cast<InteractionFunction>(ftype), nbonds, iatoms, ip.data(), reinterpret_cast<const rvec*>(x), buf.force(),
                 buf.shift(), pbcType >= 0 ? &pbc : nullptr, lambda, dvdl, gmx::constArrayRefFromArray(chargeA, natoms),
                 gmx::constArrayRefFromArray(chargeB, natoms),
                 perturbed ? gmx::constArrayRefFromArray(pert.get(), natoms) : gmx::ArrayRef<const bool>(),
                 gmx::constArrayRefFromArray(cENER, natoms), ngroups, fr, listPerturbed != 0, stepWork, &grpp, nullptr);
        const bool nonBonded = static_cast<InteractionFunction>(ftype) == InteractionFunction::LennardJonesCoulombNonBondedPairs;
        const auto& el = grpp.energyGroupPairTerms[nonBonded ? NonBondedEnergyTerms::CoulombSR : NonBondedEnergyTerms::Coulomb14];
        const auto& lj = grpp.energyGroupPairTerms[nonBonded ? NonBondedEnergyTerms::LJSR : NonBondedEnergyTerms::LJ14];
        for (int i = 0; i < ngroups * ngroups; i++)
        {
            energies[i]                     = el[i];
            energies[ngroups * ngroups + i] = lj[i];
        }
        dvdl2[0] = dvdl[static_cast<int>(FreeEnergyPerturbationCouplingType::Coul)];
        dvdl2[1] = dvdl[static_cast<int>(FreeEnergyPerturbationCouplingType::Vdw)];
        return buf.finish(f, natoms, fshift) ? 0 : -4;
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
