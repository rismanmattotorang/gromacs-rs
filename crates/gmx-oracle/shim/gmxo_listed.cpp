// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the local topology, the position restraints and the listed-forces driver of
// the pinned GROMACS. Same rules as gmxo_shim.cpp; results that have no fixed size are
// kept in a buffer the caller copies out with gmxo_listed_take.

#include "gmxpre.h"

#include <cstdint>
#include <cstring>

#include <memory>
#include <optional>
#include <vector>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/gpu_utils/hostallocator.h"
#include "gromacs/listed_forces/listed_forces.h"
#include "gromacs/listed_forces/position_restraints.h"
#include "gromacs/math/arrayrefwithpadding.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/simulation_workload.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/tables/forcetable.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/topology/mtop_atomloops.h"
#include "gromacs/topology/mtop_util.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/logger.h"

namespace
{

//! Results of the last call, as 4-byte cells.
std::vector<uint32_t> g_cells;

void put(int v)
{
    uint32_t c;
    std::memcpy(&c, &v, 4);
    g_cells.push_back(c);
}

void put(float v)
{
    uint32_t c;
    std::memcpy(&c, &v, 4);
    g_cells.push_back(c);
}

void putParams(const std::vector<t_iparams>& ip)
{
    put(static_cast<int>(ip.size()));
    const auto* p = reinterpret_cast<const unsigned char*>(ip.data());
    for (std::size_t i = 0; i < ip.size() * sizeof(t_iparams) / 4; i++)
    {
        uint32_t c;
        std::memcpy(&c, p + 4 * i, 4);
        g_cells.push_back(c);
    }
}

void putVectors(const gmx::RVec* v, int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int d = 0; d < 3; d++)
        {
            put(v[i][d]);
        }
    }
}

} // namespace

extern "C" {

//! Copies the results of the last call; the caller provides the size it was told.
void gmxo_listed_take(uint32_t* out, std::int64_t n)
{
    if (n == static_cast<std::int64_t>(g_cells.size()) && n > 0)
    {
        std::memcpy(out, g_cells.data(), 4 * g_cells.size());
    }
}

/*! gmx_mtop_generate_local_top for the topology of a run input file. A non-empty group
 *  replaces the file's intermolecular exclusion group. Returns the number of cells. */
std::int64_t gmxo_local_top(const char* path, int sortFreeEnergy, const int* group, int ngroup)
{
    g_cells.clear();
    try
    {
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(path, nullptr, &state, &mtop);
        if (ngroup > 0)
        {
            mtop.intermolecularExclusionGroup.assign(group, group + ngroup);
        }
        gmx_localtop_t top(mtop.ffparams);
        gmx_mtop_generate_local_top(mtop, &top, sortFreeEnergy != 0);
        for (const auto ftype : gmx::EnumerationWrapper<InteractionFunction>{})
        {
            const auto& il = top.idef.il[ftype].iatoms;
            put(static_cast<int>(il.size()));
            for (const int v : il)
            {
                put(v);
            }
            const bool bonded = (interaction_function[ftype].categories & sc_ifcBondedForce) != 0U;
            put(sortFreeEnergy != 0 && bonded ? top.idef.numNonperturbedInteractions[ftype] : 0);
        }
        put(top.idef.ilsort == ilsortFE_SORTED ? 1 : 0);
        putParams(top.idef.iparams_posres);
        putParams(top.idef.iparams_fbposres);
        put(static_cast<int>(top.excls.size()));
        for (std::size_t i = 0; i < top.excls.size(); i++)
        {
            put(static_cast<int>(top.excls[i].size()));
            for (const int v : top.excls[i])
            {
                put(v);
            }
        }
        return static_cast<std::int64_t>(g_cells.size());
    }
    catch (...)
    {
        return -2;
    }
}

/*! ListedForces::calculate on one thread for the topology and parameters of a run input
 *  file. mode: 0 forces (scalar kernels), 2 virial and energy, 3 energy. molPbc: whether
 *  molecules may be broken. lambda7: the lambda components. The file must hold no
 *  distance or orientation restraints and no tabulated interactions. Cells: forces,
 *  forces with virial, shift forces, diagonal of the direct virial, all energy terms,
 *  group energies (Coulomb14, LJ14, CoulombSR, LJSR), dvdl_nonlin of the seven
 *  components as float. */
std::int64_t gmxo_listed(const char* path, const float* x, int natoms, int mode, int molPbc, const float* lambda7)
{
    g_cells.clear();
    try
    {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(path, &ir, &state, &mtop);
        if (mtop.natoms != natoms
            || gmx_mtop_ftype_count(mtop, InteractionFunction::DistanceRestraints) > 0
            || gmx_mtop_ftype_count(mtop, InteractionFunction::OrientationRestraints) > 0)
        {
            return -3;
        }
        gmx_localtop_t top(mtop.ffparams);
        const bool     fep = ir.efep != FreeEnergyPerturbationType::No;
        gmx_mtop_generate_local_top(mtop, &top, fep);

        t_forcerec fr{ gmx::HostAllocationPolicy{} };
        fr.ic = std::make_unique<interaction_const_t>(
                init_interaction_const(nullptr, ir, mtop, false, std::nullopt));
        fr.pairsTable = gmx::make_tables(nullptr, *fr.ic, nullptr, ir.rlist + ir.tabext, GMX_MAKETABLES_14ONLY);
        fr.efep             = ir.efep;
        fr.fudgeQQ          = mtop.ffparams.fudgeQQ;
        fr.use_simd_kernels = false;
        fr.bMolPBC          = molPbc != 0;
        fr.pbcType          = ir.pbcType;
        fr.rc_scaling       = ir.pressureCouplingOptions.refcoord_scaling;
        fr.posresCom        = ir.posresCom;
        fr.posresComB       = ir.posresComB;

        const int numGroups =
                static_cast<int>(mtop.groups.groups[SimulationAtomGroupType::EnergyOutput].size());
        std::vector<real>             qA, qB;
        const std::unique_ptr<bool[]> perturbed(new bool[natoms + 1]());
        std::vector<unsigned short>   group;
        for (const AtomProxy a : AtomRange(mtop))
        {
            const t_atom& atom          = a.atom();
            perturbed[qA.size()]        = PERTURBED(atom);
            qA.push_back(atom.q);
            qB.push_back(atom.qB);
            group.push_back(getGroupType(
                    mtop.groups, SimulationAtomGroupType::EnergyOutput, a.globalAtomNumber()));
        }

        gmx_enerdata_t enerd(numGroups, nullptr);
        t_nrnb         nrnb;
        std::memset(&nrnb, 0, sizeof(nrnb));
        t_disresdata disres;
        std::memset(&disres, 0, sizeof(disres));
        t_fcdata fcdata;
        fcdata.disres = &disres;

        const int     numCom = std::max<int>(1, static_cast<int>(ir.posresCom.size()));
        gmx::MDLogger mdlog;
        ListedForces  listed(mtop.ffparams, numGroups, numCom, 1, ListedForces::interactionSelectionAll(),
                            nullptr, nullptr, mdlog, nullptr, fr, &nrnb);
        listed.setup(top.idef, natoms, false, {});

        gmx::PaddedVector<gmx::RVec> xp(natoms), fp(natoms);
        std::vector<gmx::RVec>       fVirial(natoms, gmx::RVec{ 0, 0, 0 });
        std::vector<gmx::RVec>       fshift(gmx::c_numShiftVectors, gmx::RVec{ 0, 0, 0 });
        for (int i = 0; i < natoms; i++)
        {
            xp[i] = { x[3 * i], x[3 * i + 1], x[3 * i + 2] };
            fp[i] = { 0, 0, 0 };
        }
        t_pbc pbc;
        set_pbc(&pbc, ir.pbcType, state.box);

        gmx::StepWorkload stepWork;
        stepWork.computeListedForces = true;
        stepWork.computeForces       = true;
        stepWork.computeVirial       = mode == 2;
        stepWork.computeEnergy       = mode != 0;
        stepWork.computeDhdl         = true;

        gmx::ForceWithShiftForces shiftForces(fp.arrayRefWithPadding(), true, fshift);
        gmx::ForceWithVirial      withVirial(fVirial, stepWork.computeVirial);
        gmx::ForceOutputs         out(shiftForces, true, withVirial);
        listed.calculate(state.box, xp.constArrayRefWithPadding(), {}, &fcdata, nullptr, &out, &pbc,
                         &enerd, gmx::constArrayRefFromArray(lambda7, 7), qA, qB,
                         gmx::constArrayRefFromArray(perturbed.get(), natoms), group, nullptr, stepWork);

        putVectors(fp.data(), natoms);
        putVectors(fVirial.data(), natoms);
        putVectors(fshift.data(), gmx::c_numShiftVectors);
        for (int d = 0; d < 3; d++)
        {
            put(static_cast<float>(out.forceWithVirial().getVirial()[d][d]));
        }
        for (const real v : enerd.term)
        {
            put(v);
        }
        for (const auto t : { NonBondedEnergyTerms::Coulomb14, NonBondedEnergyTerms::LJ14,
                              NonBondedEnergyTerms::CoulombSR, NonBondedEnergyTerms::LJSR })
        {
            for (int i = 0; i < numGroups * numGroups; i++)
            {
                put(enerd.grpp.energyGroupPairTerms[t][i]);
            }
        }
        for (const double v : enerd.dvdl_nonlin)
        {
            put(static_cast<float>(v));
        }
        fcdata.disres = nullptr;
        return static_cast<std::int64_t>(g_cells.size());
    }
    catch (...)
    {
        return -2;
    }
}

/*! posres_wrapper, or fbposres_wrapper with flat != 0. com: numCom vectors for state A,
 *  then for state B; comGroup may be null. Adds to f, virial3 and dvdl. */
int gmxo_position_restraints(int flat, int n, const int* iatoms, const uint32_t* cells, int ntypes, const float* x, float* f, int natoms, float* virial3, int pbcType, const float* box9, int scaling, const float* com, int numCom, const unsigned short* comGroup, float lambda, float* dvdl, float* energy)
{
    try
    {
        std::vector<t_iparams> ip(ntypes + 1);
        std::memcpy(ip.data(), cells, sizeof(t_iparams) * ntypes);
        t_forcerec fr{ gmx::HostAllocationPolicy{} };
        fr.rc_scaling = static_cast<RefCoordScaling>(scaling);
        fr.pbcType    = static_cast<PbcType>(pbcType);
        for (int i = 0; i < numCom; i++)
        {
            fr.posresCom.push_back({ com[3 * i], com[3 * i + 1], com[3 * i + 2] });
            const float* b = com + 3 * (numCom + i);
            fr.posresComB.push_back({ b[0], b[1], b[2] });
        }
        std::vector<gmx::RVec> bufA(numCom + 1), bufB(numCom + 1);
        t_pbc                  pbc;
        set_pbc(&pbc, fr.pbcType, reinterpret_cast<const rvec*>(box9));
        std::vector<real> f4(4 * static_cast<std::size_t>(natoms) + 4, 0);
        for (int i = 0; i < 3 * natoms; i++)
        {
            f4[4 * (i / 3) + i % 3] = f[i];
        }
        auto       forces = gmx::arrayRefFromArray(reinterpret_cast<rvec4*>(f4.data()), natoms);
        const auto list   = gmx::constArrayRefFromArray(iatoms, n);
        const auto groups = comGroup != nullptr ? gmx::constArrayRefFromArray(comGroup, natoms)
                                                : gmx::ArrayRef<const unsigned short>();
        gmx::RVec          virial(virial3[0], virial3[1], virial3[2]);
        std::vector<real>  lambdas(static_cast<int>(FreeEnergyPerturbationCouplingType::Count), lambda);
        const rvec*        xr = reinterpret_cast<const rvec*>(x);
        *energy = flat != 0 ? fbposres_wrapper(list, ip, pbc, xr, fr, groups, bufA, forces, &virial)
                            : posres_wrapper(list, ip, pbc, xr, lambdas, fr, groups, bufA, bufB, forces, &virial, dvdl);
        for (int i = 0; i < 3 * natoms; i++)
        {
            f[i] = f4[4 * (i / 3) + i % 3];
        }
        for (int d = 0; d < 3; d++)
        {
            virial3[d] = virial[d];
        }
        return 0;
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"
