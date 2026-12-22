// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the distance and orientation restraints of the pinned GROMACS. Same rules as
// gmxo_shim.cpp; the results are kept in a buffer the caller copies out.

#include "gmxpre.h"

#include <cstdint>
#include <cstring>

#include <array>
#include <memory>
#include <vector>

#include "gromacs/domdec/domdec.h"
#include "gromacs/domdec/localatomsetmanager.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/listed_forces/disre.h"
#include "gromacs/listed_forces/orires.h"
#include "gromacs/mdlib/wholemoleculetransform.h"
#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/topology/mtop_util.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/vec.h"

namespace
{

std::vector<float> g_values;

template<typename T>
void put(const T& list)
{
    g_values.insert(g_values.end(), list.begin(), list.end());
}

} // namespace

extern "C" {

void gmxo_nmr_take(float* out, std::int64_t n)
{
    if (n == static_cast<std::int64_t>(g_values.size()) && n > 0)
    {
        std::memcpy(out, g_values.data(), 4 * g_values.size());
    }
}

/*! The restraints of a run input file at numSteps sets of positions, one after the other,
 *  after each of which the averages over time are kept. virial: whether shift forces are
 *  asked for. Per step: energy and violation of the distance restraints, distances,
 *  averages; deviation and energy of the orientation restraints, averaged and present
 *  orientations, eigenvalues and vectors; forces; shift forces. Returns the number of
 *  values, -2 when GROMACS threw. */
std::int64_t gmxo_nmr(const char* path, const float* x, int natoms, int numSteps, int molPbc, int virial)
{
    g_values.clear();
    try
    {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(path, &ir, &state, &mtop);
        if (mtop.natoms != natoms)
        {
            return -3;
        }
        gmx_localtop_t top(mtop.ffparams);
        gmx_mtop_generate_local_top(mtop, &top, false);
        const auto& pairs   = top.idef.il[InteractionFunction::DistanceRestraints];
        const auto& vectors = top.idef.il[InteractionFunction::OrientationRestraints];

        t_disresdata disres;
        std::memset(&disres, 0, sizeof(disres));
        init_disres(nullptr, mtop, &ir, DisResRunMode::MDRun, DDRole::Main, NumRanks::Single,
                    MPI_COMM_NULL, nullptr, &disres, &state, false);
        gmx::LocalAtomSetManager                    atomSets;
        std::unique_ptr<t_oriresdata>               orires;
        std::unique_ptr<gmx::WholeMoleculeTransform> transform;
        if (vectors.size() > 0)
        {
            extendStateWithOriresHistory(mtop, ir, &state);
            orires = std::make_unique<t_oriresdata>(nullptr, mtop, ir, nullptr, &state, &atomSets);
            transform = std::make_unique<gmx::WholeMoleculeTransform>(mtop, ir.pbcType, false);
        }
        t_pbc pbc;
        set_pbc(&pbc, ir.pbcType, state.box);
        const t_pbc* usedPbc = molPbc != 0 ? &pbc : nullptr;

        for (int step = 0; step < numSteps; step++)
        {
            std::vector<gmx::RVec> xs(natoms);
            std::memcpy(xs.data(), x + static_cast<std::size_t>(3) * natoms * step, 12UL * natoms);
            const rvec*                         xp = as_rvec_array(xs.data());
            std::vector<std::array<real, 4>>    f(natoms, { 0, 0, 0, 0 });
            std::vector<gmx::RVec>              fshift(gmx::c_numShiftVectors, { 0, 0, 0 });
            rvec4* fp      = reinterpret_cast<rvec4*>(f.data());
            rvec*  fshiftp = virial != 0 ? as_rvec_array(fshift.data()) : nullptr;
            real   dvdl    = 0;
            if (orires)
            {
                transform->updateForAtomPbcJumps(xs, state.box);
                const auto whole = transform->wholeMoleculeCoordinates(xs, state.box);
                g_values.push_back(calc_orires_dev(nullptr, vectors.size(), vectors.iatoms.data(),
                                                   top.idef.iparams.data(), whole, xp, usedPbc,
                                                   orires.get()));
            }
            if (disres.nres > 0)
            {
                calc_disres_R_6(nullptr, nullptr, pairs.size(), pairs.iatoms.data(), xp, usedPbc,
                                &disres, &state.hist);
                g_values.push_back(ta_disres(pairs.size(), pairs.iatoms.data(), top.idef.iparams.data(),
                                             xp, fp, fshiftp, usedPbc, 0, &dvdl, {}, nullptr,
                                             &disres, nullptr, nullptr));
                g_values.push_back(disres.sumviol);
                put(gmx::constArrayRefFromArray(disres.rt, disres.npair));
                put(gmx::constArrayRefFromArray(disres.rm3tav, disres.npair));
            }
            if (orires)
            {
                g_values.push_back(::orires(vectors.size(), vectors.iatoms.data(),
                                            top.idef.iparams.data(), xp, fp, fshiftp, usedPbc, 0,
                                            &dvdl, {}, nullptr, nullptr, orires.get(), nullptr));
                put(orires->orientationsTimeAndEnsembleAv);
                put(orires->orientations);
                diagonalize_orires_tensors(orires.get());
                put(orires->eigenOutput);
            }
            for (const auto& v : f)
            {
                g_values.insert(g_values.end(), v.begin(), v.begin() + 3);
            }
            for (const auto& v : fshift)
            {
                for (int d = 0; d < DIM; d++)
                {
                    g_values.push_back(v[d]);
                }
            }
            if (disres.nres > 0)
            {
                update_disres_history(disres, &state.hist);
            }
            if (orires)
            {
                orires->updateHistory();
            }
        }
        return static_cast<std::int64_t>(g_values.size());
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"
