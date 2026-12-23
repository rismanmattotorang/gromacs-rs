// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the pair search and the plain kernel for graphics cards of the pinned GROMACS, see
// gmxo_shim.cpp for the rules. Returns -1 for an exception and -3 for too little room.

#include "gmxpre.h"

#include <algorithm>
#include <vector>

#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdtypes/atominfo.h"
#include "gromacs/mdtypes/locality.h"
#include "gromacs/mdtypes/simulation_workload.h"
#include "gromacs/nbnxm/atomdata.h"
#include "gromacs/nbnxm/gridset.h"
#include "gromacs/nbnxm/kernels_reference/kernel_gpu_ref.h"
#include "gromacs/nbnxm/nbnxm.h"
#include "gromacs/nbnxm/pairlist.h"
#include "gromacs/nbnxm/pairlistparams.h"
#include "gromacs/nbnxm/pairlistset.h"
#include "gromacs/nbnxm/pairsearch.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/utility/listoflists.h"
#include "gromacs/utility/logger.h"

#include "gmxo_constants.h"

namespace
{

//! Sets the number of lists, and one again at the end. The oracle is built without OpenMP, so the
//! loops over them run one after the other, but the grid can be made for one thread only.
struct SearchThreads
{
    explicit SearchThreads(int n) { gmx_omp_nthreads_set(ModuleMultiThread::Nonbonded, n); }
    ~SearchThreads() { gmx_omp_nthreads_set(ModuleMultiThread::Nonbonded, 1); }
};

} // namespace

extern "C"
{

/*! The list of pairs of clusters for graphics cards, and the plain kernel on it.
 *
 *  Exclusions as ranges (n + 1) and elements. threads2: number of threads and of entries that
 *  the list should have at least. caps4: room for places, entries, groups and exclusions;
 *  counts5: their numbers, and that of pairs of clusters.
 *  Output: the atom of each place; entries as bin, shift, start and end; groups as four
 *  clusters and for each half bits and index of exclusions; 32 values per exclusions.
 *
 *  The kernel runs unless energy is negative. types4 and in9 as in
 *  gmxo_interaction_constants, nbfp as in gmxo_nbnxm_kernel_ref, type per atom. Output: forces
 *  of each place, shift forces, and the Coulomb and the Lennard-Jones energy.
 */
int gmxo_super_pairs(int             pbcType,
                     const float*    box9,
                     int             n,
                     const float*    x,
                     const float*    q,
                     const int*      exclRanges,
                     const int*      exclElements,
                     float           radius,
                     const int*      threads2,
                     const int*      caps4,
                     int*            counts5,
                     int*            atomOfPlace,
                     int*            entries4,
                     unsigned*       groups8,
                     unsigned*       excl32,
                     int             energy,
                     const int*      types4,
                     const float*    in9,
                     int             numTypes,
                     const float*    nbfp,
                     const int*      type,
                     float*          f,
                     float*          fshift,
                     float*          energies2)
{
    using namespace gmx;
    try
    {
        gmx_omp_nthreads_set(ModuleMultiThread::Pairsearch, 1);
        const SearchThreads   threads(threads2[0]);
        const NbnxmKernelType kernelType = NbnxmKernelType::Cpu8x8x8_PlainC;
        PairlistParams        params(kernelType, PairlistType::Hierarchical8x8x8, false, radius, false);
        PairSearch            pairSearch(static_cast<PbcType>(pbcType),
                              false,
                              nullptr,
                              nullptr,
                              params.pairlistType,
                              false,
                              false,
                              threads2[0],
                              {});
        nbnxm_atomdata_t      nbat({},
                              MDLogger(),
                              kernelType,
                              gmx::LJCombinationRule::None,
                              gmx::LJCombinationRule::None,
                              ArrayRef<const real>(nbfp, nbfp + 2 * numTypes * numTypes),
                              true,
                              1,
                              1);

        std::vector<RVec>    positions(n);
        std::vector<int32_t> atomInfo(n, sc_atomInfo_HasVdw | sc_atomInfo_HasCharge);
        ListOfLists<int>     exclusions;
        for (int i = 0; i < n; i++)
        {
            positions[i] = { x[3 * i], x[3 * i + 1], x[3 * i + 2] };
            exclusions.pushBack(ArrayRef<const int>(exclElements + exclRanges[i],
                                                    exclElements + exclRanges[i + 1]));
        }
        const rvec* box   = reinterpret_cast<const rvec*>(box9);
        const rvec  lower = { 0, 0, 0 };
        const rvec  upper = { box[XX][XX], box[YY][YY], box[ZZ][ZZ] };
        pairSearch.putOnGrid(
                box, 0, lower, upper, nullptr, { 0, n }, n, -1, atomInfo, positions, nullptr, &nbat);

        PairlistSet         lists(params, {});
        SearchCycleCounting cycles;
        lists.constructPairlists(InteractionLocality::Local,
                                 pairSearch.gridSet(),
                                 pairSearch.work(),
                                 &nbat,
                                 exclusions,
                                 false,
                                 threads2[1],
                                 nullptr,
                                 &cycles);

        const GridSet&          gridSet = pairSearch.gridSet();
        const NbnxmPairlistGpu& list    = *lists.gpuList();
        const int               places  = gridSet.grid(0).atomIndexEnd();
        counts5[0]                      = places;
        counts5[1]                      = static_cast<int>(list.sci.size());
        counts5[2]                      = static_cast<int>(list.cjPacked.size());
        counts5[3]                      = static_cast<int>(list.excl.size());
        counts5[4]                      = list.nci_tot;
        for (int k = 0; k < 4; k++)
        {
            if (counts5[k] > caps4[k])
            {
                return -3;
            }
        }
        const auto atoms = gridSet.atomIndices();
        std::copy_n(atoms.begin(), places, atomOfPlace);
        for (int i = 0; i < counts5[1]; i++)
        {
            const auto& e         = list.sci[i];
            const int   values[4] = { e.sci, e.shift, e.cjPackedBegin, e.cjPackedEnd };
            std::copy(values, values + 4, entries4 + 4 * i);
        }
        for (int j = 0; j < counts5[2]; j++)
        {
            const auto& g   = list.cjPacked.list_[j];
            unsigned*   out = groups8 + 8 * j;
            for (int k = 0; k < 4; k++)
            {
                // Those without a pair are not defined.
                const bool used = ((g.imei[0].imask >> (8 * k)) & 0xffU) != 0;
                out[k]          = used ? static_cast<unsigned>(g.cj[k]) : 0U;
            }
            for (int k = 0; k < 2; k++)
            {
                out[4 + 2 * k] = g.imei[k].imask;
                out[5 + 2 * k] = static_cast<unsigned>(g.imei[k].excl_ind);
            }
        }
        for (int e = 0; e < counts5[3]; e++)
        {
            std::copy_n(list.excl[e].pair, 32, excl32 + 32 * e);
        }
        if (energy < 0)
        {
            return 0;
        }

        const interaction_const_t ic = gmxoInteractionConstants(types4, in9, 0, LongRangeVdW::Geom);
        auto&                     p  = nbat.paramsDeprecated();
        p.type.resize(places);
        for (int i = 0; i < places; i++)
        {
            p.type[i]                         = atoms[i] < 0 ? p.numTypes - 1 : type[atoms[i]];
            nbat.x()[i * nbat.xstride + 3] = atoms[i] < 0 ? 0.0F : q[atoms[i]];
        }
        std::vector<RVec> shifts(c_numShiftVectors);
        calc_shifts(box, shifts);
        StepWorkload work;
        work.computeEnergy = energy != 0;
        std::vector<real> forces(places * nbat.fstride);
        std::fill_n(fshift, DIM * c_numShiftVectors, 0.0F);
        std::fill_n(energies2, 2, 0.0F);
        nbnxm_kernel_gpu_ref(
                &list, &nbat, ic, shifts, work, enbvClearFYes, forces, fshift, energies2, energies2 + 1);
        for (int i = 0; i < places; i++)
        {
            std::copy_n(forces.data() + i * nbat.fstride, 3, f + 3 * i);
        }
        return 0;
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

} // extern "C"
