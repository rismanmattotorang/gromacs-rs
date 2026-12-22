// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the pair search with clusters of the pinned GROMACS, see gmxo_shim.cpp for the
// rules. Returns -1 for an exception and -4 when the kernel is not part of the build.

#include "gmxpre.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdtypes/atominfo.h"
#include "gromacs/mdtypes/locality.h"
#include "gromacs/nbnxm/atomdata.h"
#include "gromacs/nbnxm/gridset.h"
#include "gromacs/nbnxm/nbnxm_simd.h"
#include "gromacs/nbnxm/pairlist.h"
#include "gromacs/nbnxm/pairlistparams.h"
#include "gromacs/nbnxm/pairlistset.h"
#include "gromacs/nbnxm/pairsearch.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/utility/listoflists.h"
#include "gromacs/utility/logger.h"

extern "C"
{

/*! The clusters and the list of pairs of clusters of one domain.
 *
 *  kernel: 0 plain C with 4x4 clusters, 1 SIMD 4xN, 2 SIMD 2xNN.
 *  flags: bit 0 Lennard-Jones, bit 1 charge. Exclusions as ranges (n + 1) and elements.
 *  With radiusInner > 0 the result is what dynamic pruning leaves of the list at xMoved.
 *  caps3: room for places, i-entries and j-entries.
 *  counts4: places, i-entries, j-entries, atoms of a j-cluster.
 *  Output: the atom of each place, the box of each cluster of 4 (6 values), i-entries as
 *  cluster, shift with flags, start and end, and j-entries as cluster and bits.
 */
int gmxo_cluster_pairs(int          kernel,
                       int          pbcType,
                       const float* box9,
                       int          n,
                       const float* x,
                       const int*   flags,
                       const int*   exclRanges,
                       const int*   exclElements,
                       float        radius,
                       float        radiusInner,
                       const float* xMoved,
                       const int*   caps3,
                       int*         counts4,
                       int*         atomOfPlace,
                       float*       boxes6,
                       int*         i4,
                       unsigned*    j2)
{
    using namespace gmx;
    if ((kernel == 1 && !sc_haveNbnxmSimd4xmKernels) || (kernel == 2 && !sc_haveNbnxmSimd2xmmKernels))
    {
        return -4;
    }
    try
    {
        gmx_omp_nthreads_set(ModuleMultiThread::Pairsearch, 1);
        gmx_omp_nthreads_set(ModuleMultiThread::Nonbonded, 1);
        const NbnxmKernelType kernelType = kernel == 0   ? NbnxmKernelType::Cpu4x4_PlainC
                                           : kernel == 1 ? NbnxmKernelType::Cpu4xN_Simd_4xN
                                                         : NbnxmKernelType::Cpu4xN_Simd_2xNN;
        PairlistParams        params(kernelType, {}, false, radius, false);
        params.useDynamicPruning = radiusInner > 0;
        params.rlistInner        = radiusInner;
        PairSearch            pairSearch(
                static_cast<PbcType>(pbcType), false, nullptr, nullptr, params.pairlistType, false, false, 1, {});
        const std::vector<real> nbfp(2, 0.0F);
        nbnxm_atomdata_t        nbat(
                {}, MDLogger(), kernelType, LJCombinationRule::None, LJCombinationRule::None, nbfp, true, 1, 1);

        std::vector<RVec>    positions(n);
        std::vector<int32_t> atomInfo(n);
        ListOfLists<int>     exclusions;
        for (int i = 0; i < n; i++)
        {
            positions[i] = { x[3 * i], x[3 * i + 1], x[3 * i + 2] };
            atomInfo[i]  = ((flags[i] & 1) ? sc_atomInfo_HasVdw : 0)
                          | ((flags[i] & 2) ? sc_atomInfo_HasCharge : 0);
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
                                 0,
                                 nullptr,
                                 &cycles);

        if (radiusInner > 0)
        {
            for (int i = 0; i < n; i++)
            {
                positions[i] = { xMoved[3 * i], xMoved[3 * i + 1], xMoved[3 * i + 2] };
            }
            nbnxm_atomdata_copy_x_to_nbat_x(
                    pairSearch.gridSet(), AtomLocality::Local, as_rvec_array(positions.data()), &nbat);
            std::vector<RVec> shifts(c_numShiftVectors);
            calc_shifts(box, shifts);
            lists.dispatchPruneKernel(&nbat, shifts);
        }

        const GridSet&          gridSet = pairSearch.gridSet();
        const Grid&             grid    = gridSet.grid(0);
        const NbnxmPairlistCpu& list    = lists.cpuLists()[0];
        const int               places  = grid.atomIndexEnd();
        counts4[0]                      = places;
        counts4[1]                      = static_cast<int>(list.ci.size());
        counts4[2]                      = static_cast<int>(list.cj.size());
        counts4[3]                      = list.na_cj;
        if (places > caps3[0] || counts4[1] > caps3[1] || counts4[2] > caps3[2])
        {
            return -3;
        }
        std::copy_n(gridSet.atomIndices().begin(), places, atomOfPlace);
        const auto boxes = grid.iBoundingBoxes();
        for (int c = 0; c < places / 4; c++)
        {
            const auto& b = boxes[c];
            const float values[6] = { b.lower.x, b.lower.y, b.lower.z, b.upper.x, b.upper.y, b.upper.z };
            std::copy(values, values + 6, boxes6 + 6 * c);
        }
        for (int i = 0; i < counts4[1]; i++)
        {
            const auto& e         = list.ci[i];
            const int   values[4] = { e.ci, e.shift, e.cj_ind_start, e.cj_ind_end };
            std::copy(values, values + 4, i4 + 4 * i);
        }
        for (int j = 0; j < counts4[2]; j++)
        {
            j2[2 * j]     = static_cast<unsigned>(list.cj.cj(j));
            j2[2 * j + 1] = list.cj.excl(j);
        }
        return 0;
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

} // extern "C"
