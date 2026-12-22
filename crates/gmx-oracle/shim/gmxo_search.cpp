// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the search for neighbouring positions and the principal axes of the analysis
// tools. Same rules as gmxo_shim.cpp.

#include "gmxpre.h"

#include <exception>
#include <vector>

#include "gromacs/gmxana/princ.h"
#include "gromacs/math/nrjac.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/selection/nbsearch.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/utility/vectypes.h"

extern "C" {

/*! The pairs of positions within the cut-off, in the order in which they are found: test
 *  and reference position, and the square of the distance. After every `skipEvery`-th pair
 *  the rest of the pairs of its test position is left out, unless it is 0. Returns the number
 *  of pairs, of which at most `cap` are written, or -1 after an exception. */
int gmxo_neighborhood_pairs(float        cutoff,
                            int          pbcType,
                            const float* box9,
                            int          numReference,
                            const float* reference,
                            int          numTest,
                            const float* test,
                            int          skipEvery,
                            int          cap,
                            int*         pairs2,
                            float*       distances2)
{
    try
    {
        const auto toVectors = [](int n, const float* x) {
            std::vector<gmx::RVec> out;
            out.reserve(n);
            for (int i = 0; i < n; i++)
            {
                out.emplace_back(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
            }
            return out;
        };
        const std::vector<gmx::RVec> references = toVectors(numReference, reference);
        const std::vector<gmx::RVec> tests      = toVectors(numTest, test);

        t_pbc pbc;
        set_pbc(&pbc, static_cast<PbcType>(pbcType), reinterpret_cast<const rvec*>(box9));
        gmx::AnalysisNeighborhood neighborhood;
        neighborhood.setCutoff(cutoff);
        gmx::AnalysisNeighborhoodPositions  referencePositions(references);
        gmx::AnalysisNeighborhoodPositions  testPositions(tests);
        gmx::AnalysisNeighborhoodSearch     search = neighborhood.initSearch(&pbc, referencePositions);
        gmx::AnalysisNeighborhoodPairSearch pairSearch = search.startPairSearch(testPositions);
        gmx::AnalysisNeighborhoodPair       pair;
        int                                 n = 0;
        while (pairSearch.findNextPair(&pair))
        {
            if (n < cap)
            {
                pairs2[2 * n]     = pair.testIndex();
                pairs2[2 * n + 1] = pair.refIndex();
                distances2[n]     = pair.distance2();
            }
            n++;
            if (skipEvery > 0 && n % skipEvery == 0)
            {
                pairSearch.skipRemainingPairsForTestPosition();
            }
        }
        return n;
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

/*! The eigenvalues and eigenvectors of a symmetric matrix of size 3 with finite elements. */
void gmxo_jacobi(double* a9, double* values3, double* vectors9)
{
    double* a[3];
    double* v[3];
    for (int i = 0; i < 3; i++)
    {
        a[i] = a9 + 3 * i;
        v[i] = vectors9 + 3 * i;
    }
    int rotations = 0;
    jacobi(a, 3, values3, v, &rotations);
}

/*! The principal axes of `n` atoms with finite masses and positions. */
void gmxo_principal_axes(int n, const float* masses, float* x, float* axes9)
{
    std::vector<int>    index(n);
    std::vector<t_atom> atoms(n);
    for (int i = 0; i < n; i++)
    {
        index[i]   = i;
        atoms[i].m = masses[i];
    }
    rvec moments;
    principal_comp(n,
                   index.data(),
                   atoms.data(),
                   reinterpret_cast<rvec*>(x),
                   reinterpret_cast<rvec*>(axes9),
                   moments);
}

} // extern "C"
