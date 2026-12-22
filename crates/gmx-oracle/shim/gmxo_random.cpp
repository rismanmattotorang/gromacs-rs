// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the ways to use the random engine and the distributions of the pinned GROMACS
// that gmxo_shim.cpp does not have. Same rules as there.

#include <cstdint>
#include <exception>

#include "gromacs/random/gammadistribution.h"
#include "gromacs/random/normaldistribution.h"
#include "gromacs/random/tabulatednormaldistribution.h"
#include "gromacs/random/threefry.h"
#include "gromacs/random/uniformintdistribution.h"
#include "gromacs/random/uniformrealdistribution.h"
#include "gromacs/utility/exceptions.h"

namespace
{

template<typename Engine>
void operate(int numOps, const uint64_t* ops, uint64_t* values, int* failed)
{
    Engine rng(0, 0);
    for (int i = 0; i < numOps; i++)
    {
        const uint64_t a = ops[3 * i + 1], b = ops[3 * i + 2];
        values[i] = 0;
        failed[i] = 0;
        try
        {
            switch (ops[3 * i])
            {
                case 0: values[i] = rng(); break;
                case 1: rng.restart(a, b); break;
                case 2: rng.discard(a); break;
                default: rng.seed(a, b); break;
            }
        }
        catch (const std::exception&)
        {
            failed[i] = 1;
        }
    }
}

//! Draws until n values are there or the engine has no more.
template<typename Dist, typename Engine>
int draw(Dist&& dist, Engine& rng, uint64_t c0, uint64_t c1, int resetEach, int n, double* out)
{
    int i = 0;
    try
    {
        rng.restart(c0, c1);
        for (; i < n; i++)
        {
            if (resetEach > 0 && i % resetEach == resetEach - 1)
            {
                dist.reset();
            }
            out[i] = static_cast<double>(dist(rng));
        }
    }
    catch (const std::exception&)
    {
    }
    return i;
}

template<typename Engine>
int drawFrom(int kind, double p, double q, const uint64_t* key, const uint64_t* ctr, int resetEach, int n, double* out)
{
    Engine      rng(key[0], key[1]);
    const float pf = static_cast<float>(p), qf = static_cast<float>(q);
    const auto  go = [&](auto&& dist) { return draw(dist, rng, ctr[0], ctr[1], resetEach, n, out); };
    switch (kind)
    {
        case 0: return go(gmx::UniformRealDistribution<float>(pf, qf));
        case 1: return go(gmx::UniformRealDistribution<double>(p, q));
        case 2: return go(gmx::NormalDistribution<float>(pf, qf));
        case 3: return go(gmx::NormalDistribution<double>(p, q));
        case 4: return go(gmx::GammaDistribution<float>(pf, qf));
        case 5: return go(gmx::TabulatedNormalDistribution<float>(pf, qf));
        case 6: return go(gmx::UniformIntDistribution<int32_t>(static_cast<int32_t>(p), static_cast<int32_t>(q)));
        default: return -1;
    }
}

} // namespace

extern "C" {

/*! Uses one engine: ops has three numbers for each step, 0 for a value, 1 restart(a, b),
 *  2 discard(a), 3 seed(a, b). engine: 0 ThreeFry2x64<2>, 1 <8>, 2 <64>, 3 Fast<64>, 4 <0>.
 */
void gmxo_random_ops(int engine, int numOps, const uint64_t* ops, uint64_t* values, int* failed)
{
    switch (engine)
    {
        case 0: return operate<gmx::ThreeFry2x64<2>>(numOps, ops, values, failed);
        case 1: return operate<gmx::ThreeFry2x64<8>>(numOps, ops, values, failed);
        case 2: return operate<gmx::ThreeFry2x64<64>>(numOps, ops, values, failed);
        case 3: return operate<gmx::ThreeFry2x64Fast<64>>(numOps, ops, values, failed);
        default: return operate<gmx::ThreeFry2x64<0>>(numOps, ops, values, failed);
    }
}

/*! Values of a distribution on an engine as above that starts at a counter; the distribution
 *  is reset before each resetEach-th value. Returns how many there were before the engine
 *  had no more.
 */
int gmxo_random_draw(int engine, int kind, double p, double q, const uint64_t* key, const uint64_t* ctr, int resetEach, int n, double* out)
{
    switch (engine)
    {
        case 0: return drawFrom<gmx::ThreeFry2x64<2>>(kind, p, q, key, ctr, resetEach, n, out);
        case 1: return drawFrom<gmx::ThreeFry2x64<8>>(kind, p, q, key, ctr, resetEach, n, out);
        case 2: return drawFrom<gmx::ThreeFry2x64<64>>(kind, p, q, key, ctr, resetEach, n, out);
        case 3: return drawFrom<gmx::ThreeFry2x64Fast<64>>(kind, p, q, key, ctr, resetEach, n, out);
        default: return drawFrom<gmx::ThreeFry2x64<0>>(kind, p, q, key, ctr, resetEach, n, out);
    }
}

} // extern "C"
