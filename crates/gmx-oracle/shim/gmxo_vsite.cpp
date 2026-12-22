// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the virtual sites of the pinned GROMACS. Same rules as gmxo_shim.cpp.

#include "gmxpre.h"

#include <cstring>

#include <memory>
#include <vector>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/vsite.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/block.h"
#include "gromacs/topology/idef.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/arrayref.h"

namespace
{

//! One molecule type with virtual sites. sizes10: entries of each of the ten lists, which
//! follow each other in iatoms. params4: a, b, c, n of each type; n > 0 marks vsiten.
void fillTopology(gmx_mtop_t* mtop, const int* sizes10, const int* iatoms, int ntypes, const float* params4, int natoms, int nmol)
{
    mtop->ffparams.iparams.resize(ntypes);
    mtop->ffparams.functype.resize(ntypes, InteractionFunction::VirtualSite3);
    for (int i = 0; i < ntypes; i++)
    {
        const float* p = params4 + 4 * i;
        if (p[3] > 0)
        {
            mtop->ffparams.iparams[i].vsiten.n = static_cast<int>(p[3]);
            mtop->ffparams.iparams[i].vsiten.a = p[0];
        }
        else
        {
            mtop->ffparams.iparams[i].vsite.a = p[0];
            mtop->ffparams.iparams[i].vsite.b = p[1];
            mtop->ffparams.iparams[i].vsite.c = p[2];
        }
    }
    mtop->moltype.resize(1);
    mtop->moltype[0].atoms.nr = natoms;
    for (size_t k = 0; k < gmx::vSiteFunctionTypes.size(); k++)
    {
        mtop->moltype[0].ilist[gmx::vSiteFunctionTypes[k]].iatoms.assign(iatoms, iatoms + sizes10[k]);
        iatoms += sizes10[k];
    }
    mtop->molblock.resize(1);
    mtop->molblock[0].type = 0;
    mtop->molblock[0].nmol = nmol;
    mtop->natoms           = natoms * nmol;
}

template<typename F>
int guarded(F&& body)
{
    try
    {
        return body();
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

} // namespace

extern "C" {

/*! Constructs and spreads. operation: 0 positions, 1 velocities, 2 both, 3 spread forces.
 *  pbcType: PbcType, of which No means no periodic treatment. virial: VirialHandling.
 *  v, f, fshift (45 vectors) and vir9 may be null where they are not used.
 */
int gmxo_vsite(int operation, const int* sizes10, const int* iatoms, int ntypes, const float* params4, int natoms,
               int pbcType, const float* box9, float* x, float* v, float* f, int virial, float* fshift, float* vir9)
{
    return guarded(
            [&]
            {
                gmx_mtop_t mtop;
                fillTopology(&mtop, sizes10, iatoms, ntypes, params4, natoms, 1);
                gmx_omp_nthreads_set(ModuleMultiThread::VirtualSite, 1);
                const auto handler = gmx::makeVirtualSitesHandler(mtop, nullptr, static_cast<PbcType>(pbcType), {});
                if (!handler)
                {
                    return -3;
                }
                const std::vector<ParticleType> ptype(natoms, ParticleType::Atom);
                handler->setVirtualSites(mtop.moltype[0].ilist, natoms, natoms, ptype);
                matrix box;
                std::memcpy(box, box9, sizeof(box));
                const auto rvecs = [&](float* p, int n)
                {
                    return p ? gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(p), n) : gmx::ArrayRef<gmx::RVec>();
                };
                if (operation < 3)
                {
                    handler->construct(rvecs(x, natoms), rvecs(v, natoms), box,
                                       static_cast<gmx::VSiteOperation>(operation));
                    return 0;
                }
                matrix vir = { { 0 } };
                if (vir9)
                {
                    std::memcpy(vir, vir9, sizeof(vir));
                }
                t_nrnb nrnb;
                handler->spreadForces(rvecs(x, natoms), rvecs(f, natoms),
                                      static_cast<gmx::VirtualSitesHandler::VirialHandling>(virial),
                                      rvecs(fshift, gmx::c_numShiftVectors), vir, &nrnb, box, nullptr);
                if (vir9)
                {
                    std::memcpy(vir9, vir, sizeof(vir));
                }
                return 0;
            });
}

/*! Counts of a topology with nmol molecules. groupSizes: atoms of each update group, or
 *  ngroups = 0 for none. out3: hierarchy accepted, non-linear sites, sites across groups.
 */
int gmxo_vsite_counts(const int* sizes10, const int* iatoms, int ntypes, const float* params4, int natoms, int nmol,
                      int ngroups, const int* groupSizes, int* out3)
{
    return guarded(
            [&]
            {
                gmx_mtop_t mtop;
                fillTopology(&mtop, sizes10, iatoms, ntypes, params4, natoms, nmol);
                std::vector<gmx::RangePartitioning> groups;
                if (ngroups > 0)
                {
                    groups.resize(1);
                    for (int g = 0; g < ngroups; g++)
                    {
                        groups[0].appendBlock(groupSizes[g]);
                    }
                }
                out3[0] = gmx::checkVsiteHierarchy(mtop).has_value() ? 0 : 1;
                out3[1] = gmx::countNonlinearVsites(mtop);
                out3[2] = gmx::countInterUpdategroupVsites(mtop, groups);
                return 0;
            });
}

} // extern "C"
