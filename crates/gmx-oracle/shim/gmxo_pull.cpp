// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the pull code (pull.cpp, pullutil.cpp) of the pinned GROMACS, for the pull
// parameters of a run input. Same rules as gmxo_shim.cpp.

#include <cstdio>
#include <cstring>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "gromacs/domdec/localatomsetmanager.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/pull_params.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/pulling/pull.h"
#include "gromacs/pulling/pull_internal.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/mpicomm.h"

namespace
{

struct FatalError
{
};

[[noreturn]] void throwFatal(const char* /*title*/,
                             const std::string& /*msg*/,
                             const std::filesystem::path& /*file*/,
                             int /*line*/)
{
    throw FatalError{};
}

double* put(double* out, const gmx::DVec& v)
{
    return std::copy_n(v.as_vec(), 3, out);
}

} // namespace

extern "C"
{

    /*! init_pull of a run input and one step. Does pull_potential and pull_apply_forces, or
     *  pull_constraint if constrain is set, twice if it is two.
     *
     *  atoms: x3, new_x3 and v3 (changed by constraints), f3 (added to). results: energy,
     *  dV/dlambda and nine for the virial. coordinates: 15 per coordinate. groups: 9 per group.
     *  previous: 3 per group, the centres before, used if use_previous is 1; if it is 2 they
     *  are found with the reference atoms. margins: for each group that
     *  a centre is needed of, and both margins. Returns 1
     *  for a fatal error.
     */
    int gmxo_pull(const char*  tpr,
                  int          constrain,
                  int          use_previous,
                  double       t,
                  float        lambda,
                  float        mass_lambda,
                  const float* box9,
                  const float* masses,
                  const float* x3,
                  float*       new_x3,
                  float*       v3,
                  float*       f3,
                  const float* margins2,
                  float*       results,
                  double*      coordinates,
                  double*      groups,
                  const double* previous,
                  int*         margins,
                  char*        log,
                  int          log_size)
    {
        gmx_set_error_handler(throwFatal);
        FILE* file = std::tmpfile();
        if (file == nullptr)
        {
            return -1;
        }
        int rc = 0;
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            const int                n = mtop.natoms;
            const gmx::MpiComm       comm{ gmx::MpiComm::SingleRank{} };
            gmx::LocalAtomSetManager atomSets;
            std::unique_ptr<pull_t>  pull(init_pull(
                    file, ir.pull.get(), &ir, mtop, comm, nullptr, &atomSets, mass_lambda));
            matrix box;
            std::memcpy(box, box9, sizeof(box));
            t_pbc pbc;
            set_pbc(&pbc, ir.pbcType, box);
            const auto mass = gmx::constArrayRefFromArray(masses, n);
            const auto rvec3 = [&](float* p) {
                return gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(p), n);
            };
            const auto x = gmx::constArrayRefFromArray(reinterpret_cast<const gmx::RVec*>(x3), n);
            if (use_previous == 1)
            {
                std::vector<gmx::DVec> centres;
                for (int g = 0; g < ir.pull->ngroup; g++)
                {
                    centres.emplace_back(previous[3 * g], previous[3 * g + 1], previous[3 * g + 2]);
                }
                setPrevStepPullCom(pull.get(), centres);
            }
            else if (use_previous == 2)
            {
                initPullComFromPrevStep(comm, pull.get(), mass, pbc, x);
            }
            matrix virial = { { 0 } };
            if (constrain != 0)
            {
                clear_pull_forces(pull.get());
                for (int i = 0; i < constrain; i++)
                {
                    pull_constraint(pull.get(), mass, pbc, comm, ir.delta_t, t,
                                    gmx::arrayRefFromArray(const_cast<gmx::RVec*>(x.data()), n),
                                    rvec3(new_x3), rvec3(v3), virial);
                }
            }
            else
            {
                results[0] = pull_potential(pull.get(), mass, pbc, comm, t, lambda, x, &results[1]);
                gmx::ForceWithVirial force(rvec3(f3), true);
                pull_apply_forces(pull.get(), mass, comm, &force);
                std::memcpy(virial, force.getVirial(), sizeof(virial));
            }
            std::memcpy(results + 2, virial, sizeof(virial));
            for (const pull_coord_work_t& c : pull->coord)
            {
                *coordinates++ = c.spatialData.value;
                *coordinates++ = c.value_ref;
                *coordinates++ = c.scalarForce;
                coordinates    = put(coordinates, c.spatialData.dr01);
                coordinates    = put(coordinates, c.spatialData.dr23);
                coordinates    = put(coordinates, c.spatialData.dr45);
                coordinates    = put(coordinates,
                                  c.params_.eGeom == PullGroupGeometry::Cylinder ? c.dynamicGroup0->x
                                                                                    : gmx::DVec{ 0, 0, 0 });
            }
            for (int g = 0; g < ir.pull->ngroup; g++)
            {
                const pull_group_work_t& group = pull->group[g];
                groups                         = put(put(groups, group.x), group.xp);
                *groups++                      = group.mwscale;
                *groups++                      = group.wscale;
                *groups++                      = group.invtm;
                for (int i = 0; i < 2; i++)
                {
                    // The place of other groups may never have been set.
                    *margins++ = !group.needToCalcCom
                                                 || pullCheckPbcWithinGroup(*pull, x, pbc, g, margins2[i])
                                         ? 1
                                         : 0;
                }
            }
            const long size = std::min<long>(std::ftell(file), log_size - 1);
            std::rewind(file);
            log[std::fread(log, 1, size, file)] = '\0';
        }
        catch (const FatalError&)
        {
            rc = 1;
        }
        catch (const std::exception&)
        {
            rc = -1;
        }
        std::fclose(file);
        return rc;
    }
}
