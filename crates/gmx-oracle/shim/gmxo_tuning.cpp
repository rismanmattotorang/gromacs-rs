// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over increaseNstlist (pairlist_tuning.cpp) of the pinned GROMACS, called as
// prepare_verlet_scheme of runner.cpp does. Same rules as gmxo_shim.cpp.

#include <cstdio>
#include <cstring>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <string>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/mpicomm.h"

#include "gromacs/nbnxm/nbnxm_geometry.h"
#include "gromacs/nbnxm/pairlist_tuning.h"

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

} // namespace

extern "C"
{

    struct gmxo_tuning
    {
        // Settings that replace those of the file; the last is the interval of the user or 0.
        int   nstlist, integrator, etc, efep, wanted;
        float tolerance, pressureTolerance, rlist, boxFactor;
        // Results: the density, the cut-off before and after, and the volume of 1/density 1.
        float density, rlistFirst, rlistLast, increase;
        int   nstlistLast, clusterI, clusterJ, error;
        char  log[512];
    };

    //! Runs all cases with one file. Returns 0, or negative on an exception elsewhere.
    int gmxo_tune_pair_list(const char* tpr, int numCases, gmxo_tuning* cases)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec file;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &file, &state, &mtop);
            const gmx::MpiComm comm{ gmx::MpiComm::SingleRank{} };
            for (gmxo_tuning* c = cases; c < cases + numCases; c++)
            {
                t_inputrec& ir                 = file;
                ir.nstlist                     = c->nstlist;
                ir.eI                          = static_cast<IntegrationAlgorithm>(c->integrator);
                ir.etc                         = static_cast<TemperatureCoupling>(c->etc);
                ir.efep                        = static_cast<FreeEnergyPerturbationType>(c->efep);
                ir.verletbuf_tol               = c->tolerance;
                ir.verletBufferPressureTolerance = c->pressureTolerance;
                ir.rlist                       = c->rlist;
                matrix box;
                for (int i = 0; i < 9; i++)
                {
                    box[i / 3][i % 3] = c->boxFactor * state.box[i / 3][i % 3];
                }
                c->error  = 0;
                c->log[0] = 0;
                c->density = computeEffectiveAtomDensity(
                        state.x, box, std::max(ir.rcoulomb, ir.rvdw), MPI_COMM_NULL);
                const VerletbufListSetup setup =
                        verletbufGetSafeListSetup(ListSetupType::CpuSimdWhenSupported);
                c->clusterI = setup.cluster_size_i;
                c->clusterJ = setup.cluster_size_j;
                c->increase = gmx::nbnxmPairlistVolumeRadiusIncrease(false, 1.0F);
                if (ir.verletbuf_tol > 0 && !(EI_MD(ir.eI) && ir.etc == TemperatureCoupling::No))
                {
                    ir.rlist = calcVerletBufferSize(mtop,
                                                    c->density,
                                                    ir,
                                                    ir.verletBufferPressureTolerance,
                                                    ir.nstlist,
                                                    ir.nstlist - 1,
                                                    -1,
                                                    setup);
                }
                c->rlistFirst = ir.rlist;
                FILE* log     = std::tmpfile();
                if (log == nullptr)
                {
                    return -3;
                }
                try
                {
                    gmx::increaseNstlist(log, comm, &ir, c->wanted, &mtop, box, c->density, false);
                }
                catch (const FatalError&)
                {
                    c->error = 1;
                }
                std::rewind(log);
                c->log[std::fread(c->log, 1, sizeof(c->log) - 1, log)] = 0;
                std::fclose(log);
                c->rlistLast   = ir.rlist;
                c->nstlistLast = ir.nstlist;
            }
            return 0;
        }
        catch (const FatalError&)
        {
            return -4;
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
