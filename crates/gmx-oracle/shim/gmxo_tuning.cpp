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
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/loggerbuilder.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/stringstream.h"

#include "gromacs/nbnxm/nbnxm_geometry.h"
#include "gromacs/nbnxm/nbnxm_simd.h"
#include "gromacs/nbnxm/pairlist_tuning.h"
#include "gromacs/nbnxm/pairlistparams.h"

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
        int   nstlist, integrator, etc, efep, wanted, gpu;
        float tolerance, pressureTolerance, rlist, boxFactor;
        // Constant temperature of the ensemble, or negative for none.
        float ensembleTemperature;
        // Results: the density, the cut-off before and after, and the volume of 1/density 1.
        float density, rlistFirst, rlistLast, increase;
        int   nstlistLast, clusterI, clusterJ, error;
        char  log[512];
        // The list with the kernel for 4x4 (or for a GPU) and for 4x8 clusters: steps between prunings or -1,
        // radius of the inner list, clusters, text.
        int   nstlistPrune[2];
        float rlistInner[2];
        int   sizeJ[2];
        char  setup[2][1024];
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
                ir.ensembleTemperature         = c->ensembleTemperature;
                ir.ensembleTemperatureSetting  = c->ensembleTemperature < 0
                                                         ? EnsembleTemperatureSetting::NotAvailable
                                                         : EnsembleTemperatureSetting::Constant;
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
                        verletbufGetSafeListSetup(
                                c->gpu ? ListSetupType::Gpu : ListSetupType::CpuSimdWhenSupported);
                c->clusterI = setup.cluster_size_i;
                c->clusterJ = setup.cluster_size_j;
                c->increase = gmx::nbnxmPairlistVolumeRadiusIncrease(c->gpu != 0, 1.0F);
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
                    gmx::increaseNstlist(log, comm, &ir, c->wanted, &mtop, box, c->density, c->gpu != 0);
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
                for (int k = 0; k < 2; k++)
                {
                    c->setup[k][0] = 0;
                    c->sizeJ[k]    = 0;
                    if (c->error != 0 || ir.nstlist < 1 || (c->gpu != 0 && k == 1))
                    {
                        continue;
                    }
                    // The kernel for SIMD whose j-clusters are those of the build's increase of
                    // the radius: 4xN where the build has it (AVX2: 8), else 2xNN (AVX-512: 8).
                    const gmx::NbnxmKernelType kernel =
                            c->gpu != 0 ? gmx::NbnxmKernelType::Gpu8x8x8
                            : k == 0 ? gmx::NbnxmKernelType::Cpu4x4_PlainC
                                   : (sc_haveNbnxmSimd4xmKernels ? gmx::NbnxmKernelType::Cpu4xN_Simd_4xN
                                                                 : gmx::NbnxmKernelType::Cpu4xN_Simd_2xNN);
                    if (k == 1 && !sc_haveNbnxmSimd2xmmKernels && !sc_haveNbnxmSimd4xmKernels)
                    {
                        continue;
                    }
                    gmx::PairlistParams params(
                            kernel, gmx::PairlistType::Hierarchical8x8x8, false, ir.rlist, false);
                    interaction_const_t ic;
                    ic.coulomb.cutoff = ir.rcoulomb;
                    ic.vdw.cutoff     = ir.rvdw;
                    gmx::StringOutputStream stream;
                    {
                        gmx::LoggerBuilder builder;
                        builder.addTargetStream(gmx::MDLogger::LogLevel::Info, &stream);
                        gmx::LoggerOwner owner(builder.build());
                        gmx::setupDynamicPairlistPruning(
                                owner.logger(), ir, mtop, c->density, ic, false, &params);
                        gmx::printNbnxmPressureError(owner.logger(), ir, mtop, c->density, params);
                    }
                    c->nstlistPrune[k] = params.useDynamicPruning ? params.nstlistPrune : -1;
                    c->rlistInner[k]   = params.rlistInner;
                    c->sizeJ[k]        = gmx::JClusterSizePerListType[params.pairlistType];
                    std::strncpy(c->setup[k], stream.toString().c_str(), sizeof(c->setup[k]) - 1);
                    c->setup[k][sizeof(c->setup[k]) - 1] = 0;
                }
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
