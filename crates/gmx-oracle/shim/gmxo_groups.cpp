// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the update groups (mdlib/updategroups.cpp) of the pinned GROMACS for the
// system of a run input file. Same rules as gmxo_shim.cpp.

#include <cstdio>
#include <cstring>

#include <exception>
#include <filesystem>
#include <string>
#include <variant>
#include <vector>

#include "gromacs/domdec/computemultibodycutoffs.h"
#include "gromacs/domdec/options.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/calc_verletbuf.h"
#include "gromacs/mdlib/constraintrange.h"
#include "gromacs/mdlib/updategroups.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/block.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/loggerbuilder.h"
#include "gromacs/utility/stringstream.h"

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

    //! The groups of each molecule type as numbers of atoms, `counts[t]` of them for type t,
    //! and the largest radius for each of the temperatures. Returns the number of molecule
    //! types, 0 with the reason if groups cannot be used, or negative: -1 for an exception,
    //! -2 if the arrays are too small.
    int gmxo_update_groups(const char*  tpr,
                           int          maxTypes,
                           int*         counts,
                           int          maxGroups,
                           int*         sizes,
                           int          numTemperatures,
                           const float* temperatures,
                           float*       radii,
                           int*         constraintsOrVsites,
                           float*       maxReference,
                           int          reasonSize,
                           char*        reason)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            *constraintsOrVsites = gmx::systemHasConstraintsOrVsites(mtop) ? 1 : 0;
            *maxReference        = maxReferenceTemperature(ir);
            auto result          = gmx::makeUpdateGroupingsPerMoleculeType(mtop);
            if (std::holds_alternative<std::string>(result))
            {
                std::snprintf(reason, reasonSize, "%s", std::get<std::string>(result).c_str());
                return 0;
            }
            const auto& groupings = std::get<std::vector<gmx::RangePartitioning>>(result);
            if (static_cast<int>(groupings.size()) > maxTypes)
            {
                return -2;
            }
            int numGroups = 0;
            for (size_t t = 0; t < groupings.size(); t++)
            {
                counts[t] = groupings[t].numBlocks();
                for (int g = 0; g < groupings[t].numBlocks(); g++)
                {
                    if (numGroups >= maxGroups)
                    {
                        return -2;
                    }
                    sizes[numGroups++] = groupings[t].block(g).size();
                }
            }
            for (int i = 0; i < numTemperatures; i++)
            {
                radii[i] = gmx::computeMaxUpdateGroupRadius(mtop, groupings, temperatures[i]);
            }
            return static_cast<int>(groupings.size());
        }
        catch (const FatalError&)
        {
            return -1;
        }
        catch (const std::exception&)
        {
            return -1;
        }
    }

    //! The smallest cell for the displacement of atoms, or of update groups with
    //! `useGroups` (`minCellSizeForAtomDisplacement`). Returns 0, 1 if the system cannot
    //! have update groups although they are asked for, or -1 for an exception.
    int gmxo_min_cell_displacement(const char* tpr, int useGroups, float chance, int perAtom, float* cell)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            std::vector<gmx::RangePartitioning> groupings;
            if (useGroups != 0)
            {
                auto result = gmx::makeUpdateGroupingsPerMoleculeType(mtop);
                if (std::holds_alternative<std::string>(result))
                {
                    return 1;
                }
                groupings = std::get<std::vector<gmx::RangePartitioning>>(result);
            }
            *cell = minCellSizeForAtomDisplacement(
                    mtop, ir, groupings, chance, perAtom != 0 ? ChanceTarget::Atom : ChanceTarget::System);
            return 0;
        }
        catch (const FatalError&)
        {
            return -1;
        }
        catch (const std::exception&)
        {
            return -1;
        }
    }

    //! The range of the constraints for P-LINCS (`constr_r_max`). Returns 0, or -1 for an
    //! exception.
    int gmxo_constraint_range(const char* tpr, float* range)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            *range = gmx::constr_r_max(gmx::MDLogger(), &mtop, &ir);
            return 0;
        }
        catch (const FatalError&)
        {
            return -1;
        }
        catch (const std::exception&)
        {
            return -1;
        }
    }

    //! The longest distances in bonded interactions of two and of more atoms at the start
    //! (`dd_bonded_cg_distance`), and what the log says. Returns 0, or -1 for an exception.
    int gmxo_bonded_distances(const char* tpr,
                              int         checkAll,
                              float*      twoBody,
                              float*      multiBody,
                              int         textSize,
                              char*       text)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            real r2b = 0;
            real rmb = 0;
            gmx::StringOutputStream log;
            gmx::LoggerBuilder      builder;
            builder.addTargetStream(gmx::MDLogger::LogLevel::Info, &log);
            const gmx::LoggerOwner owner = builder.build();
            dd_bonded_cg_distance(owner.logger(),
                                  mtop,
                                  ir,
                                  state.x,
                                  state.box,
                                  checkAll != 0 ? gmx::DDBondedChecking::All
                                                : gmx::DDBondedChecking::ExcludeZeroLimit,
                                  &r2b,
                                  &rmb);
            *twoBody   = r2b;
            *multiBody = rmb;
            std::snprintf(text, textSize, "%s", log.toString().c_str());
            return 0;
        }
        catch (const FatalError&)
        {
            return -1;
        }
        catch (const std::exception&)
        {
            return -1;
        }
    }

} // extern "C"
