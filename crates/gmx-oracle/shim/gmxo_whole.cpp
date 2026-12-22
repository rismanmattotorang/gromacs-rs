// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over do_pbc_first_mtop (pbc.cpp, mshift.cpp) of the pinned GROMACS.
// Same rules as gmxo_shim.cpp.

#include <cstring>

#include <exception>
#include <vector>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/pbcutil/rmpbc.h"
#include "gromacs/topology/mtop_util.h"
#include "gromacs/topology/topology.h"
#include "gromacs/trajectory/trajectoryframe.h"
#include "gromacs/utility/fatalerror.h"

namespace
{

struct FatalError
{
    std::string message;
};

[[noreturn]] void throwFatal(const char* /*title*/,
                             const std::string& msg,
                             const std::filesystem::path& /*file*/,
                             int /*line*/)
{
    throw FatalError{ msg };
}

//! Space for the message of a fatal error.
constexpr int c_messageSize = 1024;

void keepMessage(const FatalError& error, char* message)
{
    std::snprintf(message, c_messageSize, "%s", error.message.c_str());
}

} // namespace

extern "C"
{

    /*! do_pbc_first_mtop for the topology of a run input file. box and deform: 9
     * values; x and v 3*natoms, changed in place. Negative on an exception or
     * another number of atoms; 1 on gmx_fatal, whose message is stored (1024
     * bytes).
     */
    int gmxo_do_pbc_mtop(const char*  tpr,
                         int          natoms,
                         int          pbcType,
                         const float* box,
                         const float* deform,
                         float*       x,
                         float*       v,
                         char*        message)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            if (mtop.natoms != natoms)
            {
                return -3;
            }
            matrix b, d;
            std::memcpy(b, box, sizeof(b));
            std::vector<gmx::RVec> xx(natoms), vv(natoms);
            std::memcpy(xx.data(), x, natoms * sizeof(gmx::RVec));
            std::memcpy(vv.data(), v, natoms * sizeof(gmx::RVec));
            const bool correct = deform != nullptr;
            if (correct)
            {
                std::memcpy(d, deform, sizeof(d));
            }
            do_pbc_first_mtop(
                    nullptr, static_cast<PbcType>(pbcType), correct, correct ? d : b, b, &mtop, xx, vv);
            std::memcpy(x, xx.data(), natoms * sizeof(gmx::RVec));
            std::memcpy(v, vv.data(), natoms * sizeof(gmx::RVec));
            return 0;
        }
        catch (const FatalError& error)
        {
            keepMessage(error, message);
            return 1;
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

    /*! Whole molecules in frames with the first atoms of a run input file, with one
     * gmx_rmpbc for all. numAtoms: numFrames values; boxes: 9 values each; x: the
     * positions of the frames one after another, changed in place. way: 0 copy, 1
     * apply, 2 a trajectory frame. Negative on an exception. messages: 1024 bytes
     * for each frame, empty or that of gmx_fatal.
     */
    int gmxo_rmpbc(const char*  tpr,
                   int          numFrames,
                   const int*   numAtoms,
                   int          pbcType,
                   const float* boxes,
                   float*       x,
                   int          way,
                   char*        messages)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            t_state    state;
            gmx_mtop_t mtop;
            read_tpx_state(tpr, &ir, &state, &mtop);
            gmx_localtop_t top(mtop.ffparams);
            gmx_mtop_generate_local_top(mtop, &top, false);
            gmx_rmpbc_t gpbc = gmx_rmpbc_init(top.idef, static_cast<PbcType>(pbcType), mtop.natoms);
            for (int i = 0; i < numFrames; i++)
            {
                const int n = numAtoms[i];
                matrix    b;
                std::memcpy(b, boxes + 9 * i, sizeof(b));
                std::vector<gmx::RVec> xx(n), xs(n);
                std::memcpy(xx.data(), x, n * sizeof(gmx::RVec));
                messages[0] = 0;
                try
                {
                    if (way == 0)
                    {
                        gmx_rmpbc_copy(gpbc, n, b, as_rvec_array(xx.data()), as_rvec_array(xs.data()));
                        xx = xs;
                    }
                    else if (way == 1)
                    {
                        gmx_rmpbc_apply(gpbc, n, b, as_rvec_array(xx.data()));
                    }
                    else
                    {
                        t_trxframe fr;
                        fr    = t_trxframe{};
                        fr.bX = fr.bBox = true;
                        fr.natoms       = n;
                        fr.x            = as_rvec_array(xx.data());
                        std::memcpy(fr.box, b, sizeof(b));
                        gmx_rmpbc_trxfr(gpbc, &fr);
                    }
                    std::memcpy(x, xx.data(), n * sizeof(gmx::RVec));
                }
                catch (const FatalError& error)
                {
                    keepMessage(error, messages);
                    // The old one may have a graph that is not complete. It is not freed.
                    gpbc = gmx_rmpbc_init(top.idef, static_cast<PbcType>(pbcType), mtop.natoms);
                }
                x += 3 * n;
                messages += c_messageSize;
            }
            gmx_rmpbc_done(gpbc);
            return 0;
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
