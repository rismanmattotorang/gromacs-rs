// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over do_pbc_first_mtop (pbc.cpp, mshift.cpp) of the pinned GROMACS. Same rules as
// gmxo_shim.cpp.

#include <cstring>
#include <exception>
#include <vector>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/topology.h"

extern "C" {

/*! do_pbc_first_mtop for the topology of a run input file. box and deform: 9 values; x and v
 *  3*natoms, changed in place. Negative on an exception or another number of atoms. gmx_fatal
 *  ends the program.
 */
int gmxo_do_pbc_mtop(const char* tpr, int natoms, int pbcType, const float* box, const float* deform, float* x, float* v)
{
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
        do_pbc_first_mtop(nullptr, static_cast<PbcType>(pbcType), correct, correct ? d : b, b, &mtop, xx, vv);
        std::memcpy(x, xx.data(), natoms * sizeof(gmx::RVec));
        std::memcpy(v, vv.data(), natoms * sizeof(gmx::RVec));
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
