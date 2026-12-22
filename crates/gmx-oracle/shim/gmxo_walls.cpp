// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over do_walls (wall.cpp) of the pinned GROMACS. Same rules as gmxo_shim.cpp.

#include <algorithm>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/mdlib/wall.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/tables/forcetable.h"
#include "gromacs/utility/fatalerror.h"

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

    struct gmxo_walls
    {
        int   wallType, numWalls, numGroups, numTypes, numAtoms, numPerturbed;
        int   wallAtomType[2];
        float wallDensity[2];
        float linearBelow, lambda, boxHeight;
    };

    /*! nbfp has 2 * numTypes^2 numbers. For tables there are, for each wall and energy group of
     *  atoms, the number of points, the scale and 8 numbers per point. ljEnergy has numGroups^2
     *  numbers. Returns 0, 1 on a fatal error, or -1 on another exception.
     */
    int gmxo_do_walls(const gmxo_walls* w,
                      const float*      nbfp,
                      const int*        tablePoints,
                      const float*      tableScales,
                      const float*      tableData,
                      const float*      x,
                      const int*        typeA,
                      const int*        typeB,
                      const unsigned short* group,
                      float*            ljEnergy,
                      float*            f,
                      float*            virial,
                      float*            dvdl)
    {
        gmx_set_error_handler(throwFatal);
        try
        {
            t_inputrec ir;
            ir.wall_type     = static_cast<WallType>(w->wallType);
            ir.nwall         = w->numWalls;
            ir.wall_r_linpot = w->linearBelow;
            for (int i = 0; i < 2; i++)
            {
                ir.wall_atomtype[i] = w->wallAtomType[i];
                ir.wall_density[i]  = w->wallDensity[i];
            }
            ir.opts.ngener = w->numGroups;
            std::vector<int> flags(w->numGroups * w->numGroups, 0);

            t_forcerec fr{ gmx::HostAllocationPolicy{} };
            fr.ntype = w->numTypes;
            fr.nbfp.assign(nbfp, nbfp + 2 * w->numTypes * w->numTypes);
            fr.egp_flags = flags.data();
            if (ir.wall_type == WallType::Table)
            {
                const int numAtomGroups = w->numGroups - w->numWalls;
                fr.wall_tab.resize(w->numWalls);
                for (int t = 0; t < w->numWalls * numAtomGroups; t++)
                {
                    auto table = std::make_unique<gmx::t_forcetable>(
                            gmx::TableInteraction::ElectrostaticVdwRepulsionVdwDispersion,
                            gmx::TableFormat::CubicsplineYfgh);
                    table->numTablePoints = tablePoints[t];
                    table->scale          = tableScales[t];
                    table->data.resize(8 * tablePoints[t]);
                    std::copy(tableData, tableData + 8 * tablePoints[t], table->data.begin());
                    tableData += 8 * tablePoints[t];
                    fr.wall_tab[t / numAtomGroups].push_back(std::move(table));
                }
            }

            const int              n = w->numAtoms;
            std::vector<gmx::RVec> positions(n), forces(n, gmx::RVec(0, 0, 0));
            for (int i = 0; i < 3 * n; i++)
            {
                positions[i / 3][i % 3] = x[i];
            }
            gmx::ForceWithVirial out(forces, true);
            const matrix         box = { { 3, 0, 0 }, { 0, 3, 0 }, { 0, 0, w->boxHeight } };
            t_nrnb               nrnb{};
            std::fill(ljEnergy, ljEnergy + w->numGroups * w->numGroups, 0.0F);
            *dvdl = do_walls(ir,
                             fr,
                             box,
                             gmx::arrayRefFromArray(typeA, n),
                             gmx::arrayRefFromArray(typeB, n),
                             gmx::arrayRefFromArray(group, n),
                             n,
                             w->numPerturbed,
                             positions,
                             &out,
                             w->lambda,
                             gmx::arrayRefFromArray(ljEnergy, w->numGroups * w->numGroups),
                             &nrnb);
            for (int i = 0; i < 3 * n; i++)
            {
                f[i] = forces[i / 3][i % 3];
            }
            const auto& v = out.getVirial();
            for (int i = 0; i < 9; i++)
            {
                virial[i] = v[i / 3][i % 3];
            }
            return 0;
        }
        catch (const FatalError&)
        {
            return 1;
        }
        catch (...)
        {
            return -1;
        }
    }

} // extern "C"
