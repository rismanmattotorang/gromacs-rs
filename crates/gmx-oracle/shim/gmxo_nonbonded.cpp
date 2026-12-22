// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the non-bonded setup of the pinned GROMACS. Same rules as gmxo_shim.cpp: one
// call per batch, no ownership crosses the boundary, exceptions are caught and returned as
// a status (-1 std::exception, -2 anything else).

#include "gmxpre.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

#include "gromacs/mdlib/forcerec.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/tables/forcetable.h"
#include "gromacs/topology/idef.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/arrayref.h"

namespace
{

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

int copyTable(const EwaldCorrectionTables& t, float* scale, float* out, int cap)
{
    const int n = static_cast<int>(t.tableF.size());
    *scale      = t.scale;
    if (6 * n <= cap)
    {
        std::copy(t.tableF.begin(), t.tableF.end(), out);
        std::copy(t.tableV.begin(), t.tableV.end(), out + n);
        std::copy(t.tableFDV0.begin(), t.tableFDV0.end(), out + 2 * n);
    }
    return n;
}

} // namespace

extern "C" {

/*! erf (0) or erfc (1) of the C library GROMACS uses. */
void gmxo_erf(int complementary, const double* x, double* y, int n)
{
    for (int i = 0; i < n; i++)
    {
        y[i] = complementary ? std::erfc(x[i]) : std::erf(x[i]);
    }
}

/*! init_interaction_const and init_interaction_const_tables.
 *
 *  types4: coulombtype, coulomb_modifier, vdwtype, vdw_modifier.
 *  in9: rcoulomb, epsilon_r, epsilon_rf, ewald_rtol, rvdw, rvdw_switch, ewald_rtol_lj,
 *  rlist, tabext.
 *  out18: van der Waals cut-off, dispersion shift (3), repulsion shift (3), switch (3),
 *  Ewald coefficient and shift; Coulomb cut-off, epsfac, k_rf, c_rf, Ewald coefficient
 *  and shift.
 *  Tables: F, V, FDV0 one after the other (6 n values), written when 6 n <= cap; numPoints2
 *  holds n for Coulomb and van der Waals.
 */
int gmxo_interaction_constants(const int* types4, const float* in9, int fep, float* out18, float* tableQ, float* tableLJ, int cap, float* scale2, int* numPoints2)
{
    return guarded([&]() {
        t_inputrec ir;
        ir.coulombtype      = static_cast<CoulombInteractionType>(types4[0]);
        ir.coulomb_modifier = static_cast<InteractionModifiers>(types4[1]);
        ir.vdwtype          = static_cast<VanDerWaalsType>(types4[2]);
        ir.vdw_modifier     = static_cast<InteractionModifiers>(types4[3]);
        ir.rcoulomb         = in9[0];
        ir.rcoulomb_switch  = 0;
        ir.epsilon_r        = in9[1];
        ir.epsilon_rf       = in9[2];
        ir.ewald_rtol       = in9[3];
        ir.rvdw             = in9[4];
        ir.rvdw_switch      = in9[5];
        ir.ewald_rtol_lj    = in9[6];
        ir.ewald_geometry   = EwaldGeometry::ThreeD;
        ir.ljpme_combination_rule = LongRangeVdW::Geom;
        ir.efep = fep ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
        ir.fepvals->sc_r_power   = 6.0;
        ir.fepvals->sc_sigma     = 0.3;
        ir.fepvals->sc_sigma_min = 0.3;
        gmx_mtop_t mtop;
        mtop.ffparams.reppow = 12;
        interaction_const_t ic = init_interaction_const(nullptr, ir, mtop, false, std::nullopt);
        init_interaction_const_tables(nullptr, &ic, in9[7], in9[8]);
        const float values[18] = { ic.vdw.cutoff,
                                   ic.vdw.dispersionShift.c2,
                                   ic.vdw.dispersionShift.c3,
                                   ic.vdw.dispersionShift.cpot,
                                   ic.vdw.repulsionShift.c2,
                                   ic.vdw.repulsionShift.c3,
                                   ic.vdw.repulsionShift.cpot,
                                   ic.vdw.switchConstants.c3,
                                   ic.vdw.switchConstants.c4,
                                   ic.vdw.switchConstants.c5,
                                   ic.vdw.ewaldCoeff,
                                   ic.vdw.ewaldShift,
                                   ic.coulomb.cutoff,
                                   ic.coulomb.epsfac,
                                   ic.coulomb.reactionFieldCoefficient,
                                   ic.coulomb.reactionFieldShift,
                                   ic.coulomb.ewaldCoeff,
                                   ic.coulomb.ewaldShift };
        std::copy(values, values + 18, out18);
        numPoints2[0] = copyTable(*ic.coulombEwaldTables, &scale2[0], tableQ, cap);
        numPoints2[1] = copyTable(*ic.vdwEwaldTables, &scale2[1], tableLJ, cap);
        return 0;
    });
}

/*! generateEwaldCorrectionTables for Coulomb (0) or dispersion (1); out holds 6 n values. */
int gmxo_ewald_table(int dispersion, int n, double scale, float beta, float* out)
{
    return guarded([&]() {
        const auto t = gmx::generateEwaldCorrectionTables(
                n, scale, beta, dispersion ? gmx::v_lj_ewald_lr : gmx::v_q_ewald_lr);
        float      s;
        return copyTable(t, &s, out, 6 * n) == n ? 0 : -3;
    });
}

/*! makeNonBondedParameterLists (rule -1) or makeLJPmeC6GridCorrectionParameters with rule
 *  0 geometric or 1 Lorentz-Berthelot. out holds 2 (numTypes + filler)^2 values.
 */
int gmxo_nonbonded_parameters(int rule, int numTypes, int filler, const uint32_t* iparamCells, float* out)
{
    return guarded([&]() {
        std::vector<t_iparams> ip(static_cast<std::size_t>(numTypes) * numTypes);
        std::memcpy(ip.data(), iparamCells, sizeof(t_iparams) * ip.size());
        const auto v = rule < 0 ? makeNonBondedParameterLists(numTypes, filler != 0, ip, false)
                                : makeLJPmeC6GridCorrectionParameters(
                                        numTypes, filler != 0, ip, rule ? LongRangeVdW::LB : LongRangeVdW::Geom);
        std::copy(v.begin(), v.end(), out);
        return 0;
    });
}

} // extern "C"
