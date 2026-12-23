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

#include "gromacs/fileio/tpxio.h"
#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/mdlib/dispersioncorrection.h"
#include "gromacs/mdlib/forcerec.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/simulation_workload.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/nbnxm/atomdata.h"
#include "gromacs/nbnxm/atompairlist.h"
#include "gromacs/nbnxm/freeenergykernel.h"
#include "gromacs/nbnxm/kernel_common.h"
#include "gromacs/nbnxm/nbnxm_enums.h"
#include "gromacs/nbnxm/pairlist.h"
#include "gromacs/nbnxm/pairlistwork.h"
#include "gromacs/nbnxm/simd_energy_accumulator.h"
#include "gromacs/tables/forcetable.h"
#include "gromacs/topology/idef.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/enumerationhelpers.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/logger.h"

#include "gmxo_constants.h"

#define INCLUDE_KERNELFUNCTION_TABLES
#include "gromacs/nbnxm/kernels_reference/kernel_ref_1x1.h"
#include "gromacs/nbnxm/kernels_reference/kernel_ref_4x4.h"
#undef INCLUDE_KERNELFUNCTION_TABLES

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

//! init_interaction_const and init_interaction_const_tables, see gmxo_interaction_constants.
interaction_const_t gmxoInteractionConstants(const int* types4, const float* in9, int fep, LongRangeVdW pmeRule)
{
    t_inputrec ir;
    ir.coulombtype            = static_cast<CoulombInteractionType>(types4[0]);
    ir.coulomb_modifier       = static_cast<InteractionModifiers>(types4[1]);
    ir.vdwtype                = static_cast<VanDerWaalsType>(types4[2]);
    ir.vdw_modifier           = static_cast<InteractionModifiers>(types4[3]);
    ir.rcoulomb               = in9[0];
    ir.rcoulomb_switch        = 0;
    ir.epsilon_r              = in9[1];
    ir.epsilon_rf             = in9[2];
    ir.ewald_rtol             = in9[3];
    ir.rvdw                   = in9[4];
    ir.rvdw_switch            = in9[5];
    ir.ewald_rtol_lj          = in9[6];
    ir.ewald_geometry         = EwaldGeometry::ThreeD;
    ir.ljpme_combination_rule = pmeRule;
    ir.efep                = fep ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
    ir.fepvals->sc_r_power = 6.0;
    ir.fepvals->sc_sigma   = 0.3;
    ir.fepvals->sc_sigma_min = 0.3;
    gmx_mtop_t mtop;
    mtop.ffparams.reppow   = 12;
    interaction_const_t ic = init_interaction_const(nullptr, ir, mtop, false, std::nullopt);
    init_interaction_const_tables(nullptr, &ic, in9[7], in9[8]);
    return ic;
}

extern "C"
{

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
    int gmxo_interaction_constants(const int*   types4,
                                   const float* in9,
                                   int          fep,
                                   float*       out18,
                                   float*       tableQ,
                                   float*       tableLJ,
                                   int          cap,
                                   float*       scale2,
                                   int*         numPoints2)
    {
        return guarded(
                [&]()
                {
                    interaction_const_t ic =
                            gmxoInteractionConstants(types4, in9, fep, LongRangeVdW::Geom);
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
        return guarded(
                [&]()
                {
                    const auto t = gmx::generateEwaldCorrectionTables(
                            n, scale, beta, dispersion ? gmx::v_lj_ewald_lr : gmx::v_q_ewald_lr);
                    float s;
                    return copyTable(t, &s, out, 6 * n) == n ? 0 : -3;
                });
    }

    /*! makeNonBondedParameterLists (rule -1) or makeLJPmeC6GridCorrectionParameters with rule
     *  0 geometric or 1 Lorentz-Berthelot. out holds 2 (numTypes + filler)^2 values.
     */
    int gmxo_nonbonded_parameters(int rule, int numTypes, int filler, const uint32_t* iparamCells, float* out)
    {
        return guarded(
                [&]()
                {
                    std::vector<t_iparams> ip(static_cast<std::size_t>(numTypes) * numTypes);
                    std::memcpy(ip.data(), iparamCells, sizeof(t_iparams) * ip.size());
                    const auto v = rule < 0 ? makeNonBondedParameterLists(numTypes, filler != 0, ip, false)
                                            : makeLJPmeC6GridCorrectionParameters(
                                                      numTypes,
                                                      filler != 0,
                                                      ip,
                                                      rule ? LongRangeVdW::LB : LongRangeVdW::Geom);
                    std::copy(v.begin(), v.end(), out);
                    return 0;
                });
    }

    /*! A plain reference kernel, chosen as nbnxm_kernel_cpu does.
     *
     *  types4 and in9 as in gmxo_interaction_constants. sizes7: cluster size, atoms, types, pair
     *  list i-entries, j-entries, energy groups, Lorentz-Berthelot rule for Lennard-Jones PME.
     *  energy 0 computes forces only. nbfp: two values per pair of types; a filler type is
     *  added. ci holds ci, shift with flags, start and end; cj holds cj and the interaction bits.
     *  Output: f and shift forces; combination parameters per type; Coulomb, then Lennard-Jones
     *  energies; indices of the Coulomb and of the Lennard-Jones kernel.
     */
    int gmxo_nbnxm_kernel_ref(const int*      types4,
                              const float*    in9,
                              const int*      sizes7,
                              int             energy,
                              const float*    nbfp,
                              const float*    x,
                              const float*    q,
                              const int*      type,
                              const int*      group,
                              const int*      ci,
                              const uint32_t* cj,
                              const float*    shiftVec,
                              float*          f,
                              float*          fshift,
                              float*          comb,
                              float*          energies,
                              int*            kernel2)
    {
        using namespace gmx;
        return guarded(
                [&]()
                {
                    const int  clusterSize = sizes7[0];
                    const int  numAtoms    = sizes7[1];
                    const int  numTypes    = sizes7[2];
                    const int  numGroups   = sizes7[5];
                    const auto pmeRule     = sizes7[6] ? LongRangeVdW::LB : LongRangeVdW::Geom;
                    const interaction_const_t ic = gmxoInteractionConstants(types4, in9, 0, pmeRule);
                    const auto kernelType = clusterSize == 1 ? NbnxmKernelType::Cpu1x1_PlainC
                                                             : NbnxmKernelType::Cpu4x4_PlainC;
                    const auto gridRule = ic.vdw.type != VanDerWaalsType::Pme ? LJCombinationRule::None
                                          : sizes7[6] ? LJCombinationRule::LorentzBerthelot
                                                      : LJCombinationRule::Geometric;

                    nbnxm_atomdata_t nbat({},
                                          MDLogger(),
                                          kernelType,
                                          LJCombinationRule::None,
                                          gridRule,
                                          ArrayRef<const real>(nbfp, nbfp + 2 * numTypes * numTypes),
                                          true,
                                          numGroups,
                                          1);
                    nbat.resizeCoordinateBuffer(numAtoms, 0);
                    nbat.resizeForceBuffers();
                    std::copy(x, x + 3 * numAtoms, nbat.x().begin());
                    auto& params = nbat.paramsDeprecated();
                    params.q.assign(q, q + numAtoms);
                    params.type.assign(type, type + numAtoms);
                    if (numGroups > 1)
                    {
                        params.energyGroupsPerCluster =
                                std::make_unique<EnergyGroupsPerCluster>(numGroups, clusterSize);
                        params.energyGroupsPerCluster->setEnergyGroups(
                                ArrayRef<const int>(group, group + numAtoms));
                    }
                    std::copy(params.nbfp_comb.begin(), params.nbfp_comb.end(), comb);

                    NbnxmPairlistCpu list(clusterSize);
                    list.na_cj = clusterSize;
                    for (int i = 0; i < sizes7[3]; i++)
                    {
                        list.ci.push_back({ ci[4 * i], ci[4 * i + 1], ci[4 * i + 2], ci[4 * i + 3] });
                    }
                    for (int j = 0; j < sizes7[4]; j++)
                    {
                        list.cj.push_back({ static_cast<int>(cj[2 * j]), cj[2 * j + 1] });
                    }

                    const int coul = static_cast<int>(getCoulombKernelType(
                            EwaldExclusionType::Table, ic.coulomb.type, ic.coulomb.cutoff == ic.vdw.cutoff, true));
                    const int vdw  = getVdwKernelType(kernelType,
                                                     params.ljCombinationRule,
                                                     ic.vdw.type,
                                                     ic.vdw.modifier,
                                                     ic.vdw.pmeCombinationRule);
                    kernel2[0]     = coul;
                    kernel2[1]     = vdw;

                    nbnxm_atomdata_output_t& out = nbat.outputBuffer(0);
                    std::fill(out.f.begin(), out.f.end(), 0.0F);
                    std::fill(out.fshift.begin(), out.fshift.end(), 0.0F);
                    std::fill(out.Vc.begin(), out.Vc.end(), 0.0F);
                    std::fill(out.Vvdw.begin(), out.Vvdw.end(), 0.0F);
                    const auto& table = clusterSize == 1
                                                ? (!energy          ? nbnxm_kernel_1x1_noener_ref
                                                   : numGroups == 1 ? nbnxm_kernel_1x1_ener_ref
                                                                    : nbnxm_kernel_1x1_energrp_ref)
                                                : (!energy          ? nbnxm_kernel_4x4_noener_ref
                                                   : numGroups == 1 ? nbnxm_kernel_4x4_ener_ref
                                                                    : nbnxm_kernel_4x4_energrp_ref);
                    table[coul][vdw](list, nbat, ic, reinterpret_cast<const rvec*>(shiftVec), &out);

                    if (static_cast<int>(out.f.size()) < 3 * numAtoms
                        || static_cast<int>(out.Vc.size()) != numGroups * numGroups)
                    {
                        return -3;
                    }
                    std::copy(out.f.begin(), out.f.begin() + 3 * numAtoms, f);
                    std::copy(out.fshift.begin(), out.fshift.end(), fshift);
                    std::copy(out.Vc.begin(), out.Vc.end(), energies);
                    std::copy(out.Vvdw.begin(), out.Vvdw.end(), energies + out.Vc.size());
                    return 0;
                });
    }

    /*! The kernel for perturbed pairs, its scalar version or the one with SIMD.
     *
     *  types4 and in9 as in gmxo_interaction_constants. sc9: the members of SoftCoreParameters in
     *  order. sizes6: atoms, types, i-entries, pairs of energy groups, whether to use SIMD, and
     *  whether to compute as for another lambda (energies only; work3 is ignored). work3: forces,
     *  shift forces, energies. iList holds atom, shift, energy pair, number of j-atoms; jList atom
     *  and whether the pair interacts. Output: f, fshift, Coulomb then Lennard-Jones energies, and
     *  dV/dlambda of both.
     *  Returns 1 when an excluded pair is beyond the cut-off with a reaction field.
     */
    int gmxo_nb_free_energy_kernel(const int*   types4,
                                   const float* in9,
                                   const float* sc9,
                                   const int*   sizes6,
                                   const int*   work3,
                                   const float* lambda2,
                                   const float* nbfp,
                                   const float* nbfpGrid,
                                   const float* x,
                                   const float* qA,
                                   const float* qB,
                                   const int*   typeA,
                                   const int*   typeB,
                                   const int*   iList,
                                   const int*   jList,
                                   const float* shiftVec,
                                   float*       f,
                                   float*       fshift,
                                   float*       energies,
                                   float*       dvdl2)
    {
        using namespace gmx;
        return guarded(
                [&]()
                {
                    const int n        = sizes6[0];
                    const int numTypes = sizes6[1];
                    const int numPairs = sizes6[3];
                    interaction_const_t ic = gmxoInteractionConstants(types4, in9, 1, LongRangeVdW::Geom);
                    auto& sc                  = *ic.softCoreParameters;
                    sc.alphaVdw               = sc9[0];
                    sc.alphaCoulomb           = sc9[1];
                    sc.lambdaPower            = static_cast<int>(sc9[2]);
                    sc.sigma6WithInvalidSigma = sc9[3];
                    sc.sigma6Minimum          = sc9[4];
                    sc.softcoreType           = static_cast<SoftcoreType>(static_cast<int>(sc9[5]));
                    sc.gapsysScaleLinpointVdW = sc9[6];
                    sc.gapsysScaleLinpointCoul = sc9[7];
                    sc.gapsysSigma6VdW         = sc9[8];

                    AtomPairlist list;
                    const int*   j = jList;
                    for (int i = 0; i < sizes6[2]; i++)
                    {
                        const int count = iList[4 * i + 3];
                        list.addIEntry({ iList[4 * i], iList[4 * i + 1], iList[4 * i + 2] }, count);
                        for (int k = 0; k < count; k++, j += 2)
                        {
                            list.addJEntry({ j[0], j[1] != 0 });
                        }
                    }
                    list.popIEntryWhenEmpty();

                    PaddedVector<RVec> coords(n);
                    PaddedVector<RVec> forces(n);
                    std::memcpy(coords.data(), x, sizeof(RVec) * n);
                    std::fill(forces.begin(), forces.end(), RVec{ 0, 0, 0 });
                    EnumerationArray<FreeEnergyPerturbationCouplingType, real> lambda = { 0 };
                    EnumerationArray<FreeEnergyPerturbationCouplingType, real> dvdl   = { 0 };
                    lambda[FreeEnergyPerturbationCouplingType::Coul]                  = lambda2[0];
                    lambda[FreeEnergyPerturbationCouplingType::Vdw]                   = lambda2[1];
                    StepWorkload work;
                    work.computeForces    = work3[0] != 0;
                    work.computeVirial    = work3[1] != 0;
                    work.computeEnergy    = work3[2] != 0;
                    const bool foreign    = sizes6[5] != 0;
                    const int  matrixSize = 2 * numTypes * numTypes;
                    t_nrnb     nrnb;
                    clear_nrnb(&nrnb);

                    int status = 0;
                    try
                    {
                        gmx_nb_free_energy_kernel(
                                list,
                                coords.constArrayRefWithPadding(),
                                sizes6[4] != 0,
                                numTypes,
                                ic,
                                ArrayRef<const RVec>(reinterpret_cast<const RVec*>(shiftVec),
                                                     reinterpret_cast<const RVec*>(shiftVec) + 45),
                                ArrayRef<const real>(nbfp, nbfp + matrixSize),
                                ArrayRef<const real>(nbfpGrid, nbfpGrid + matrixSize),
                                ArrayRef<const real>(qA, qA + n),
                                ArrayRef<const real>(qB, qB + n),
                                ArrayRef<const int>(typeA, typeA + n),
                                ArrayRef<const int>(typeB, typeB + n),
                                foreign,
                                foreign ? nullptr : &work,
                                lambda,
                                &nrnb,
                                foreign ? ArrayRefWithPadding<RVec>{} : forces.arrayRefWithPadding(),
                                foreign ? nullptr : reinterpret_cast<rvec*>(fshift),
                                ArrayRef<real>(energies, energies + numPairs),
                                ArrayRef<real>(energies + numPairs, energies + 2 * numPairs),
                                dvdl);
                    }
                    catch (const InvalidInputError&)
                    {
                        status = 1;
                    }
                    std::memcpy(f, forces.data(), sizeof(RVec) * n);
                    dvdl2[0] = dvdl[FreeEnergyPerturbationCouplingType::Coul];
                    dvdl2[1] = dvdl[FreeEnergyPerturbationCouplingType::Vdw];
                    return status;
                });
    }

    /*! DispersionCorrection for the topology of a run input file with other settings.
     *
     *  in6: kind, van der Waals type, modifier, rule of the LJ-PME grid, perturbed, test particle.
     *  cutoffs3: rvdw, rvdw_switch, ewald_rtol_lj. out4: virial, pressure, energy, dH/dl.
     */
    int gmxo_dispersion_correction(const char*  path,
                                   const int*   in6,
                                   const float* cutoffs4,
                                   const float* box9,
                                   float        lambda,
                                   float*       out4)
    {
        return guarded(
                [&]
                {
                    t_inputrec ir;
                    t_state    state;
                    gmx_mtop_t mtop;
                    read_tpx_state(path, &ir, &state, &mtop);
                    ir.eDispCorr              = static_cast<DispersionCorrectionType>(in6[0]);
                    ir.vdwtype                = static_cast<VanDerWaalsType>(in6[1]);
                    ir.vdw_modifier           = static_cast<InteractionModifiers>(in6[2]);
                    ir.ljpme_combination_rule = static_cast<LongRangeVdW>(in6[3]);
                    ir.efep = in6[4] ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
                    ir.eI          = in6[5] ? IntegrationAlgorithm::TPI : IntegrationAlgorithm::MD;
                    ir.rvdw        = cutoffs4[0];
                    ir.rvdw_switch = cutoffs4[1];
                    ir.ewald_rtol_lj     = cutoffs4[2];
                    mtop.ffparams.reppow = cutoffs4[3];
                    const interaction_const_t ic =
                            init_interaction_const(nullptr, ir, mtop, false, std::nullopt);
                    const DispersionCorrection correction(mtop, ir, false, ic, "");
                    matrix                     box;
                    std::memcpy(box, box9, sizeof(box));
                    const auto c = correction.calculate(box, lambda);
                    out4[0]      = c.virial;
                    out4[1]      = c.pressure;
                    out4[2]      = c.energy;
                    out4[3]      = c.dvdl;
                    return 0;
                });
    }

} // extern "C"
