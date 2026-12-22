// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the long-range interactions of the pinned GROMACS. Same rules as
// gmxo_shim.cpp: one call per batch, no ownership crosses the boundary, exceptions are
// caught and returned as a status (-1 std::exception, -2 anything else).

#include "gmxpre.h"

#include <cmath>
#include <cstring>

#include <algorithm>
#include <memory>
#include <vector>

#include "gromacs/ewald/calculate_spline_moduli.h"
#include "gromacs/ewald/ewald.h"
#include "gromacs/ewald/long_range_correction.h"
#include "gromacs/ewald/pme.h"
#include "gromacs/ewald/pme_gather.h"
#include "gromacs/ewald/pme_grid.h"
#include "gromacs/ewald/pme_internal.h"
#include "gromacs/ewald/pme_output.h"
#include "gromacs/ewald/pme_solve.h"
#include "gromacs/ewald/pme_spread.h"
#include "gromacs/domdec/domdec.h"
#include "gromacs/fft/parallel_3dfft.h"
#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/math/gmxcomplex.h"
#include "gromacs/mdtypes/forceoutput.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/mpicomm.h"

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

//! One rank, one thread, no perturbation; kind 3 is P3M. sizes: nx, ny, nz, order, atoms, kind.
std::unique_ptr<gmx_pme_t> makePme(const int* sizes, const float* box9, float beta, float epsilonR, t_inputrec* ir)
{
    const int kind             = sizes[5];
    ir->coulombtype            = kind == 0   ? CoulombInteractionType::Pme
                                 : kind == 3 ? CoulombInteractionType::P3mAD
                                             : CoulombInteractionType::Cut;
    ir->vdwtype                = kind == 0 || kind == 3 ? VanDerWaalsType::Cut : VanDerWaalsType::Pme;
    ir->ljpme_combination_rule = kind == 2 ? LongRangeVdW::LB : LongRangeVdW::Geom;
    ir->efep                   = FreeEnergyPerturbationType::No;
    ir->pbcType                = PbcType::Xyz;
    ir->nwall                  = 0;
    ir->pme_order              = sizes[3];
    ir->epsilon_r              = epsilonR;
    ir->nkx                    = sizes[0];
    ir->nky                    = sizes[1];
    ir->nkz                    = sizes[2];
    matrix box;
    std::memcpy(box, box9, sizeof(box));
    const gmx::MDLogger logger;
    auto pme = gmx_pme_init(nullptr, NumPmeDomains{ 1, 1 }, ir, box, 1.0F, false, false, true, beta, beta, 1,
                            PmeRunMode::CPU, nullptr, nullptr, nullptr, logger);
    gmx_pme_reinit_atoms(pme.get(), sizes[4], {}, {});
    return pme;
}

} // namespace

extern "C" {

/*! Coulomb PME step by step, as gmx_pme_do. sizes as makePme with kind 0.
 *
 *  index3: 3 per atom. theta, dtheta: 3 x atoms x order. charge_grid, potential_grid:
 *  nx*ny*nz. before, after: 2 x ny*(nz/2+1)*nx, the transformed grid around the solver.
 *  energy_virial: 10 values. f3: forces on the atoms.
 */
int gmxo_pme_stages(const int*   sizes,
                    const float* box9,
                    float        beta,
                    float        epsilon_r,
                    const float* x3,
                    const float* q,
                    int*         index3,
                    float*       theta,
                    float*       dtheta,
                    float*       charge_grid,
                    float*       before,
                    float*       after,
                    float*       energy_virial,
                    float*       potential_grid,
                    float*       f3)
{
    return guarded([&] {
        t_inputrec   ir;
        auto         pme   = makePme(sizes, box9, beta, epsilon_r, &ir);
        const int    n     = sizes[4];
        const int    order = sizes[3];
        PmeAtomComm& atc   = pme->atc[0];
        auto&        grids = pme->gridsCoulomb[0];
        std::vector<gmx::RVec> x(n), f(n, gmx::RVec{ 0, 0, 0 });
        std::memcpy(x.data(), x3, sizeof(float) * 3 * n);
        atc.x           = x;
        atc.f           = f;
        atc.coefficient = gmx::constArrayRefFromArray(q, n);
        if (pme->bUseThreads)
        {
            return -3;
        }
        spread_on_grid(pme.get(), &atc, &grids, true, true, true);
        const splinedata_t& s = atc.spline[0];
        for (int i = 0; i < n; i++)
        {
            for (int d = 0; d < DIM; d++)
            {
                index3[3 * i + d] = atc.idx[i][d];
            }
        }
        for (int d = 0; d < DIM; d++)
        {
            std::copy_n(s.theta.coefficients[d], n * order, theta + d * n * order);
            std::copy_n(s.dtheta.coefficients[d], n * order, dtheta + d * n * order);
        }
        wrap_periodic_pmegrid(pme.get(), grids.pmeGrids.grid.grid());
        copy_pmegrid_to_fftgrid(pme.get(), &grids);

        ivec nd, offset, size, order3;
        gmx_parallel_3dfft_real_limits(grids.pfft_setup.get(), nd, offset, size);
        auto copyReal = [&](float* out) {
            for (int i = 0; i < nd[XX]; i++)
            {
                for (int j = 0; j < nd[YY]; j++)
                {
                    out = std::copy_n(grids.fftgrid + (i * size[YY] + j) * size[ZZ], nd[ZZ], out);
                }
            }
        };
        copyReal(charge_grid);
        ivec cn, coffset, csize;
        gmx_parallel_3dfft_complex_limits(grids.pfft_setup.get(), order3, cn, coffset, csize);
        auto copyComplex = [&](float* out) {
            for (int j = 0; j < cn[YY]; j++)
            {
                for (int k = 0; k < cn[ZZ]; k++)
                {
                    const t_complex* row = grids.cfftgrid + (j * csize[ZZ] + k) * csize[XX];
                    for (int i = 0; i < cn[XX]; i++)
                    {
                        *out++ = row[i].re;
                        *out++ = row[i].im;
                    }
                }
            }
        };
        gmx_parallel_3dfft_execute(grids.pfft_setup.get(), GMX_FFT_REAL_TO_COMPLEX, 0, nullptr);
        copyComplex(before);
        pme->pmeSolve->solveCoulombYZX(*pme, grids.cfftgrid, pme->unitCell.boxVolume, true, 0);
        copyComplex(after);
        PmeOutput output;
        pme->pmeSolve->getCoulombEnergyAndVirial(&output);
        energy_virial[0] = output.coulombEnergy_;
        std::memcpy(energy_virial + 1, output.coulombVirial_, sizeof(matrix));
        gmx_parallel_3dfft_execute(grids.pfft_setup.get(), GMX_FFT_COMPLEX_TO_REAL, 0, nullptr);
        copyReal(potential_grid);
        copy_fftgrid_to_pmegrid(pme.get(), &grids, 1, 0);
        unwrap_periodic_pmegrid(pme.get(), grids.pmeGrids.grid.grid());
        gather_f_bsplines(*pme, grids.pmeGrids.grid.grid(), false, &atc, s, 1.0F);
        std::memcpy(f3, f.data(), sizeof(float) * 3 * n);
        return 0;
    });
}

/*! make_p3m_bspline_moduli; moduli: nx + ny + nz values. */
int gmxo_p3m_moduli(const int* n3, int order, float* moduli)
{
    return guarded([&] {
        for (const auto& m : make_p3m_bspline_moduli(n3[0], n3[1], n3[2], order))
        {
            moduli = std::copy(m.begin(), m.end(), moduli);
        }
        return 0;
    });
}

/*! gmx_pme_do. Kind 0: Coulomb, c has charges. 1, 2: Lennard-Jones with the geometric or
 *  the Lorentz-Berthelot rule, c has roots of C6 and sigma is used with kind 2.
 */
int gmxo_pme_do(const int*   sizes,
                const float* box9,
                float        beta,
                float        epsilon_r,
                const float* x3,
                const float* c,
                const float* sigma,
                float*       energy_virial,
                float*       f3)
{
    return guarded([&] {
        t_inputrec ir;
        auto       pme = makePme(sizes, box9, beta, epsilon_r, &ir);
        const int  n   = sizes[4];
        std::vector<gmx::RVec> x(n), f(n, gmx::RVec{ 0, 0, 0 });
        std::memcpy(x.data(), x3, sizeof(float) * 3 * n);
        const auto coefficient = gmx::constArrayRefFromArray(c, n);
        const auto sigmas      = gmx::constArrayRefFromArray(sigma, n);
        t_nrnb     nrnb;
        clear_nrnb(&nrnb);
        matrix box, virQ = { { 0 } }, virLJ = { { 0 } };
        std::memcpy(box, box9, sizeof(box));
        real                 eQ = 0, eLJ = 0, dvdlQ = 0, dvdlLJ = 0;
        gmx::PmeStepWorkload work;
        work.computeEnergyAndVirial = true;
        work.computeForces          = true;
        const int rc = gmx_pme_do(pme.get(), x, f, coefficient, {}, coefficient, {}, sigmas, {}, box, 0, 0,
                                  &nrnb, nullptr, virQ, virLJ, &eQ, &eLJ, 0, 0, &dvdlQ, &dvdlLJ, work);
        const bool coulomb = sizes[5] == 0 || sizes[5] == 3;
        energy_virial[0]   = coulomb ? eQ : eLJ;
        std::memcpy(energy_virial + 1, coulomb ? virQ : virLJ, sizeof(matrix));
        std::memcpy(f3, f.data(), sizeof(float) * 3 * n);
        return rc;
    });
}

/*! do_ewald and ewald_charge_correction. energy_virial: 10 values of the sum, then energy
 *  and virial (xx) of the net charge. */
int gmxo_ewald(const int*   k3,
               int          n,
               const float* box9,
               float        beta,
               float        epsilon_r,
               double       qsum,
               const float* x3,
               const float* q,
               float*       energy_virial,
               float*       f3)
{
    return guarded([&] {
        t_inputrec ir;
        ir.nkx = k3[0];
        ir.nky = k3[1];
        ir.nkz = k3[2];
        gmx_ewald_tab_t        table(ir, nullptr);
        std::vector<gmx::RVec> x(n), f(n, gmx::RVec{ 0, 0, 0 });
        std::memcpy(x.data(), x3, sizeof(float) * 3 * n);
        matrix box, vir = { { 0 } }, vir2 = { { 0 } };
        std::memcpy(box, box9, sizeof(box));
        real       dvdl   = 0;
        const auto charge = gmx::constArrayRefFromArray(q, n);
        energy_virial[0]  = do_ewald(false, 1, epsilon_r, FreeEnergyPerturbationType::No, x, f, charge, {},
                                    box, nullptr, n, vir, beta, 0, &dvdl, &table);
        std::memcpy(energy_virial + 1, vir, sizeof(matrix));
        const double qsums[2] = { qsum, qsum };
        energy_virial[10] = ewald_charge_correction(nullptr, epsilon_r, beta, qsums, 0, box, &dvdl, vir2);
        energy_virial[11] = vir2[XX][XX];
        std::memcpy(f3, f.data(), sizeof(float) * 3 * n);
        return 0;
    });
}

/*! ewald_LRcorrection without perturbation, between walls if wall_scale > 0. energy_virial: energy and diagonal of the
 *  virial. */
int gmxo_ewald_dipole(int          slab,
                      int          n,
                      const float* box9,
                      float        epsilon_r,
                      float        epsilon_surface,
                      float        wall_scale,
                      double       qsum,
                      const float* mu3,
                      const float* x3,
                      const float* q,
                      float*       energy_virial,
                      float*       f3)
{
    return guarded([&] {
        std::vector<gmx::RVec> x(n), f(n, gmx::RVec{ 0, 0, 0 });
        std::memcpy(x.data(), x3, sizeof(float) * 3 * n);
        matrix box;
        std::memcpy(box, box9, sizeof(box));
        const double               qsums[2] = { qsum, qsum };
        const gmx::RVec            mu       = { mu3[0], mu3[1], mu3[2] };
        const gmx::RVec            mus[2]   = { mu, mu };
        const gmx::MpiComm         comm{ gmx::MpiComm::SingleRank{} };
        gmx::ForceWithVirial       out(f, true);
        real                       energy = 0, dvdl = 0;
        ewald_LRcorrection(n, comm, 1, 0, epsilon_r, qsums, slab ? EwaldGeometry::ThreeDC : EwaldGeometry::ThreeD,
                           epsilon_surface, wall_scale > 0, wall_scale, gmx::constArrayRefFromArray(q, n), {}, false, x, box,
                           mus, &out, &energy, 0, &dvdl);
        energy_virial[0] = energy;
        for (int d = 0; d < DIM; d++)
        {
            energy_virial[1 + d] = out.getVirial()[d][d];
        }
        std::memcpy(f3, f.data(), sizeof(float) * 3 * n);
        return 0;
    });
}

/*! do_ewald, ewald_charge_correction and ewald_LRcorrection of two states at lambda. qsum2:
     *  net charges for the corrections. mu6: dipoles. results: energy, dV/dlambda and nine
     *  elements of the virial of each, in this order. f3: forces of the sum, dipole_f3: those
     *  of ewald_LRcorrection. */
    int gmxo_ewald_perturbed(const int*    k3,
                             int           slab,
                             int           n,
                             const float*  box9,
                             float         beta,
                             float         epsilon_r,
                             float         epsilon_surface,
                             float         wall_scale,
                             float         lambda,
                             const double* qsum2,
                             const float*  mu6,
                             const float*  x3,
                             const float*  q_a,
                             const float*  q_b,
                             float*        results,
                             float*        f3,
                             float*        dipole_f3)
    {
        return guarded(
                [&]
                {
                    t_inputrec ir;
                    ir.nkx = k3[0];
                    ir.nky = k3[1];
                    ir.nkz = k3[2];
                    gmx_ewald_tab_t table(ir, nullptr);
                    std::vector<gmx::RVec> x(n), f(n, gmx::RVec{ 0, 0, 0 }), g(n, gmx::RVec{ 0, 0, 0 });
                    std::memcpy(x.data(), x3, sizeof(float) * 3 * n);
                    matrix box, vir[3] = { { { 0 } }, { { 0 } }, { { 0 } } };
                    std::memcpy(box, box9, sizeof(box));
                    real         energy[3] = { 0, 0, 0 };
                    real         dvdl[3]   = { 0, 0, 0 };
                    const auto   qA        = gmx::constArrayRefFromArray(q_a, n);
                    const auto   qB        = gmx::constArrayRefFromArray(q_b, n);
                    const auto   yes       = FreeEnergyPerturbationType::Yes;
                    const double qsums[2]  = { qsum2[0], qsum2[1] };
                    energy[0]              = do_ewald(
                            wall_scale > 0, wall_scale, epsilon_r, yes, x, f, qA, qB, box, nullptr, n, vir[0], beta, lambda, &dvdl[0], &table);
                    energy[1] = ewald_charge_correction(
                            nullptr, epsilon_r, beta, qsums, lambda, box, &dvdl[1], vir[1]);
                    const gmx::RVec mus[2] = { { mu6[0], mu6[1], mu6[2] }, { mu6[3], mu6[4], mu6[5] } };
                    const gmx::MpiComm   comm{ gmx::MpiComm::SingleRank{} };
                    gmx::ForceWithVirial out(g, true);
                    const auto geometry = slab ? EwaldGeometry::ThreeDC : EwaldGeometry::ThreeD;
                    ewald_LRcorrection(n,
                                       comm,
                                       1,
                                       0,
                                       epsilon_r,
                                       qsums,
                                       geometry,
                                       epsilon_surface,
                                       wall_scale > 0,
                                       wall_scale,
                                       qA,
                                       qB,
                                       true,
                                       x,
                                       box,
                                       mus,
                                       &out,
                                       &energy[2],
                                       lambda,
                                       &dvdl[2]);
                    std::memcpy(vir[2], out.getVirial(), sizeof(matrix));
                    for (int i = 0; i < 3; i++)
                    {
                        results[11 * i]     = energy[i];
                        results[11 * i + 1] = dvdl[i];
                        std::memcpy(results + 11 * i + 2, vir[i], sizeof(matrix));
                    }
                    std::memcpy(f3, f.data(), sizeof(float) * 3 * n);
                    std::memcpy(dipole_f3, g.data(), sizeof(float) * 3 * n);
                    return 0;
                });
    }

} // extern "C"
