// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over temperature and pressure coupling of the pinned GROMACS. Same rules as
// gmxo_shim.cpp.

#include "gmxpre.h"

#include <cstdio>
#include <cstring>

#include <string>
#include <vector>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/mdlib/coupling.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/update.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/loggerbuilder.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/stringstream.h"
#include "gromacs/utility/vec.h"

namespace
{

//! Per temperature group: nrdf, tau_t, reference T, Th, T, lambda, ekinh (9), ekinf (9).
constexpr int c_groupReals = 24;

gmx::Matrix3x3 toMatrix(const float* m9)
{
    gmx::Matrix3x3 m;
    for (int i = 0; i < 9; i++)
    {
        m(i / 3, i % 3) = m9[i];
    }
    return m;
}

void fromMatrix(const gmx::Matrix3x3& m, float* m9)
{
    for (int i = 0; i < 9; i++)
    {
        m9[i] = m(i / 3, i % 3);
    }
}

//! Fills the options per group; the destructor of t_inputrec frees the arrays.
void fillGroups(t_inputrec* ir, int ngtc, const float* groups)
{
    ir->opts.ngtc = ngtc;
    snew(ir->opts.nrdf, ngtc);
    snew(ir->opts.tau_t, ngtc);
    snew(ir->opts.ref_t, ngtc);
    snew(ir->opts.annealing, ngtc);
    snew(ir->opts.anneal_npoints, ngtc);
    snew(ir->opts.anneal_time, ngtc);
    snew(ir->opts.anneal_temp, ngtc);
    for (int i = 0; i < ngtc; i++)
    {
        const float* g     = groups + c_groupReals * i;
        ir->opts.nrdf[i]  = g[0];
        ir->opts.tau_t[i] = g[1];
        ir->opts.ref_t[i] = g[2];
    }
}

gmx_ekindata_t makeEkinData(int ngtc, const float* groups, float ensembleTemperature)
{
    std::vector<real> refT(ngtc);
    for (int i = 0; i < ngtc; i++)
    {
        refT[i] = groups[c_groupReals * i + 2];
    }
    gmx_ekindata_t ekind(refT, EnsembleTemperatureSetting::Constant, ensembleTemperature, false, 0, 1);
    for (int i = 0; i < ngtc; i++)
    {
        const float* g         = groups + c_groupReals * i;
        ekind.tcstat[i].Th     = g[3];
        ekind.tcstat[i].T      = g[4];
        ekind.tcstat[i].lambda = g[5];
        ekind.tcstat[i].ekinh  = toMatrix(g + 6);
        ekind.tcstat[i].ekinf  = toMatrix(g + 15);
    }
    return ekind;
}

//! options28: tau_p, ref_p (9), compress (9), deform (9).
void fillPressure(t_inputrec* ir, int epc, int epct, int nstpcouple, const float* options28)
{
    auto& p      = ir->pressureCouplingOptions;
    p.epc        = static_cast<PressureCoupling>(epc);
    p.epct       = static_cast<PressureCouplingType>(epct);
    p.nstpcouple = nstpcouple;
    p.tau_p      = options28[0];
    std::memcpy(p.ref_p, options28 + 1, sizeof(tensor));
    std::memcpy(p.compress, options28 + 10, sizeof(tensor));
    std::memcpy(ir->deform, options28 + 19, sizeof(tensor));
}

gmx::ArrayRef<const unsigned short> groupIndex(const unsigned short* index, int natoms)
{
    return index ? gmx::constArrayRefFromArray(index, natoms) : gmx::ArrayRef<const unsigned short>();
}

template<typename F>
int guarded(F&& f)
{
    try
    {
        gmx_omp_nthreads_set(ModuleMultiThread::Update, 1);
        f();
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

} // namespace

extern "C" {

//! calc_pres and calc_temp.
int gmxo_calc_pres(int pbcType, int nwall, const float* box9, const float* ekin9, const float* vir9, float* pres9, float* scalar)
{
    return guarded([&] {
        matrix box;
        std::memcpy(box, box9, sizeof(matrix));
        gmx::Matrix3x3 pres;
        *scalar = gmx::calc_pres(static_cast<PbcType>(pbcType), nwall, box, toMatrix(ekin9), toMatrix(vir9), &pres);
        fromMatrix(pres, pres9);
    });
}

float gmxo_calc_temp(float ekin, float nrdf)
{
    return gmx::calc_temp(ekin, nrdf);
}

//! update_tcouple. Writes lambda of every group back to groups; therm, xi, vxi: ngtc each.
int gmxo_update_tcouple(int etc, int eI, int nsttcouple, double dt, int64_t seed, int64_t step, int ngtc, float* groups, double* therm, double* xi, double* vxi, const double* qinv, int natoms, const unsigned short* cTC, float* v)
{
    return guarded([&] {
        t_inputrec ir;
        ir.eI         = static_cast<IntegrationAlgorithm>(eI);
        ir.etc        = static_cast<TemperatureCoupling>(etc);
        ir.nsttcouple = nsttcouple;
        ir.delta_t    = dt;
        ir.ld_seed    = seed;
        fillGroups(&ir, ngtc, groups);
        gmx_ekindata_t ekind = makeEkinData(ngtc, groups, 300);
        t_state        state;
        state.therm_integral.assign(therm, therm + ngtc);
        state.nosehoover_xi.assign(xi, xi + ngtc);
        state.nosehoover_vxi.assign(vxi, vxi + ngtc);
        state.v.resizeWithPadding(natoms);
        std::memcpy(state.v.data(), v, 3 * sizeof(float) * natoms);
        t_extmass massQ;
        massQ.Qinv.assign(qinv, qinv + ngtc);
        gmx::update_tcouple(step, &ir, &state, &ekind, &massQ, natoms, groupIndex(cTC, natoms));
        for (int i = 0; i < ngtc; i++)
        {
            groups[c_groupReals * i + 5] = ekind.tcstat[i].lambda;
        }
        std::copy(state.therm_integral.begin(), state.therm_integral.end(), therm);
        std::copy(state.nosehoover_xi.begin(), state.nosehoover_xi.end(), xi);
        std::copy(state.nosehoover_vxi.begin(), state.nosehoover_vxi.end(), vxi);
        std::memcpy(v, state.v.data(), 3 * sizeof(float) * natoms);
    });
}

//! update_randomize_velocities; global atom indices are 0, 1, ...
int gmxo_andersen(int massive, double dt, int seed, int64_t step, int ngtc, const float* groups, int natoms, const unsigned short* cTC, const float* invMass, float* v, int* randomized)
{
    return guarded([&] {
        t_inputrec ir;
        ir.eI            = IntegrationAlgorithm::VV;
        ir.etc           = massive ? TemperatureCoupling::AndersenMassive : TemperatureCoupling::Andersen;
        ir.delta_t       = dt;
        ir.andersen_seed = seed;
        fillGroups(&ir, ngtc, groups);
        ir.opts.ngfrz = 1;
        snew(ir.opts.nFreeze, 1);
        clear_mat(ir.deform);
        gmx_ekindata_t ekind = makeEkinData(ngtc, groups, 300);
        gmx::Update    update(ir, ekind, nullptr);
        // As annealing does; it has no effect on this thermostat.
        for (int i = 0; i < ngtc; i++)
        {
            ekind.setCurrentReferenceTemperature(i, 1.5 * ir.opts.ref_t[i]);
        }
        update.update_temperature_constants(ir, ekind);
        *randomized = gmx::update_randomize_velocities(
                &ir, step, nullptr, natoms, groupIndex(cTC, natoms), gmx::constArrayRefFromArray(invMass, natoms),
                gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(v), natoms), &update, nullptr);
    });
}

//! Reference temperature of one annealed group at time t. periodic: 0 or 1.
int gmxo_annealing(int periodic, int npoints, const float* time, const float* temperature, float t, float* result)
{
    return guarded([&] {
        const std::vector<float> group(c_groupReals, 1);
        t_inputrec               ir;
        ir.eI  = IntegrationAlgorithm::MD;
        ir.etc = TemperatureCoupling::VRescale;
        fillGroups(&ir, 1, group.data());
        ir.opts.annealing[0]      = periodic ? SimulatedAnnealing::Periodic : SimulatedAnnealing::Single;
        ir.opts.anneal_npoints[0] = npoints;
        snew(ir.opts.anneal_time[0], npoints);
        snew(ir.opts.anneal_temp[0], npoints);
        std::memcpy(ir.opts.anneal_time[0], time, npoints * sizeof(float));
        std::memcpy(ir.opts.anneal_temp[0], temperature, npoints * sizeof(float));
        ir.opts.ngfrz = 1;
        snew(ir.opts.nFreeze, 1);
        clear_mat(ir.deform);
        gmx_ekindata_t ekind = makeEkinData(1, group.data(), 300);
        gmx::Update    update(ir, ekind, nullptr);
        gmx::update_annealing_target_temp(ir, t, &ekind, &update);
        *result = ekind.currentReferenceTemperature(0);
    });
}

/*! Pressure coupling. operation 0: box_rel of the box (set_box_rel, corrects the box);
 *  1: init_parrinellorahman with dt as the period; 2: update_pcouple_before_coordinates;
 *  3: update_pcouple_after_coordinates. state38: box, box_rel, boxv, pres_prev, veta, unused.
 *  warned: whether the 1% warning was written.
 */
int gmxo_pcouple(int operation, int epc, int epct, int nstpcouple, const float* options28, int64_t step, float dt, int64_t seed, float ensembleTemperature, const float* forceVirial9, const float* constraintVirial9, float* state38, double* baros, float* mu9, float* m9, int ngfrz, const int* nFreeze, const unsigned short* cFreeze, int natoms, float* x, float* v, int* warned)
{
    return guarded([&] {
        t_inputrec ir;
        ir.eI = IntegrationAlgorithm::MD;
        fillPressure(&ir, epc, epct, nstpcouple, options28);
        t_state state;
        std::memcpy(state.box, state38, sizeof(matrix));
        std::memcpy(state.box_rel, state38 + 9, sizeof(matrix));
        std::memcpy(state.boxv, state38 + 18, sizeof(matrix));
        std::memcpy(state.pres_prev, state38 + 27, sizeof(matrix));
        state.veta           = state38[36];
        state.baros_integral = *baros;
        state.x.resizeWithPadding(natoms);
        state.v.resizeWithPadding(natoms);
        std::memcpy(state.x.data(), x, 3 * sizeof(float) * natoms);
        std::memcpy(state.v.data(), v, 3 * sizeof(float) * natoms);
        gmx::Matrix3x3 mu = toMatrix(mu9);
        gmx::Matrix3x3 M  = toMatrix(m9);
        *warned           = 0;
        if (operation == 0)
        {
            set_box_rel(&ir, &state);
        }
        else if (operation == 1)
        {
            gmx::init_parrinellorahman(ir.pressureCouplingOptions, ir.deform, dt, state.box, state.box_rel, state.boxv, &M, &mu);
        }
        else if (operation == 2)
        {
            gmx::StringOutputStream log;
            gmx::LoggerBuilder      builder;
            builder.addTargetStream(gmx::MDLogger::LogLevel::Warning, &log);
            const gmx::LoggerOwner owner = builder.build();
            gmx::update_pcouple_before_coordinates(owner.logger(), step, ir.pressureCouplingOptions, ir.deform, dt, &state, &mu, &M);
            *warned = log.toString().empty() ? 0 : 1;
        }
        else
        {
            matrix pres, forceVirial, constraintVirial;
            std::memcpy(pres, state.pres_prev, sizeof(matrix));
            std::memcpy(forceVirial, forceVirial9, sizeof(matrix));
            std::memcpy(constraintVirial, constraintVirial9, sizeof(matrix));
            t_nrnb nrnb;
            FILE*  log = std::tmpfile();
            gmx::update_pcouple_after_coordinates(
                    log, step, ir.pressureCouplingOptions, seed, ensembleTemperature, reinterpret_cast<const ivec*>(nFreeze),
                    ir.deform, dt, natoms, groupIndex(cFreeze, natoms), pres, forceVirial, constraintVirial, &mu, &state,
                    &nrnb, nullptr, true);
            if (log)
            {
                *warned = std::ftell(log) > 0 ? 1 : 0;
                std::fclose(log);
            }
        }
        std::memcpy(state38, state.box, sizeof(matrix));
        std::memcpy(state38 + 9, state.box_rel, sizeof(matrix));
        std::memcpy(state38 + 18, state.boxv, sizeof(matrix));
        *baros = state.baros_integral;
        fromMatrix(mu, mu9);
        fromMatrix(M, m9);
        std::memcpy(x, state.x.data(), 3 * sizeof(float) * natoms);
        std::memcpy(v, state.v.data(), 3 * sizeof(float) * natoms);
    });
}

/*! init_npt_vars, then trotter_update at `place` when that is not negative, then
 *  NPT_energy. xi and vxi hold ngtc chains of length nh, pxi and pvxi nnhpres.
 *  nhc3: ekinscalef, ekinscaleh, vscale of each group. ekinVirBox27: ekin, virial, box.
 *  masses: Qinv (ngtc * nh), QPinv (nnhpres * nh), Winv. sequences15: 5 * 3 operations.
 */
int gmxo_trotter(int eI, int etc, int epc, int epct, const float* options28, int nsttcouple, double dt, int64_t step, int place, float ensembleTemperature, int ngtc, const float* groups, double* nhc3, int nh, int nnhpres, double* xi, double* vxi, double* pxi, double* pvxi, float* vetaVol0, const float* ekinVirBox27, const float* boxv9, const double* therm, double baros, int natoms, const unsigned short* cTC, const float* invMass, float* v, double* masses, int* sequences15, float* energy)
{
    return guarded([&] {
        t_inputrec ir;
        ir.eI         = static_cast<IntegrationAlgorithm>(eI);
        ir.etc        = static_cast<TemperatureCoupling>(etc);
        ir.nsttcouple = nsttcouple;
        ir.delta_t    = dt;
        ir.pbcType    = PbcType::Xyz;
        ir.ensembleTemperatureSetting = EnsembleTemperatureSetting::Constant;
        ir.ensembleTemperature        = ensembleTemperature;
        fillGroups(&ir, ngtc, groups);
        ir.opts.nhchainlength = nh;
        fillPressure(&ir, epc, epct, nsttcouple, options28);
        gmx_ekindata_t ekind = makeEkinData(ngtc, groups, ensembleTemperature);
        ekind.ekin           = toMatrix(ekinVirBox27);
        for (int i = 0; i < ngtc; i++)
        {
            ekind.tcstat[i].ekinscalef_nhc = nhc3[3 * i];
            ekind.tcstat[i].ekinscaleh_nhc = nhc3[3 * i + 1];
            ekind.tcstat[i].vscale_nhc     = nhc3[3 * i + 2];
        }
        tensor vir;
        std::memcpy(vir, ekinVirBox27 + 9, sizeof(tensor));
        t_state state;
        std::memcpy(state.box, ekinVirBox27 + 18, sizeof(matrix));
        std::memcpy(state.boxv, boxv9, sizeof(matrix));
        state.ngtc          = ngtc;
        state.nnhpres       = nnhpres;
        state.nhchainlength = nh;
        state.nosehoover_xi.assign(xi, xi + ngtc * nh);
        state.nosehoover_vxi.assign(vxi, vxi + ngtc * nh);
        state.nhpres_xi.assign(pxi, pxi + nnhpres * nh);
        state.nhpres_vxi.assign(pvxi, pvxi + nnhpres * nh);
        state.therm_integral.assign(therm, therm + ngtc);
        state.baros_integral = baros;
        state.veta           = vetaVol0[0];
        state.vol0           = vetaVol0[1];
        state.v.resizeWithPadding(natoms);
        std::memcpy(state.v.data(), v, 3 * sizeof(float) * natoms);

        t_extmass  massQ;
        const bool trotter = ir.eI != IntegrationAlgorithm::MD;
        massQ.Winv         = 0;
        auto sequences     = gmx::init_npt_vars(&ir, ekind, &state, &massQ, trotter);
        massQ.Qinv.resize(ngtc * nh);
        for (int i = 0; i < 15; i++)
        {
            sequences15[i] = sequences[static_cast<TrotterSequence>(i / 3)][i % 3];
        }
        if (place >= 0)
        {
            gmx::trotter_update(&ir, step, &ekind, &state, vir, natoms, groupIndex(cTC, natoms),
                                gmx::constArrayRefFromArray(invMass, natoms), &massQ, sequences,
                                static_cast<TrotterSequence>(place));
        }
        *energy = gmx::NPT_energy(ir.pressureCouplingOptions, ir.etc, gmx::constArrayRefFromArray(ir.opts.nrdf, ngtc),
                                  ekind, trotter, &state, &massQ);
        for (int i = 0; i < ngtc; i++)
        {
            nhc3[3 * i]     = ekind.tcstat[i].ekinscalef_nhc;
            nhc3[3 * i + 1] = ekind.tcstat[i].ekinscaleh_nhc;
            nhc3[3 * i + 2] = ekind.tcstat[i].vscale_nhc;
        }
        std::copy(state.nosehoover_xi.begin(), state.nosehoover_xi.end(), xi);
        std::copy(state.nosehoover_vxi.begin(), state.nosehoover_vxi.end(), vxi);
        std::copy(state.nhpres_xi.begin(), state.nhpres_xi.end(), pxi);
        std::copy(state.nhpres_vxi.begin(), state.nhpres_vxi.end(), pvxi);
        vetaVol0[0] = state.veta;
        vetaVol0[1] = state.vol0;
        std::memcpy(v, state.v.data(), 3 * sizeof(float) * natoms);
        massQ.QPinv.resize(nnhpres * nh);
        std::copy(massQ.Qinv.begin(), massQ.Qinv.end(), masses);
        std::copy(massQ.QPinv.begin(), massQ.QPinv.end(), masses + ngtc * nh);
        masses[(ngtc + nnhpres) * nh] = massQ.Winv;
    });
}

} // extern "C"
