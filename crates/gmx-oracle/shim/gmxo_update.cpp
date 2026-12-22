// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the integrators other than leap-frog, kinetic energy, removal of
// centre-of-mass motion, box deformation and virial of the pinned GROMACS. Same rules as
// gmxo_shim.cpp.

#include "gmxpre.h"

#include <cstdio>
#include <cstring>

#include <memory>
#include <vector>

#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/math/arrayrefwithpadding.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/mdlib/boxdeformation.h"
#include "gromacs/mdlib/calcvir.h"
#include "gromacs/mdlib/constr.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/makeconstraints.h"
#include "gromacs/mdlib/md_support.h"
#include "gromacs/mdlib/simulationsignal.h"
#include "gromacs/mdlib/update.h"
#include "gromacs/mdlib/vcm.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/forcerec.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/mdatoms.h"
#include "gromacs/mdtypes/observablesreducer.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/mtop_util.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/vec.h"

namespace
{

template<typename T>
gmx::ArrayRef<const T> view(const T* p, int n)
{
    return p ? gmx::constArrayRefFromArray(p, n) : gmx::ArrayRef<const T>();
}

gmx::ArrayRef<const gmx::RVec> rvecs(const float* p, int n)
{
    return gmx::constArrayRefFromArray(reinterpret_cast<const gmx::RVec*>(p), n);
}

//! A topology without atoms, enough for the constructors that loop over molecules.
void fillEmptyTopology(gmx_mtop_t* mtop)
{
    mtop->moltype.resize(1);
    mtop->molblock.resize(1);
    mtop->molblock[0].type = 0;
    mtop->molblock[0].nmol = 1;
}

template<typename F>
int guarded(F&& f)
{
    try
    {
        gmx_omp_nthreads_set(ModuleMultiThread::Update, 1);
        gmx_omp_nthreads_set(ModuleMultiThread::Default, 1);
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

//! Options per temperature group; the destructor of t_inputrec frees the arrays.
void fillTemperatureGroups(t_inputrec* ir, int ngtc, const float* nrdf, const float* tauT)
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
        ir->opts.nrdf[i]  = nrdf[i];
        ir->opts.tau_t[i] = tauT ? tauT[i] : 0;
    }
}

} // namespace

extern "C" {

//! Everything Update reads; matches `UpdateRaw` in src/update.rs.
struct GmxoUpdate
{
    int                   integrator; // IntegrationAlgorithm: 0 md, 3 bd, 9 sd, 10 md-vv
    int                   part;       // 0 velocities, 1 positions
    int                   etc;
    int                   epc;
    int                   nstpcouple;
    int                   constraints; // sd: both stages
    int                   natoms;
    int                   ngtc;
    int                   ngfrz;
    int                   ngacc;
    int                   deformed; // md: use deform9 and momentum4
    double                dt;
    int64_t               step;
    int64_t               seed;
    float                 bdFric;
    float                 veta;
    const float*          nrdf;
    const float*          tauT;
    const float*          refT;
    const float*          lambda;
    const int*            nFreeze;      // 3 per group
    const float*          acceleration; // 3 per group
    const unsigned short* cTC;
    const unsigned short* cFREEZE;
    const unsigned short* cACC;
    const unsigned char*  shells;
    const float*          invMass;
    const float*          invMassPerDim;
    const float*          box9;
    const float*          prM9;
    const float*          deform9;
    const double*         momentum4;
};

/*! One update. On return xprime holds the new positions; with `finish`, x those after
 *  finish_update; `moved`, if not null, replaces the new positions before that, as
 *  constraints would. With `virialOnly`, update_for_constraint_virial. */
int gmxo_update(const GmxoUpdate* p, int finish, int virialOnly, float* x, float* v, const float* f, float* xprime, const float* moved)
{
    return guarded([&] {
        const int  n = p->natoms;
        t_inputrec ir;
        ir.eI                                 = static_cast<IntegrationAlgorithm>(p->integrator);
        ir.delta_t                            = p->dt;
        ir.etc                                = static_cast<TemperatureCoupling>(p->etc);
        ir.pressureCouplingOptions.epc        = static_cast<PressureCoupling>(p->epc);
        ir.pressureCouplingOptions.nstpcouple = p->nstpcouple;
        ir.nsttcouple                         = 1;
        ir.ld_seed                            = p->seed;
        ir.bd_fric                            = p->bdFric;
        ir.cos_accel                          = 0;
        ir.useConstantAcceleration            = false;
        ir.pbcType                            = PbcType::No;
        fillTemperatureGroups(&ir, p->ngtc, p->nrdf, p->tauT);
        ir.opts.ngfrz = p->ngfrz;
        snew(ir.opts.nFreeze, p->ngfrz);
        for (int i = 0; i < 3 * p->ngfrz; i++)
        {
            ir.opts.nFreeze[i / 3][i % 3] = p->nFreeze[i];
        }
        ir.opts.acceleration.resize(p->ngacc);
        std::memcpy(ir.opts.acceleration.data(), p->acceleration, 3 * sizeof(float) * p->ngacc);
        clear_mat(ir.deform);
        if (p->deformed)
        {
            std::memcpy(ir.deform, p->deform9, sizeof(matrix));
        }

        gmx_ekindata_t ekind(view(p->refT, p->ngtc), EnsembleTemperatureSetting::NotAvailable, 0, p->deformed != 0, 0, 1);
        for (int i = 0; i < p->ngtc; i++)
        {
            ekind.tcstat[i].lambda = p->lambda[i];
        }
        if (p->deformed)
        {
            auto& m = ekind.systemMomenta->momentumHalfStep;
            m.momentum = { p->momentum4[0], p->momentum4[1], p->momentum4[2] };
            m.mass     = p->momentum4[3];
        }

        gmx::Update update(ir, ekind, nullptr);
        update.updateAfterPartition(n, view(p->cFREEZE, n), view(p->cTC, n), view(p->cACC, n));

        t_state state;
        state.x.resizeWithPadding(n);
        state.v.resizeWithPadding(n);
        std::memcpy(state.x.data(), x, 3 * sizeof(float) * n);
        std::memcpy(state.v.data(), v, 3 * sizeof(float) * n);
        std::memcpy(state.box, p->box9, sizeof(matrix));
        state.veta = p->veta;
        state.nosehoover_vxi.assign(p->ngtc, 0);
        gmx::PaddedVector<gmx::RVec> fp(n);
        std::memcpy(fp.data(), f, 3 * sizeof(float) * n);
        std::vector<real, gmx::AlignedAllocator<real>> invMass(n + 64, 0);
        std::memcpy(invMass.data(), p->invMass, sizeof(float) * n);
        const auto                invMassRef = gmx::constArrayRefFromArray(invMass.data(), n);
        std::vector<ParticleType> ptype(n, ParticleType::Atom);
        for (int i = 0; i < n; i++)
        {
            if (p->shells && p->shells[i])
            {
                ptype[i] = ParticleType::Shell;
            }
        }
        gmx::Matrix3x3 M;
        for (int i = 0; i < 9; i++)
        {
            M(i / 3, i % 3) = p->prM9[i];
        }
        if (virialOnly)
        {
            update.update_for_constraint_virial(ir, n, invMassRef, rvecs(p->invMassPerDim, n), state, fp.constArrayRefWithPadding(), ekind);
        }
        else
        {
            update.update_coords(ir, p->step, n, ptype, invMassRef, rvecs(p->invMassPerDim, n), &state,
                                 fp.constArrayRefWithPadding(), nullptr, &ekind, M,
                                 p->part == 0 && EI_VV(ir.eI) ? etrtVELOCITY1 : etrtPOSITION, nullptr, p->constraints != 0);
            if (ir.eI == IntegrationAlgorithm::SD1 && p->constraints)
            {
                // A constraint object without constraints: only the update remains.
                gmx_mtop_t                                   mtop;
                gmx::MpiComm                                 comm{ gmx::MpiComm::SingleRank{} };
                t_nrnb                                       nrnb;
                std::unique_ptr<gmx::Constraints>            constr =
                        std::make_unique<gmx::Constraints::CreationHelper>(
                                mtop, ir, nullptr, nullptr, comm, nullptr, false, false, nullptr, &nrnb, nullptr, false, nullptr, 0, 0);
                gmx_localtop_t top(mtop.ffparams);
                constr->setConstraints(&top, n, n, {}, {}, 0, {});
                real dvdl = 0;
                update.update_sd_second_half(ir, p->step, &dvdl, n, ptype, invMassRef, &state, nullptr, &nrnb, nullptr, constr.get(), false, false);
            }
        }
        std::memcpy(v, state.v.data(), 3 * sizeof(float) * n);
        std::memcpy(xprime, update.xp()->data(), 3 * sizeof(float) * n);
        if (finish)
        {
            if (moved)
            {
                std::memcpy(update.xp()->data(), moved, 3 * sizeof(float) * n);
            }
            update.finish_update(ir, n, &state, nullptr, p->constraints != 0);
            std::memcpy(x, state.x.data(), 3 * sizeof(float) * n);
        }
    });
}

/*! compute_globals: kinetic energy, temperature, pressure and optionally the momentum of
 *  the centre of mass. groups: per group nrdf, T, Th (3 out), ekinh, ekinh_old, ekinf (27),
 *  as real; scale2: per group ekinscalef_nhc, ekinscaleh_nhc. total: dekindl,
 *  dekindl_old, mvcos, vcos (in and out), T, Ekin, dvdl, P (out). momenta12: half, old
 *  half and full step, 3 + 1 each. flow: 0 none, 1 cosine (amplitude vcos), 2 deform. */
int gmxo_globals(int integrator, int flow, int scaleEkin, int readEkin, int needOldReduction, const float* deform9, const float* box9, int ngtc, float* groups30, double* scale2, float* total8, double* momenta12, int natoms, const unsigned short* cTC, const float* mass, const float* massA, const float* massB, const unsigned char* perturbed, const float* x, const float* v, const float* forceVir9, const float* shakeVir9, float* ekin9, float* pres9)
{
    return guarded([&] {
        constexpr int      c_stride = 30;
        t_inputrec         ir;
        std::vector<float> nrdf(ngtc);
        for (int i = 0; i < ngtc; i++)
        {
            nrdf[i] = groups30[c_stride * i];
        }
        ir.eI        = static_cast<IntegrationAlgorithm>(integrator);
        ir.cos_accel = flow == 1 ? 1 : 0;
        ir.init_step = 0;
        fillTemperatureGroups(&ir, ngtc, nrdf.data(), nullptr);
        clear_mat(ir.deform);
        if (flow == 2)
        {
            std::memcpy(ir.deform, deform9, sizeof(matrix));
        }
        std::vector<real> refT(ngtc, 300);
        gmx_ekindata_t    ekind(refT, EnsembleTemperatureSetting::NotAvailable, 0, flow == 2, ir.cos_accel, 1);
        ekind.cosacc.cos_accel = ir.cos_accel;
        auto matrices          = [&](int g) {
            auto& t = ekind.tcstat[g];
            return std::array<gmx::Matrix3x3*, 3>{ &t.ekinh, &t.ekinh_old, &t.ekinf };
        };
        for (int g = 0; g < ngtc; g++)
        {
            for (int i = 0; i < 27; i++)
            {
                (*matrices(g)[i / 9])(i % 9 / 3, i % 3) = groups30[c_stride * g + 3 + i];
            }
            ekind.tcstat[g].ekinscalef_nhc = scale2[2 * g];
            ekind.tcstat[g].ekinscaleh_nhc = scale2[2 * g + 1];
        }
        ekind.dekindl             = total8[0];
        ekind.dekindl_old         = total8[1];
        ekind.cosacc.mvcos        = total8[2];
        ekind.cosacc.vcos         = total8[3];
        ekind.needToReduceEkinhOld = needOldReduction != 0;
        ekind.lastComputeGlobalsStep = 4;
        if (flow == 2)
        {
            std::memcpy(ekind.systemMomenta->momentumHalfStep.bufferPtr(), momenta12, 4 * sizeof(double));
            std::memcpy(ekind.systemMomenta->momentumOldHalfStep.bufferPtr(), momenta12 + 4, 4 * sizeof(double));
            std::memcpy(ekind.systemMomenta->momentumFullStep.bufferPtr(), momenta12 + 8, 4 * sizeof(double));
        }

        gmx_mtop_t mtop;
        fillEmptyTopology(&mtop);
        gmx::MDAtoms md(mtop, ir, false, false, nullptr);
        md.numHomeAtoms = natoms;
        md.massT.assign(mass, mass + natoms);
        md.massA.assign(massA, massA + natoms);
        md.massB.assign(massB, massB + natoms);
        md.tmass = 0;
        for (int i = 0; i < natoms; i++)
        {
            md.tmass += mass[i];
        }
        if (perturbed)
        {
            md.nPerturbed     = 1;
            md.nMassPerturbed = 1;
            md.bPerturbed.resize(natoms);
            for (int i = 0; i < natoms; i++)
            {
                md.bPerturbed[i] = perturbed[i] != 0;
            }
        }
        if (cTC)
        {
            md.cTC.resize(natoms);
            std::copy(cTC, cTC + natoms, md.cTC.begin());
        }

        t_forcerec fr(gmx::HostAllocationPolicy{});
        fr.haveBoxDeformation = flow == 2;
        fr.pbcType            = PbcType::Xyz;
        t_nrnb                          nrnb;
        gmx_enerdata_t                  enerd(1, nullptr);
        gmx::MpiComm                    comm{ gmx::MpiComm::SingleRank{} };
        gmx::SimulationSignaller        signaller(nullptr, nullptr, nullptr, false, false);
        gmx::ObservablesReducerBuilder  builder;
        gmx::ObservablesReducer         reducer = builder.build();
        tensor                          forceVir, shakeVir, totalVir, pres;
        std::memcpy(forceVir, forceVir9, sizeof(tensor));
        std::memcpy(shakeVir, shakeVir9, sizeof(tensor));
        clear_mat(pres);
        matrix box;
        std::memcpy(box, box9, sizeof(matrix));
        compute_globals(nullptr, comm, &ir, &fr, &ekind, rvecs(x, natoms), rvecs(v, natoms), box, md, &nrnb, nullptr, nullptr,
                        &enerd, forceVir, shakeVir, totalVir, pres, &signaller, box,
                        CGLO_GSTAT | CGLO_ENERGY | CGLO_TEMPERATURE | CGLO_PRESSURE | (scaleEkin ? CGLO_SCALEEKIN : 0) | (readEkin ? CGLO_READEKIN : 0), 5, &reducer);

        for (int g = 0; g < ngtc; g++)
        {
            for (int i = 0; i < 27; i++)
            {
                groups30[c_stride * g + 3 + i] = (*matrices(g)[i / 9])(i % 9 / 3, i % 3);
            }
            groups30[c_stride * g + 1] = ekind.tcstat[g].T;
            groups30[c_stride * g + 2] = ekind.tcstat[g].Th;
            scale2[2 * g]              = ekind.tcstat[g].ekinscalef_nhc;
            scale2[2 * g + 1]          = ekind.tcstat[g].ekinscaleh_nhc;
        }
        total8[0] = ekind.dekindl;
        total8[1] = ekind.dekindl_old;
        total8[2] = ekind.cosacc.mvcos;
        total8[3] = ekind.cosacc.vcos;
        total8[4] = enerd.term[InteractionFunction::Temperature];
        total8[5] = enerd.term[InteractionFunction::KineticEnergy];
        total8[6] = enerd.dvdl_lin[FreeEnergyPerturbationCouplingType::Mass];
        total8[7] = enerd.term[InteractionFunction::Pressure];
        if (flow == 2)
        {
            std::memcpy(momenta12, ekind.systemMomenta->momentumHalfStep.bufferPtr(), 4 * sizeof(double));
            std::memcpy(momenta12 + 4, ekind.systemMomenta->momentumOldHalfStep.bufferPtr(), 4 * sizeof(double));
            std::memcpy(momenta12 + 8, ekind.systemMomenta->momentumFullStep.bufferPtr(), 4 * sizeof(double));
        }
        for (int i = 0; i < 9; i++)
        {
            ekin9[i] = ekind.ekin(i / 3, i % 3);
        }
        std::memcpy(pres9, pres, sizeof(tensor));
    });
}

/*! calc_vcm_grp and process_and_stopcm_grp. groups26 receives per group (without the rest
 *  group) ndf, mass, p, v, x, j, w, i (3 + 3 + 3 + 3 + 3 + 9), 26 reals. warnings receives
 *  the numbers of the two kinds of messages. */
int gmxo_com(int mode, int pbcType, int nwall, int nstcomm, double dt, int ngroups, int natoms, const unsigned char* groupOfAtom, const unsigned short* cVCM, int ngfrz, const int* nFreeze, const unsigned short* cFREEZE, const float* mass, int haveX, float* x, float* v, float* groups26, int* warnings)
{
    return guarded([&] {
        t_inputrec ir;
        ir.eI        = IntegrationAlgorithm::MD;
        ir.nstcomm   = nstcomm;
        ir.comm_mode = static_cast<ComRemovalAlgorithm>(mode);
        ir.delta_t   = dt;
        ir.pbcType   = static_cast<PbcType>(pbcType);
        ir.nwall     = nwall;
        snew(ir.opts.nFreeze, ngfrz);
        ir.opts.ngfrz = ngfrz;
        for (int i = 0; i < 3 * ngfrz; i++)
        {
            ir.opts.nFreeze[i / 3][i % 3] = nFreeze[i];
        }
        SimulationGroups groups;
        char             name[]  = "group";
        char*            namePtr = name;
        groups.groupNames.push_back(&namePtr);
        const auto type = SimulationAtomGroupType::MassCenterVelocityRemoval;
        groups.groups[type].assign(ngroups, 0);
        groups.groupNumbers[type].assign(groupOfAtom, groupOfAtom + natoms);
        t_vcm vcm(groups, ir, natoms);

        gmx_mtop_t mtop;
        fillEmptyTopology(&mtop);
        gmx::MDAtoms md(mtop, ir, false, false, nullptr);
        md.numHomeAtoms = natoms;
        md.massT.assign(mass, mass + natoms);
        if (cVCM)
        {
            md.cVCM.assign(cVCM, cVCM + natoms);
        }
        if (cFREEZE)
        {
            md.cFREEZE.assign(cFREEZE, cFREEZE + natoms);
        }
        auto xRef = haveX ? gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(x), natoms) : gmx::ArrayRef<gmx::RVec>();
        auto vRef = gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(v), natoms);
        calc_vcm_grp(md, xRef, vRef, &vcm);
        FILE* log = std::tmpfile();
        process_and_stopcm_grp(log, &vcm, md, xRef, vRef);
        warnings[0] = warnings[1] = 0;
        if (log)
        {
            std::rewind(log);
            char line[1024];
            while (std::fgets(line, sizeof(line), log))
            {
                warnings[0] += std::strncmp(line, "Large VCM", 9) == 0;
                warnings[1] += std::strstr(line, "Ekrot") != nullptr;
            }
            std::fclose(log);
        }
        if (vcm.mode == ComRemovalAlgorithm::No)
        {
            return;
        }
        for (int g = 0; g < ngroups; g++)
        {
            float* out = groups26 + 26 * g;
            out[0]     = vcm.group_ndf[g];
            out[1]     = vcm.group_mass[g];
            std::memcpy(out + 2, vcm.group_p[g], sizeof(rvec));
            std::memcpy(out + 5, vcm.group_v[g], sizeof(rvec));
            if (vcm.mode == ComRemovalAlgorithm::Angular)
            {
                std::memcpy(out + 8, vcm.group_x[g], sizeof(rvec));
                std::memcpy(out + 11, vcm.group_j[g], sizeof(rvec));
                std::memcpy(out + 14, vcm.group_w[g], sizeof(rvec));
                std::memcpy(out + 17, vcm.group_i[g], sizeof(tensor));
            }
        }
    });
}

//! BoxDeformation::apply.
int gmxo_deform_box(double dt, int64_t initStep, const float* deform9, const float* reference9, float* box9, int64_t step)
{
    return guarded([&] {
        gmx::Matrix3x3 deform, reference, box;
        for (int i = 0; i < 9; i++)
        {
            deform(i / 3, i % 3)    = deform9[i];
            reference(i / 3, i % 3) = reference9[i];
            box(i / 3, i % 3)       = box9[i];
        }
        gmx::BoxDeformation(dt, initStep, deform, reference).apply(&box, step);
        for (int i = 0; i < 9; i++)
        {
            box9[i] = box(i / 3, i % 3);
        }
    });
}

//! calc_vir on one thread.
int gmxo_calc_vir(int n, const float* x, const float* f, int screw, const float* box9, float* vir9)
{
    return guarded([&] {
        gmx_omp_nthreads_set(ModuleMultiThread::Default, 1);
        calc_vir(n, reinterpret_cast<const rvec*>(x), reinterpret_cast<const rvec*>(f), reinterpret_cast<rvec*>(vir9), screw != 0,
                 reinterpret_cast<const rvec*>(box9));
    });
}

} // extern "C"
