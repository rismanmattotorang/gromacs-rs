// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the constraints of a whole system (constr.cpp) of the pinned GROMACS. Same
// rules as gmxo_shim.cpp. constr.cpp is compiled a second time here, so that it uses the
// plain version of LINCS from gmxo_lincs_plain.cpp; its public names are changed.

#include "gmxpre.h"

#include "config.h"

#include "gmxo_plain.h"

#define Constraints PlainConstraints
#define too_many_constraint_warnings plain_too_many_constraint_warnings
#define flexibleConstraintTreatment plain_flexibleConstraintTreatment
#define make_at2con plain_make_at2con
#define hasTriangleConstraints plain_hasTriangleConstraints
#define do_constrain_first plain_do_constrain_first
#define constrain_velocities plain_constrain_velocities
#define constrain_coordinates plain_constrain_coordinates

#include "gromacs/mdlib/constr.cpp"

#include <cstdlib>
#include <memory>

#include "gromacs/fileio/tpxio.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/mdlib/makeconstraints.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/mtop_util.h"

extern "C"
{

//! Changes to the run input file.
struct gmxo_constr_settings
{
    int    algorithm, integrator, pbcType, lincsIter, lincsOrder, shakeSor, fep, noWarnings;
    float  shakeTol, warnAngle, fcStepsize;
    double deltaT, deltaLambda;
};

/*! One object for all calls. calls: for each `what, rmsd, deltaStep, virial, withV` where what is a
 *  ConstraintVariable, or -1 for do_constrain_first; scaling and lambda per call. freezeGroup: per
 *  atom; freeze: 3 per group. For call c, a (positions x), p (xprime or derivative) and v are
 *  the c-th arrays of 3*natoms, changed in place. vir: 9 per call, dhdl, rmsd, ok per call.
 *  Returns 1, 0 without constraints, negative on an exception or if the file does not have natoms
 *  atoms and ntypes types.
 */
int gmxo_constraints(const char* tpr, int natoms, int ntypes, const gmxo_constr_settings* s, int numFreeze, const int* freeze,
                     const unsigned short* freezeGroup, const float* lengthB, const float* massB,
                     int numCalls, const int* calls, const float* scaling, const float* lambda, float setLambda,
                     float* x, float* p, float* v, float* vir, float* dhdl, float* rmsd, int* ok)
{
    try
    {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(tpr, &ir, &state, &mtop);
        if (mtop.natoms != natoms || mtop.ffparams.numTypes() != ntypes)
        {
            return -3;
        }
        ir.eConstrAlg     = static_cast<ConstraintAlgorithm>(s->algorithm);
        ir.eI             = static_cast<IntegrationAlgorithm>(s->integrator);
        ir.pbcType        = static_cast<PbcType>(s->pbcType);
        ir.nLincsIter     = s->lincsIter;
        ir.nProjOrder     = s->lincsOrder;
        ir.bShakeSOR      = s->shakeSor != 0;
        ir.efep           = s->fep ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
        ir.shake_tol      = s->shakeTol;
        ir.LincsWarnAngle = s->warnAngle;
        ir.fc_stepsize    = s->fcStepsize;
        ir.delta_t        = s->deltaT;
        ir.fepvals->delta_lambda = s->deltaLambda;
        const auto nFreeze = std::make_unique<ivec[]>(numFreeze);
        for (int i = 0; i < 3 * numFreeze; i++)
        {
            nFreeze[i / 3][i % 3] = freeze[i];
        }
        ivec* const ownFreeze = ir.opts.nFreeze;
        const int   ownGroups = ir.opts.ngfrz;
        // Perturbed lengths: a factor for each type, on top of the lengths of the file.
        for (int i = 0; i < mtop.ffparams.numTypes(); i++)
        {
            if (mtop.ffparams.functype[i] == InteractionFunction::Constraints
                || mtop.ffparams.functype[i] == InteractionFunction::ConstraintsNoCoupling)
            {
                mtop.ffparams.iparams[i].constr.dB *= lengthB[i];
                if (lengthB[i] == 0)
                {
                    mtop.ffparams.iparams[i].constr.dA = 0;
                }
            }
        }
        const int          n = mtop.natoms;
        std::vector<float> mass(n), invmass(n);
        bool               massPerturbed = false;
        for (gmx_moltype_t& molt : mtop.moltype)
        {
            if (molt.ilist[InteractionFunction::SETTLE].empty())
            {
                for (int i = 0; i < molt.atoms.nr; i++)
                {
                    molt.atoms.atom[i].mB *= massB[i];
                    massPerturbed = massPerturbed || molt.atoms.atom[i].mB != molt.atoms.atom[i].m;
                }
            }
        }
        int i = 0;
        for (const gmx_molblock_t& block : mtop.molblock)
        {
            for (int mol = 0; mol < block.nmol; mol++)
            {
                const t_atoms& atoms = mtop.moltype[block.type].atoms;
                for (int a = 0; a < atoms.nr; a++, i++)
                {
                    mass[i]    = (1.0F - setLambda) * atoms.atom[a].m + setLambda * atoms.atom[a].mB;
                    invmass[i] = mass[i] == 0 ? 0 : 1.0F / mass[i];
                }
            }
        }

        FILE*              log = std::fopen("/dev/null", "w");
        const gmx::MpiComm comm{ gmx::MpiComm::SingleRank{} };
        t_nrnb             nrnb;
        // SETTLE reads it when it is set up. It stays: programs that call this function want the
        // plain code only.
        setenv("GMX_DISABLE_SIMD_KERNELS", "1", 1);
        setenv("GMX_SUPPRESS_DUMP", "1", 1);
        // Without warnings SHAKE does not print the constraints that failed: for velocities it
        // would read an empty list (F-75).
        setenv("GMX_MAXCONSTRWARN", s->noWarnings != 0 ? "-1" : "999", 1);
        gmx_omp_nthreads_set(ModuleMultiThread::Lincs, 1);
        gmx_omp_nthreads_set(ModuleMultiThread::Settle, 1);
        gmx_omp_nthreads_set(ModuleMultiThread::Update, 1);
        std::unique_ptr<gmx::Constraints> constr = gmx::makeConstraints(
                mtop, ir, nullptr, false, false, log, comm, nullptr, false, massPerturbed, nullptr, &nrnb, nullptr, true, nullptr);
        int result = 0;
        if (constr)
        {
            ir.opts.nFreeze = nFreeze.get();
            ir.opts.ngfrz   = numFreeze;
            gmx_localtop_t top(mtop.ffparams);
            gmx_mtop_generate_local_top(mtop, &top, s->fep != 0);
            constr->setConstraints(&top,
                                   n,
                                   n,
                                   mass,
                                   invmass,
                                   setLambda,
                                   numFreeze > 0 ? gmx::constArrayRefFromArray(freezeGroup, n)
                                                 : gmx::ArrayRef<const unsigned short>());
            const size_t bytes = 3 * sizeof(float) * n;
            for (int c = 0; c < numCalls; c++)
            {
                const int*                   call = calls + 5 * c;
                gmx::PaddedVector<gmx::RVec> xx(n), pp(n), vv(n);
                std::memcpy(static_cast<void*>(xx.data()), x + 3 * n * c, bytes);
                std::memcpy(static_cast<void*>(pp.data()), p + 3 * n * c, bytes);
                std::memcpy(static_cast<void*>(vv.data()), v + 3 * n * c, bytes);
                tensor virial = { { 0 } };
                if (call[0] < 0)
                {
                    gmx::do_constrain_first(
                            log, constr.get(), ir, n, xx.arrayRefWithPadding(), vv.arrayRefWithPadding(), state.box, lambda[c]);
                }
                else
                {
                    const auto what = static_cast<gmx::ConstraintVariable>(call[0]);
                    const bool isX  = what == gmx::ConstraintVariable::Positions;
                    ok[c] = constr->apply(call[1] != 0,
                                          0,
                                          call[2],
                                          scaling[c],
                                          xx.arrayRefWithPadding(),
                                          pp.arrayRefWithPadding(),
                                          isX ? gmx::ArrayRef<gmx::RVec>() : pp.arrayRefWithPadding().unpaddedArrayRef(),
                                          state.box,
                                          lambda[c],
                                          &dhdl[c],
                                          isX && call[4] ? vv.arrayRefWithPadding() : gmx::ArrayRefWithPadding<gmx::RVec>(),
                                          call[3] != 0,
                                          virial,
                                          what);
                }
                rmsd[c] = constr->rmsd();
                std::memcpy(vir + 9 * c, virial, sizeof(virial));
                std::memcpy(x + 3 * n * c, xx.data(), bytes);
                std::memcpy(p + 3 * n * c, pp.data(), bytes);
                std::memcpy(v + 3 * n * c, vv.data(), bytes);
            }
            ir.opts.nFreeze = ownFreeze;
            ir.opts.ngfrz   = ownGroups;
            result          = 1;
        }
        constr.reset();
        std::fclose(log);
        return result;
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
