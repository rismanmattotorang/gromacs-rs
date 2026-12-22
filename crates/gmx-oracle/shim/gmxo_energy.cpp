// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the energy bookkeeping of the pinned GROMACS (EnergyOutput, gmx_enerdata_t).
// Same rules as gmxo_shim.cpp. Results go to files, as mdrun writes them, or come back as
// text with the bits of floating-point values.

#include "gmxpre.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <algorithm>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "gromacs/fileio/enxio.h"
#include "gromacs/fileio/gmxfio.h"
#include "gromacs/fileio/oenv.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdlib/constr.h"
#include "gromacs/mdlib/enerdata_utils.h"
#include "gromacs/mdlib/energyoutput.h"
#include "gromacs/mdlib/freeenergyparameters.h"
#include "gromacs/mdlib/makeconstraints.h"
#include "gromacs/mdrunutility/handlerestart.h"
#include "gromacs/mdrunutility/mdmodulesnotifiers.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/energyhistory.h"
#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/mpicomm.h"
#include "gromacs/utility/programcontext.h"

extern "C"
{
//! Changes to the parameters of the run input file, and the options.
struct gmxo_energy_settings
{
    int   integrator, etc, epc, printNhChains, nhChainLength;
    int   coulombType, vdwType, ewaldGeometry, dispersionCorrection;
    int   efep, separateDhdlFile, dhHistSize, dhdlPrintEnergy, dhdlDerivatives, initFepState;
    int   nstenergy, nstcalcenergy, isRerun, sharedState, xvgFormat, simulatedTempering;
    int   lambdaStart, lambdaStop, separateMask;
    float epsilonSurface, cosAccel;
    float refP[9], compress[9], deform[9];
    double initLambda, deltaLambda, dhHistSpacing;
};

//! One step. Bits of what: 1 has energies, 2 sum, 4 dhdl, 8 frame, 16 energies in the frame, 32 log, 64 history, 128 restore.
struct gmxo_energy_step
{
    int           what, fepState, numDisre;
    float         totalMass, vcos;
    float         box[9], boxv[9], virial[9], pressure[9], dipole[3];
    double        time;
    int64_t       step;
    const float * term, *pairs, *temperatures, *scaling, *disre;
    const double *foreign, *xi, *vxi;
};
}

namespace
{

class Text
{
public:
    std::string s;
    Text&       operator()(const char* name)
    {
        s += (s.empty() ? "" : "\n");
        s += name;
        return *this;
    }
    Text& operator<<(int64_t v)
    {
        s += ' ' + std::to_string(v);
        return *this;
    }
    Text& operator<<(float v)
    {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        char buf[16];
        std::snprintf(buf, sizeof(buf), " %08" PRIx32, bits);
        s += buf;
        return *this;
    }
    Text& operator<<(double v)
    {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        char buf[24];
        std::snprintf(buf, sizeof(buf), " %016" PRIx64, bits);
        s += buf;
        return *this;
    }
    template<typename T>
    Text& operator<<(const std::vector<T>& v)
    {
        for (const T& x : v)
        {
            *this << x;
        }
        return *this;
    }
};

int give(const std::string& s, char* out, int cap)
{
    if (static_cast<int64_t>(s.size()) <= cap)
    {
        std::memcpy(out, s.data(), s.size());
    }
    return static_cast<int>(s.size());
}

void setMatrix(matrix to, const float* from)
{
    std::memcpy(to, from, 9 * sizeof(float));
}

void apply(t_inputrec* ir, const gmxo_energy_settings& s)
{
    ir->eI                          = static_cast<IntegrationAlgorithm>(s.integrator);
    ir->etc                         = static_cast<TemperatureCoupling>(s.etc);
    ir->pressureCouplingOptions.epc = static_cast<PressureCoupling>(s.epc);
    ir->bPrintNHChains              = s.printNhChains != 0;
    ir->opts.nhchainlength          = s.nhChainLength;
    ir->coulombtype                 = static_cast<CoulombInteractionType>(s.coulombType);
    ir->vdwtype                     = static_cast<VanDerWaalsType>(s.vdwType);
    ir->ewald_geometry              = static_cast<EwaldGeometry>(s.ewaldGeometry);
    ir->eDispCorr                   = static_cast<DispersionCorrectionType>(s.dispersionCorrection);
    ir->efep                        = static_cast<FreeEnergyPerturbationType>(s.efep);
    ir->fepvals->separate_dhdl_file = static_cast<SeparateDhdlFile>(s.separateDhdlFile);
    ir->fepvals->dh_hist_size       = s.dhHistSize;
    ir->fepvals->dh_hist_spacing    = s.dhHistSpacing;
    ir->fepvals->edHdLPrintEnergy   = static_cast<FreeEnergyPrintEnergy>(s.dhdlPrintEnergy);
    ir->fepvals->dhdl_derivatives   = static_cast<DhDlDerivativeCalculation>(s.dhdlDerivatives);
    ir->fepvals->init_fep_state     = s.initFepState;
    ir->fepvals->lambda_start_n     = s.lambdaStart;
    ir->fepvals->lambda_stop_n      = s.lambdaStop;
    for (auto i : gmx::EnumerationWrapper<FreeEnergyPerturbationCouplingType>{})
    {
        ir->fepvals->separate_dvdl[i] = (s.separateMask & (1 << static_cast<int>(i))) != 0;
    }
    ir->fepvals->init_lambda_without_states = s.initLambda;
    ir->fepvals->delta_lambda               = s.deltaLambda;
    ir->outputControl.nstenergy             = s.nstenergy;
    ir->outputControl.nstcalcenergy         = s.nstcalcenergy;
    ir->epsilon_surface                     = s.epsilonSurface;
    ir->cos_accel                           = s.cosAccel;
    setMatrix(ir->pressureCouplingOptions.ref_p, s.refP);
    setMatrix(ir->pressureCouplingOptions.compress, s.compress);
    setMatrix(ir->deform, s.deform);
    ir->bSimTemp = s.simulatedTempering != 0;
    if (ir->bSimTemp)
    {
        ir->simtempvals->temperatures.clear();
        for (int i = 0; i < ir->fepvals->n_lambda; i++)
        {
            ir->simtempvals->temperatures.push_back(300.0F + 12.5F * i);
        }
    }
}

void putHistory(Text* t, const energyhistory_t& h)
{
    (*t)("history") << h.nsteps << h.nsum << h.nsteps_sim << h.nsum_sim;
    (*t)("sum_sq_dev") << h.ener_sumSqDev;
    (*t)("sum") << h.ener_sum;
    (*t)("sum_sim") << h.ener_sum_sim;
    if (h.deltaHForeignLambdas)
    {
        (*t)("delta_h") << h.deltaHForeignLambdas->start_time << h.deltaHForeignLambdas->start_lambda;
        for (const std::vector<real>& dh : h.deltaHForeignLambdas->dh)
        {
            (*t)("dh") << dh;
        }
    }
}

} // namespace

extern "C"
{

/*! Runs EnergyOutput over the steps: writes edr, dhdl (when not null) and log, and returns the
 *  histories as text.
 */
int gmxo_energy_run(const char*                 tpr,
                    const gmxo_energy_settings* settings,
                    const gmxo_energy_step*     steps,
                    int                         numSteps,
                    const char*                 edr,
                    const char*                 dhdl,
                    const char*                 logFile,
                    char*                       out,
                    int                         cap)
{
    try
    {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(tpr, &ir, &state, &mtop);
        // Before the changes: there are no constraints for all of them. Only the deviation is
        // asked for, which is zero.
        const gmx::MpiComm                comm{ gmx::MpiComm::SingleRank{} };
        std::unique_ptr<gmx::Constraints> constraints = gmx::makeConstraints(
                mtop, ir, nullptr, false, false, nullptr, comm, nullptr, false, false, nullptr, nullptr, nullptr, false, nullptr);
        apply(&ir, *settings);

        gmx_output_env_t* oenv;
        output_env_init(&oenv,
                        gmx::getProgramContext(),
                        gmx::TimeUnit::Picoseconds,
                        FALSE,
                        static_cast<XvgFormat>(settings->xvgFormat),
                        0);
        FILE*       dhdlFile = dhdl != nullptr ? open_dhdl(dhdl, &ir, oenv) : nullptr;
        FILE*       log      = std::fopen(logFile, "w");
        ener_file_t ener     = open_enx(edr, "w");

        const gmx::MDModulesNotifiers notifiers;
        auto make = [&](ener_file_t file, gmx::StartingBehavior starting) {
            return std::make_unique<gmx::EnergyOutput>(file,
                                                       mtop,
                                                       ir,
                                                       nullptr,
                                                       dhdlFile,
                                                       settings->isRerun != 0,
                                                       starting,
                                                       settings->sharedState != 0,
                                                       notifiers);
        };
        auto output = make(ener, gmx::StartingBehavior::NewSimulation);

        const int numGroups =
                mtop.groups.groups[SimulationAtomGroupType::EnergyOutput].size();
        const int numTc = mtop.groups.groups[SimulationAtomGroupType::TemperatureCoupling].size();
        const std::vector<real> refT(numTc, 300.0F);
        energyhistory_t         history;
        Text                    text;
        for (int i = 0; i < numSteps; i++)
        {
            const gmxo_energy_step& s = steps[i];
            if (s.what & 1)
            {
                gmx_enerdata_t enerd(numGroups, &ir.fepvals->all_lambda);
                std::copy_n(s.term, enerd.term.size(), enerd.term.begin());
                int k = 0;
                for (auto& pairs : enerd.grpp.energyGroupPairTerms)
                {
                    for (real& e : pairs)
                    {
                        e = s.pairs[k++];
                    }
                }
                for (int l = 0; l <= enerd.foreignLambdaTerms.numLambdas(); l++)
                {
                    enerd.foreignLambdaTerms.accumulate(
                            l, s.foreign[l], gmx::EnumerationArray<FreeEnergyPerturbationCouplingType, real>());
                }
                gmx_ekindata_t ekind(
                        refT, EnsembleTemperatureSetting::NotAvailable, -1, false, settings->cosAccel, 1);
                for (int g = 0; g < numTc; g++)
                {
                    ekind.tcstat[g].T      = s.temperatures[g];
                    ekind.tcstat[g].lambda = s.scaling[g];
                }
                ekind.cosacc.vcos = s.vcos;
                matrix box, boxv, virial, pressure;
                setMatrix(box, s.box);
                setMatrix(boxv, s.boxv);
                setMatrix(virial, s.virial);
                setMatrix(pressure, s.pressure);
                const auto   chains = gmx::arrayRefFromArray(s.xi, numTc * ir.opts.nhchainlength);
                const auto   chainv = gmx::arrayRefFromArray(s.vxi, numTc * ir.opts.nhchainlength);
                output->addDataAtEnergyStep((s.what & 4) != 0,
                                            (s.what & 2) != 0,
                                            s.time,
                                            s.totalMass,
                                            &enerd,
                                            ir.fepvals.get(),
                                            box,
                                            gmx::PTCouplingArrays{ boxv, chains, chainv, chains, chainv },
                                            s.fepState,
                                            virial,
                                            pressure,
                                            &ekind,
                                            s.dipole,
                                            constraints.get());
            }
            else
            {
                output->recordNonEnergyStep();
            }
            if (s.what & 8)
            {
                t_fcdata           fcd;
                t_disresdata       disres = {};
                std::vector<float> disre(s.disre, s.disre + 2 * s.numDisre);
                disres.npair       = s.numDisre;
                disres.rt          = disre.data();
                disres.rm3tav      = disre.data() + s.numDisre;
                fcd.disres         = &disres;
                const bool toLog   = (s.what & 32) != 0;
                if (toLog)
                {
                    gmx::EnergyOutput::printHeader(log, s.step, s.time);
                }
                output->printStepToEnergyFile(ener,
                                              (s.what & 16) != 0,
                                              s.numDisre > 0,
                                              false,
                                              toLog ? log : nullptr,
                                              s.step,
                                              s.time,
                                              &fcd,
                                              nullptr);
            }
            if (s.what & 64)
            {
                output->fillEnergyHistory(&history);
                putHistory(&text, history);
            }
            if (s.what & 128)
            {
                energyhistory_t restart;
                output->fillEnergyHistory(&restart);
                output = make(ener, gmx::StartingBehavior::RestartWithAppending);
                output->restoreFromEnergyHistory(restart);
            }
        }
        output->printAverages(log, &mtop.groups);
        output->printEnergyConservation(log, 3, EI_MD(ir.eI));
        done_ener_file(ener);
        if (dhdlFile != nullptr)
        {
            gmx_fio_fclose(dhdlFile);
        }
        std::fclose(log);
        output_env_done(oenv);
        return give(text.s, out, cap);
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

/*! The sums over a gmx_enerdata_t for numGroups groups and numLambda foreign lambda values.
 *  nonlinear has, for each entry, the energy and the seven derivatives.
 */
int gmxo_enerdata_sums(int           numGroups,
                       int           numLambda,
                       const double* allLambda,
                       const int*    separate,
                       const float*  lambda,
                       const float*  term,
                       const float*  pairs,
                       const double* dvdl,
                       const double* nonlinear,
                       char*         out,
                       int           cap)
{
    try
    {
        t_lambda fep;
        fep.n_lambda = numLambda;
        for (int c = 0; c < 7; c++)
        {
            fep.all_lambda[c].assign(allLambda + c * numLambda, allLambda + (c + 1) * numLambda);
            fep.separate_dvdl[c] = separate[c] != 0;
        }
        gmx_enerdata_t enerd(numGroups, &fep.all_lambda);
        reset_enerdata(&enerd);
        std::copy_n(term, enerd.term.size(), enerd.term.begin());
        for (auto& values : enerd.grpp.energyGroupPairTerms)
        {
            for (real& e : values)
            {
                e = *pairs++;
            }
        }
        for (int c = 0; c < 7; c++)
        {
            enerd.dvdl_lin[c]    = dvdl[c];
            enerd.dvdl_nonlin[c] = dvdl[7 + c];
        }
        for (int i = 0; i <= numLambda; i++)
        {
            gmx::EnumerationArray<FreeEnergyPerturbationCouplingType, real> dhdl;
            for (int c = 0; c < 7; c++)
            {
                dhdl[c] = nonlinear[8 * i + 1 + c];
            }
            enerd.foreignLambdaTerms.accumulate(i, nonlinear[8 * i], dhdl);
        }
        const auto   lambdas = gmx::constArrayRefFromArray(lambda, 7);
        Text         text;
        const auto   put = [&](const char* name) {
            text(name);
            for (const real& e : enerd.term)
            {
                text << e;
            }
            const auto [deltaH, dhdl] =
                    enerd.foreignLambdaTerms.getTerms(gmx::MpiComm(gmx::MpiComm::SingleRank{}));
            text("delta_h") << deltaH;
            text("dhdl") << dhdl;
        };
        accumulatePotentialEnergies(&enerd, lambdas, &fep);
        put("potential");
        accumulateKineticLambdaComponents(&enerd, lambdas, fep);
        put("kinetic");
        reset_enerdata(&enerd);
        text("reset");
        for (const real& e : enerd.term)
        {
            text << e;
        }
        return give(text.s, out, cap);
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

// The lambdas of a step. `all_lambda` has the numLambda values of each of the 7 components.
int gmxo_current_lambdas(int64_t       step,
                         double        delta_lambda,
                         int           init_fep_state,
                         double        init_lambda,
                         int           state,
                         int           numLambda,
                         const double* all_lambda,
                         float*        out)
{
    try
    {
        t_lambda fep;
        fep.delta_lambda               = delta_lambda;
        fep.init_fep_state             = init_fep_state;
        fep.init_lambda_without_states = init_lambda;
        fep.n_lambda                   = numLambda;
        for (int i = 0; i < 7; i++)
        {
            fep.all_lambda[i].assign(all_lambda + i * numLambda, all_lambda + (i + 1) * numLambda);
        }
        const auto lambdas = gmx::currentLambdas(step, fep, state);
        std::copy(lambdas.begin(), lambdas.end(), out);
        return 0;
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

} // extern "C"
