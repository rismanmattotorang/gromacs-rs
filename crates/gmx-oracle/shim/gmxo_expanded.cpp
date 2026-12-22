// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over expandedEnsembleUpdateLambdaState and PrintFreeEnergyInfoToFile (expanded.cpp) of the
// pinned GROMACS. Same rules as gmxo_shim.cpp.

#include <cstdint>
#include <cstdio>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "gromacs/mdlib/expanded.h"
#include "gromacs/mdtypes/df_history.h"
#include "gromacs/mdtypes/enerdata.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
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

//! Copies between the vectors of the history and one array.
template<typename F>
void forAllReals(df_history_t* h, float* reals, F copy)
{
    for (std::vector<float>* v :
         { &h->wl_histo, &h->sum_weights, &h->sum_dg, &h->sum_minvar, &h->sum_variance })
    {
        for (float& value : *v)
        {
            copy(&value, reals++);
        }
    }
    for (TwoDLambdaArray* m :
         { &h->accum_p, &h->accum_m, &h->accum_p2, &h->accum_m2, &h->Tij, &h->Tij_empirical })
    {
        for (float& value : m->toArrayRef())
        {
            copy(&value, reals++);
        }
    }
    copy(&h->wl_delta, reals);
}

} // namespace

extern "C"
{

    struct gmxo_expanded
    {
        int numStates, weights, move, equilibrium;
        int repeats, gibbsRange, forcedStart, seed, minVarianceMin, cRange;
        int oneOverT, equilibriumSteps, equilibriumSamples, equilibriumStateSamples;
        int transitionInterval, symmetrized, perturbed, tempering;
        int logInterval, state;
        int separate[7];
        float mcTemperature, scale, ratio, initialDelta, equilibriumDelta, equilibriumRatio;
        float potential, minVarianceConstant;
        int64_t step;
    };

    /*! lambdas has 7 numStates numbers, deltaH and temperatures numStates; samples has
     *  2 numStates + 1 numbers, the last one tells of the equilibration; reals has
     *  5 numStates + 6 numStates^2 + 1 numbers. The last two and e->minVarianceConstant are
     *  updated. The log of the update and the table of the states after it go to `log`, with a
     *  zero at the end. Returns the new state, -1 on a fatal error, or -2 on another exception.
     */
    int gmxo_expanded_update(gmxo_expanded* e,
                             const double*  lambdas,
                             const double*  deltaH,
                             const float*   temperatures,
                             int*           samples,
                             float*         reals,
                             char*          log,
                             int            logSize)
    {
        gmx_set_error_handler(throwFatal);
        FILE* file = std::tmpfile();
        if (file == nullptr)
        {
            return -2;
        }
        int result;
        try
        {
            const int  n = e->numStates;
            t_inputrec ir;
            ir.efep     = e->perturbed ? FreeEnergyPerturbationType::Expanded
                                       : FreeEnergyPerturbationType::No;
            ir.bSimTemp = e->tempering != 0;
            ir.simtempvals->temperatures.assign(temperatures, temperatures + n);
            ir.fepvals->n_lambda = n;
            for (int i = 0; i < 7; i++)
            {
                const auto component = static_cast<FreeEnergyPerturbationCouplingType>(i);
                ir.fepvals->separate_dvdl[component] = e->separate[i] != 0;
                ir.fepvals->all_lambda[component].assign(lambdas + i * n, lambdas + (i + 1) * n);
            }
            t_expanded& x         = *ir.expandedvals;
            x.elamstats           = static_cast<LambdaWeightCalculation>(e->weights);
            x.elmcmove            = static_cast<LambdaMoveCalculation>(e->move);
            x.elmceq              = static_cast<LambdaWeightWillReachEquilibrium>(e->equilibrium);
            x.lmc_repeats         = e->repeats;
            x.gibbsdeltalam       = e->gibbsRange;
            x.lmc_forced_nstart   = e->forcedStart;
            x.lmc_seed            = e->seed;
            x.minvarmin           = e->minVarianceMin;
            x.c_range             = e->cRange;
            x.bWLoneovert         = e->oneOverT != 0;
            x.equil_steps         = e->equilibriumSteps;
            x.equil_samples       = e->equilibriumSamples;
            x.equil_n_at_lam      = e->equilibriumStateSamples;
            x.nstTij              = e->transitionInterval;
            x.bSymmetrizedTMatrix = e->symmetrized != 0;
            x.mc_temp             = e->mcTemperature;
            x.wl_scale            = e->scale;
            x.wl_ratio            = e->ratio;
            x.init_wl_delta       = e->initialDelta;
            x.equil_wl_delta      = e->equilibriumDelta;
            x.equil_ratio         = e->equilibriumRatio;
            x.minvar_const        = e->minVarianceConstant;

            gmx_enerdata_t energies(1, &ir.fepvals->all_lambda);
            energies.term[InteractionFunction::PotentialEnergy] = e->potential;
            for (int i = 0; i < n; i++)
            {
                energies.foreignLambdaTerms.accumulate(1 + i, deltaH[i], {});
            }

            df_history_t history(n);
            forAllReals(&history, reals, [](float* ours, float* theirs) { *ours = *theirs; });
            for (int i = 0; i < n; i++)
            {
                history.numSamplesAtLambdaForStatistics[i]    = samples[i];
                history.numSamplesAtLambdaForEquilibration[i] = samples[n + i];
            }
            history.bEquil = samples[2 * n] != 0;

            result = expandedEnsembleUpdateLambdaState(file, &ir, &energies, e->state, &history, e->step);
            PrintFreeEnergyInfoToFile(file,
                                      ir.fepvals.get(),
                                      &x,
                                      ir.bSimTemp ? ir.simtempvals.get() : nullptr,
                                      &history,
                                      e->state,
                                      e->logInterval,
                                      e->step);

            forAllReals(&history, reals, [](float* ours, float* theirs) { *theirs = *ours; });
            for (int i = 0; i < n; i++)
            {
                samples[i]     = history.numSamplesAtLambdaForStatistics[i];
                samples[n + i] = history.numSamplesAtLambdaForEquilibration[i];
            }
            samples[2 * n]         = history.bEquil ? 1 : 0;
            e->minVarianceConstant = x.minvar_const;
        }
        catch (const FatalError&)
        {
            result = -1;
        }
        catch (...)
        {
            result = -2;
        }
        std::rewind(file);
        const size_t length = std::fread(log, 1, logSize - 1, file);
        log[length]         = '\0';
        std::fclose(file);
        return result;
    }

} // extern "C"
