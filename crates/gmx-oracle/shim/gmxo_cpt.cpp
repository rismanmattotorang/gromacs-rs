// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the checkpoint files of the pinned GROMACS. Same rules as gmxo_shim.cpp. Files
// come back as text, as in gmxo_text.cpp: a line per item with its name, integers in
// decimal, floating-point values as the hexadecimal digits of their bits.

#include "gmxpre.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "gromacs/fileio/checkpoint.h"
#include "gromacs/fileio/gmxfio.h"
#include "gromacs/mdrunutility/mdmodulesnotifiers.h"
#include "gromacs/mdtypes/awh_history.h"
#include "gromacs/mdtypes/checkpointdata.h"
#include "gromacs/mdtypes/df_history.h"
#include "gromacs/mdtypes/edsamhistory.h"
#include "gromacs/mdtypes/energyhistory.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/observableshistory.h"
#include "gromacs/mdtypes/pullhistory.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/mdtypes/swaphistory.h"
#include "gromacs/utility/keyvaluetree.h"
#include "gromacs/utility/keyvaluetreebuilder.h"
#include "gromacs/utility/mpicomm.h"

namespace
{

class Text
{
public:
    std::string s;

    //! Starts a line.
    Text& operator()(const char* name)
    {
        s += (s.empty() ? "" : "\n");
        s += name;
        return *this;
    }
    Text& operator<<(int v) { return *this << static_cast<int64_t>(v); }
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
    Text& operator<<(const char* v)
    {
        s += " |";
        s += v;
        s += '|';
        return *this;
    }
    template<typename T>
    Text& list(const T* v, int64_t n)
    {
        for (int64_t i = 0; i < n; i++)
        {
            *this << v[i];
        }
        return *this;
    }
    template<typename T>
    Text& list(const std::vector<T>& v)
    {
        return list(v.data(), v.size());
    }
    Text& list(const matrix m) { return list(m[0], DIM * DIM); }
};

void putHeader(Text* t, const gmx::CheckpointHeaderContents& h, const std::vector<gmx_file_position_t>& files)
{
    (*t)("header") << static_cast<int>(h.file_version) << h.version << h.btime_UNUSED << h.buser_UNUSED
                   << h.bhost_UNUSED << h.fprog << h.ftime << h.double_prec << h.natoms << h.ngtc
                   << h.nhchainlength << h.nnhpres << h.nlambda << static_cast<int>(h.eIntegrator)
                   << h.simulation_part << h.step << h.t << h.nnodes << h.dd_nc[0] << h.dd_nc[1]
                   << h.dd_nc[2] << h.npme << static_cast<int>(h.isModularSimulatorCheckpoint);
    for (const gmx_file_position_t& f : files)
    {
        (*t)("file") << f.filename << static_cast<int64_t>(f.offset) << f.checksumSize;
        for (unsigned char c : f.checksum)
        {
            *t << static_cast<int>(c);
        }
    }
}

void putState(Text* text, const t_state& s)
{
    Text& t   = *text;
    auto  has = [&s](StateEntry e) { return s.hasEntry(e); };
    if (has(StateEntry::Lambda)) { t("lambda").list(s.lambda.data(), s.lambda.size()); }
    if (has(StateEntry::Box)) { t("box").list(s.box); }
    if (has(StateEntry::BoxRel)) { t("box_rel").list(s.box_rel); }
    if (has(StateEntry::BoxV)) { t("boxv").list(s.boxv); }
    if (has(StateEntry::PressurePrevious)) { t("pres_prev").list(s.pres_prev); }
    if (has(StateEntry::Nhxi)) { t("nosehoover_xi").list(s.nosehoover_xi); }
    if (has(StateEntry::ThermInt)) { t("therm_integral").list(s.therm_integral); }
    if (has(StateEntry::X)) { t("x").list(s.x.data()->as_vec(), DIM * s.numAtoms()); }
    if (has(StateEntry::V)) { t("v").list(s.v.data()->as_vec(), DIM * s.numAtoms()); }
    if (has(StateEntry::DisreInitF)) { t("disre_initf") << s.hist.disre_initf; }
    if (has(StateEntry::DisreRm3Tav)) { t("disre_rm3tav").list(s.hist.disre_rm3tav); }
    if (has(StateEntry::OrireInitF)) { t("orire_initf") << s.hist.orire_initf; }
    if (has(StateEntry::OrireDtav)) { t("orire_Dtav").list(s.hist.orire_Dtav); }
    if (has(StateEntry::SVirPrev)) { t("svir_prev").list(s.svir_prev); }
    if (has(StateEntry::Nhvxi)) { t("nosehoover_vxi").list(s.nosehoover_vxi); }
    if (has(StateEntry::Veta)) { t("veta") << s.veta; }
    if (has(StateEntry::Vol0)) { t("vol0") << s.vol0; }
    if (has(StateEntry::Nhpresxi)) { t("nhpres_xi").list(s.nhpres_xi); }
    if (has(StateEntry::Nhpresvxi)) { t("nhpres_vxi").list(s.nhpres_vxi); }
    if (has(StateEntry::FVirPrev)) { t("fvir_prev").list(s.fvir_prev); }
    if (has(StateEntry::FepState)) { t("fep_state") << s.fep_state; }
    if (has(StateEntry::BarosInt)) { t("baros_integral") << s.baros_integral; }
    if (has(StateEntry::PullComPrevStep))
    {
        t("pull_com_prev_step");
        for (const gmx::DVec& v : s.pull_com_prev_step)
        {
            t << v[0] << v[1] << v[2];
        }
    }
}

void putTensors(Text* t, const char* name, const std::vector<gmx::Matrix3x3>& v)
{
    (*t)(name);
    for (const gmx::Matrix3x3& m : v)
    {
        for (int i = 0; i < DIM; i++)
        {
            for (int j = 0; j < DIM; j++)
            {
                *t << m[i][j];
            }
        }
    }
}

void putEkin(Text* text, const ekinstate_t& e)
{
    Text& t = *text;
    t("ekin_n") << e.ekin_n;
    putTensors(text, "ekinh", e.ekinh);
    putTensors(text, "ekinf", e.ekinf);
    putTensors(text, "ekinh_old", e.ekinh_old);
    t("ekinscalef_nhc").list(e.ekinscalef_nhc);
    t("ekinscaleh_nhc").list(e.ekinscaleh_nhc);
    t("vscale_nhc").list(e.vscale_nhc);
    t("dekindl") << e.dekindl;
    t("mvcos") << e.mvcos;
    t("hasReadEkinState") << static_cast<int>(e.hasReadEkinState);
}

void putHistories(Text* text, const ObservablesHistory& o)
{
    Text& t = *text;
    if (const energyhistory_t* e = o.energyHistory.get())
    {
        t("energy") << e->nsteps << e->nsum << e->nsteps_sim << e->nsum_sim;
        t("ener_sumSqDev").list(e->ener_sumSqDev);
        t("ener_sum").list(e->ener_sum);
        t("ener_sum_sim").list(e->ener_sum_sim);
        if (const delta_h_history_t* d = e->deltaHForeignLambdas.get())
        {
            t("delta_h") << d->start_time << d->start_lambda;
            for (const std::vector<real>& dh : d->dh)
            {
                t("dh").list(dh);
            }
        }
    }
    if (const PullHistory* p = o.pullHistory.get())
    {
        t("pull") << p->numValuesInXSum << p->numValuesInFSum;
        for (const PullCoordinateHistory& c : p->pullCoordinateSums)
        {
            t("pull_coord") << c.value << c.valueRef << c.scalarForce;
            t.list(c.dr01, DIM).list(c.dr23, DIM).list(c.dr45, DIM).list(c.dynaX, DIM);
        }
        for (const PullGroupHistory& g : p->pullGroupSums)
        {
            t("pull_group").list(g.x, DIM);
        }
    }
    if (const edsamhistory_t* e = o.edsamHistory.get())
    {
        for (int i = 0; i < e->nED; i++)
        {
            t("ed_ref").list(e->old_sref[i][0], DIM * e->nref[i]);
            t("ed_av").list(e->old_sav[i][0], DIM * e->nav[i]);
        }
    }
    if (const gmx::swaphistory_t* s = o.swapHistory.get())
    {
        t("swap") << static_cast<int>(s->eSwapCoords) << s->nAverage << s->fluxleak;
        for (const gmx::swapstateIons_t& g : s->ionType)
        {
            t("ion").list(g.nMolReq.data(), 2).list(g.inflow_net.data(), 2).list(g.fluxfromAtoB.data(), 2);
            for (int* past : g.nMolPast)
            {
                t("past").list(past, s->nAverage);
            }
            t("channel_label").list(reinterpret_cast<const int*>(g.channel_label->data()),
                                    g.channel_label->size());
            t("comp_from").list(reinterpret_cast<const int*>(g.comp_from->data()), g.comp_from->size());
        }
        for (const std::vector<gmx::RVec>& x : s->xc_old_whole)
        {
            t("channel").list(reinterpret_cast<const real*>(x.data()), DIM * x.size());
        }
    }
}

void putFreeEnergy(Text* text, const df_history_t& d, bool haveDelta)
{
    Text& t = *text;
    t("df") << static_cast<int>(d.bEquil)
            // Not initialized if the file has none.
            << (haveDelta ? d.wl_delta : 0.0F);
    t("statistics").list(d.numSamplesAtLambdaForStatistics);
    t("equilibration").list(d.numSamplesAtLambdaForEquilibration);
    t("wl_histo").list(d.wl_histo);
    t("sum_weights").list(d.sum_weights);
    t("sum_dg").list(d.sum_dg);
    t("sum_minvar").list(d.sum_minvar);
    t("sum_variance").list(d.sum_variance);
    const std::pair<const char*, const TwoDLambdaArray*> matrices[] = {
        { "accum_p", &d.accum_p }, { "accum_m", &d.accum_m },
        { "accum_p2", &d.accum_p2 }, { "accum_m2", &d.accum_m2 },
        { "Tij", &d.Tij }, { "Tij_empirical", &d.Tij_empirical }
    };
    for (const auto& [name, m] : matrices)
    {
        const auto view = m->toArrayRef();
        t(name).list(view.data(), view.size());
    }
}

void putAwh(Text* text, const gmx::AwhHistory& a)
{
    Text& t = *text;
    t("awh") << a.potentialOffset;
    for (const gmx::AwhBiasHistory& b : a.bias)
    {
        const gmx::AwhBiasStateHistory& s = b.state;
        t("bias") << s.umbrellaGridpoint << s.origin_index_updatelist << s.end_index_updatelist
                  << static_cast<int>(s.in_initial) << static_cast<int>(s.equilibrateHistogram)
                  << s.histSize << s.logScaledSampleWeight << s.maxLogScaledSampleWeight << s.numUpdates;
        for (const gmx::AwhPointStateHistory& p : b.pointState)
        {
            t("point") << p.bias << p.free_energy << p.target << p.weightsum_iteration
                       << p.weightsum_covering << p.weightsum_tot << p.weightsum_ref
                       << p.last_update_index << p.log_pmfsum << p.visits_iteration << p.visits_tot
                       << p.localWeightSum;
        }
        const gmx::CorrelationGridHistory& g = b.forceCorrelationGrid;
        t("correlation") << g.numCorrelationTensors << g.tensorSize << g.blockDataListSize;
        for (const gmx::CorrelationBlockDataHistory& d : g.blockDataBuffer)
        {
            t("block") << d.blockSumWeight << d.blockSumSquareWeight << d.blockSumWeightX
                       << d.blockSumWeightY << d.sumOverBlocksSquareBlockWeight
                       << d.sumOverBlocksBlockSquareWeight << d.sumOverBlocksBlockWeightBlockWeightX
                       << d.sumOverBlocksBlockWeightBlockWeightY << d.blockLength
                       << d.previousBlockIndex << d.correlationIntegral;
        }
    }
}

//! Lets the pointers that writing uses point to what was read, as the modules do.
void setWritePointers(ObservablesHistory* o)
{
    if (edsamhistory_t* e = o->edsamHistory.get())
    {
        e->old_sref_p = e->old_sref;
        e->old_sav_p  = e->old_sav;
    }
    if (gmx::swaphistory_t* s = o->swapHistory.get())
    {
        s->fluxleak_p = &s->fluxleak;
        for (gmx::swapstateIons_t& g : s->ionType)
        {
            for (int i = 0; i < 2; i++)
            {
                const auto ic         = static_cast<Compartment>(i);
                const auto channel    = static_cast<Channel>(i);
                g.nMolReq_p[ic]       = &g.nMolReq[ic];
                g.inflow_net_p[ic]    = &g.inflow_net[ic];
                g.nMolPast_p[ic]      = g.nMolPast[ic];
                g.fluxfromAtoB_p[channel] = &g.fluxfromAtoB[channel];
            }
        }
        for (int i = 0; i < 2; i++)
        {
            const auto channel         = static_cast<Channel>(i);
            s->xc_old_whole_p[channel] = &s->xc_old_whole[channel];
        }
    }
}

} // namespace

extern "C"
{

//! Reads a file; the header and output files only if headerOnly. With rewrite, also writes it there.
int gmxo_cpt_read(const char* path, const char* rewrite, int headerOnly, char* out, int cap)
{
    try
    {
        Text                             t;
        std::vector<gmx_file_position_t> files;
        gmx::CheckpointHeaderContents    h =
                gmx::read_checkpoint_simulation_part_and_filenames(path, &files);
        putHeader(&t, h, files);
        if (!headerOnly)
        {
            t_state state;
            state.changeNumAtoms(h.natoms);
            state.ngtc    = h.ngtc;
            state.nnhpres = h.nnhpres;
            state.setFlags(h.flags_state);
            init_dfhist_state(&state, h.nlambda);
            t_inputrec ir;
            ir.eI     = h.eIntegrator;
            ir.nsteps = -1;
            ir.fepvals = std::make_unique<t_lambda>();
            ObservablesHistory       observables;
            gmx::MDModulesNotifiers  notifiers;
            gmx::KeyValueTreeObject  tree;
            notifiers.checkpointingNotifier_.subscribe(
                    [&tree](gmx::MDModulesCheckpointReadingDataOnMain data) {
                        tree = data.checkpointedData_;
                    });
            notifiers.checkpointingNotifier_.subscribe([&tree](gmx::MDModulesWriteCheckpointData data) {
                for (const auto& property : tree.properties())
                {
                    data.builder_.addRawValue(property.key(), gmx::KeyValueTreeValue(property.value()));
                }
            });
            gmx::ReadCheckpointDataHolder modular;
            const gmx::MpiComm            comm{ gmx::MpiComm::SingleRank{} };
            // Upstream dereferences the log file without a check.
            const std::string logName = std::string(path) + ".log";
            t_fileio*         log     = gmx_fio_open(logName, "w+");
            gmx::load_checkpoint(path,
                                 log,
                                 comm,
                                 &ir,
                                 &state,
                                 &observables,
                                 FALSE,
                                 notifiers,
                                 &modular,
                                 h.isModularSimulatorCheckpoint);
            gmx_fio_close(log);
            putState(&t, state);
            if (h.flags_eks != 0)
            {
                putEkin(&t, state.ekinstate);
            }
            putHistories(&t, observables);
            if (h.flags_dfh != 0)
            {
                putFreeEnergy(&t, *state.dfhist, (h.flags_dfh & (1 << 4)) != 0);
            }
            if (state.awhHistory)
            {
                putAwh(&t, *state.awhHistory);
            }
            for (const std::string& key : modular.keys())
            {
                t("modular") << key.c_str();
            }
            if (rewrite != nullptr)
            {
                setWritePointers(&observables);
                h.double_prec = GMX_DOUBLE;
                if (!observables.pullHistory)
                {
                    // Writing reads it without a check; mdrun always has one.
                    observables.pullHistory = std::make_unique<PullHistory>();
                }
                state.ekinstate.bUpToDate = h.flags_eks != 0;
                // Bits of the Wang-Landau histogram and the Bennett sums.
                const LambdaWeightCalculation elamstats =
                        (h.flags_dfh & (1 << 3)) != 0 ? LambdaWeightCalculation::WL
                        : (h.flags_dfh & (1 << 9)) != 0 ? LambdaWeightCalculation::Minvar
                                                        : LambdaWeightCalculation::No;
                gmx::WriteCheckpointDataHolder modularOut;
                gmx::write_checkpoint_data(rewrite,
                                           h,
                                           h.flags_dfh != 0,
                                           elamstats,
                                           &state,
                                           &observables,
                                           notifiers,
                                           &files,
                                           &modularOut);
            }
        }
        if (static_cast<int>(t.s.size()) <= cap)
        {
            std::copy(t.s.begin(), t.s.end(), out);
        }
        return static_cast<int>(t.s.size());
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

} // extern "C"
