// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the preparation tools of the pinned GROMACS (gmxpreprocess). Same rules as
// gmxo_shim.cpp; results are text, as in gmxo_text.cpp.

#include "gmxpre.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gromacs/fileio/readinp.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/fileio/warninp.h"
#include "gromacs/gmxpreprocess/gmxcpp.h"
#include "gromacs/gmxpreprocess/gpp_atomtype.h"
#include "gromacs/gmxpreprocess/grompp_impl.h"
#include "gromacs/gmxpreprocess/readir.h"
#include "gromacs/gmxpreprocess/topio.h"
#include "gromacs/mdrun/mdmodules.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/topology/symtab.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/cstringutil.h"
#include "gromacs/utility/datafilefinder.h"
#include "gromacs/utility/fatalerror.h"
#include "gromacs/utility/futil.h"
#include "gromacs/utility/keyvaluetree.h"
#include "gromacs/utility/keyvaluetreebuilder.h"
#include "gromacs/utility/logger.h"
#include "gromacs/utility/smalloc.h"

namespace
{

void useLibraryDirectory(const char* lib)
{
    static gmx::DataFileFinder finder;
    setenv("GMXLIB", lib, 1);
    finder.setSearchPathFromEnv("GMXLIB");
    gmx::setLibraryFileFinder(&finder);
}

//! Puts the output control into the parameters of the modules, as `gmx_grompp` does.
void syncOutputControl(t_inputrec* ir)
{
    gmx::KeyValueTreeBuilder builder;
    for (const auto& prop : ir->params->properties())
    {
        if (prop.key() != "output-control")
        {
            builder.rootObject().addRawValue(prop.key(), gmx::KeyValueTreeValue(prop.value()));
        }
    }
    auto        object = builder.rootObject().addObject("output-control");
    const auto& output = ir->outputControl;
    object.addValue<int>("nstlog", output.nstlog);
    object.addValue<int>("nstxout", output.nstxout);
    object.addValue<int>("nstvout", output.nstvout);
    object.addValue<int>("nstfout", output.nstfout);
    object.addValue<int>("nstenergy", output.nstenergy);
    object.addValue<int>("nstxout-compressed", output.nstxout_compressed);
    object.addValue<real>("x-compression-precision", output.x_compression_precision);
    object.addValue<int>("nstcalcenergy", output.nstcalcenergy);
    delete ir->params;
    ir->params = new gmx::KeyValueTreeObject(builder.build());
}

int give(const std::string& s, char* out, int cap)
{
    if (static_cast<int>(s.size()) <= cap)
    {
        std::copy(s.begin(), s.end(), out);
    }
    return static_cast<int>(s.size());
}

} // namespace

extern "C" {

// Reads a file with the preprocessor from the directory `cwd` to its end, past errors.
// Lines: "file:line:text"; "! message" for an error; then the values of the macros asked for
// and the warning on unused ones.
int gmxo_cpp(const char* lib, const char* cwd, const char* path, const char* const* options, int numOptions, const char* const* names, int numNames, char* out, int cap)
{
    const std::filesystem::path before = std::filesystem::current_path();
    std::string                 s;
    int                         rc = 0;
    try
    {
        useLibraryDirectory(lib);
        std::filesystem::current_path(cwd);
        std::vector<char*> opts;
        for (int i = 0; i < numOptions; i++)
        {
            opts.push_back(const_cast<char*>(options[i]));
        }
        opts.push_back(nullptr);
        gmx::CPreProcessor_t handle = nullptr;
        int                  status = gmx::cpp_open_file(path, &handle, opts.data());
        if (status != gmx::eCPP_OK)
        {
            std::filesystem::current_path(before);
            return -3;
        }
        while (true)
        {
            char line[STRLEN];
            status = gmx::cpp_read_line(&handle, STRLEN, line);
            if (status == gmx::eCPP_EOF)
            {
                break;
            }
            if (status == gmx::eCPP_OK)
            {
                s += gmx::cpp_cur_file(&handle).string() + ":"
                     + std::to_string(gmx::cpp_cur_linenr(&handle)) + ":" + line + "\n";
            }
            else
            {
                char* message = gmx::cpp_error(&handle, status);
                s += std::string("! ") + message + "\n";
                sfree(message);
            }
        }
        for (int i = 0; i < numNames; i++)
        {
            const std::string* value = gmx::cpp_find_define(&handle, names[i]);
            s += std::string(names[i]) + (value ? "=" + *value : " undefined") + "\n";
        }
        s += gmx::checkAndWarnForUnusedDefines(*handle);
        gmx::cpp_done(handle);
    }
    catch (...)
    {
        rc = -1;
    }
    std::filesystem::current_path(before);
    return rc < 0 ? rc : give(s, out, cap);
}

} // extern "C"

namespace
{

//! What GROMACS would end the process for.
struct FatalError
{
    std::string message;
};

[[noreturn]] void throwFatal(const char* /*title*/, const std::string& msg, const std::filesystem::path& /*file*/, int /*line*/)
{
    throw FatalError{ msg };
}

void put(std::string& s, float v)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    char buf[16];
    std::snprintf(buf, sizeof(buf), v != v ? " nan" : " %08x", bits);
    s += buf;
}

void put(std::string& s, double v)
{
    uint64_t bits;
    std::memcpy(&bits, &v, 8);
    char buf[32];
    std::snprintf(buf, sizeof(buf), " %016llx", static_cast<unsigned long long>(bits));
    s += buf;
}

void put(std::string& s, int v)
{
    s += " " + std::to_string(v);
}

void putInteractions(std::string& s, const gmx::EnumerationArray<InteractionFunction, gmx::InteractionsOfType>& all, bool withAtoms)
{
    for (int f = 0; f < static_cast<int>(InteractionFunction::Count); f++)
    {
        const auto  ftype = static_cast<InteractionFunction>(f);
        const auto& list  = all[ftype];
        if (list.interactionTypes.empty())
        {
            continue;
        }
        const int n = interaction_function[ftype].nrfpA + interaction_function[ftype].nrfpB;
        s += std::string(interaction_function[ftype].name) + " " + std::to_string(list.size()) + "\n";
        for (const auto& t : list.interactionTypes)
        {
            if (withAtoms)
            {
                for (const int a : t.atoms())
                {
                    put(s, a);
                }
            }
            for (int i = 0; i < n; i++)
            {
                put(s, t.forceParam()[i]);
            }
            s += "\n";
        }
        for (const auto& t : list.cmapTypes_)
        {
            s += "map " + t.name_ + "/";
            for (int i = 0; i < 5; i++)
            {
                s += std::to_string(t.atomTypes_[i]) + "-" + t.residueTypeNames_[i] + " ";
            }
            for (const float v : t.gridA_.toArrayRef())
            {
                put(s, v);
            }
            s += "\n";
        }
    }
}

} // namespace

extern "C" {

struct GmxoTopologyOptions
{
    const char* define;
    const char* include;
    const char* coupleMolecule;
    int         constraints;
    int         coupleA;
    int         coupleB;
    int         coupleIntramolecular;
    int         freeEnergy;
    int         zeroMissing;
    int         fullElectrostatics;
    int         userVdw;
};

// Reads a topology with do_top. The text has the messages counted, then the result; after a
// fatal error it is "fatal message".
int gmxo_topology(const char* lib, const char* path, const char* preprocessed, const GmxoTopologyOptions* o, char* out, int cap)
{
    const std::filesystem::path before = std::filesystem::current_path();
    std::string                 s;
    WarningHandler              wi(true, 1000000);
    int                         rc = 0;
    // The messages are not wanted.
    std::fflush(stderr);
    const int saved = dup(2);
    const int null  = open("/dev/null", O_WRONLY);
    dup2(null, 2);
    close(null);
    gmx_set_error_handler(throwFatal);
    try
    {
        useLibraryDirectory(lib);
        gmx::t_gromppopts opts;
        opts.define       = const_cast<char*>(o->define);
        opts.include      = const_cast<char*>(o->include);
        opts.nshake       = o->constraints;
        opts.couple_lam0  = o->coupleA;
        opts.couple_lam1  = o->coupleB;
        opts.bCoupleIntra = o->coupleIntramolecular != 0;
        if (o->coupleMolecule[0] != '\0')
        {
            opts.couple_moltype = const_cast<char*>(o->coupleMolecule);
        }
        t_inputrec ir;
        ir.efep = o->freeEnergy ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
        ir.coulombtype = o->fullElectrostatics ? CoulombInteractionType::Pme : CoulombInteractionType::Cut;
        ir.vdwtype = o->userVdw ? VanDerWaalsType::User : VanDerWaalsType::Cut;
        t_symtab symtab;
        open_symtab(&symtab);
        gmx::EnumerationArray<InteractionFunction, gmx::InteractionsOfType> table;
        CombinationRule             comb    = CombinationRule::None;
        double                      reppow  = 0;
        real                        fudgeQQ = 1;
        double                      scaling = 1;
        gmx::PreprocessingAtomTypes atypes;
        std::vector<gmx::MoleculeInformation>     mols;
        std::unique_ptr<gmx::MoleculeInformation> inter;
        std::vector<gmx_molblock_t>               blocks;
        bool                                      hbonds = false;
        gmx::MDLogger                             logger;
        char** title = gmx::do_top(false, path, preprocessed, &opts, o->zeroMissing != 0, &symtab, table, &comb,
                                   &reppow, &fudgeQQ, &scaling, &atypes, &mols, &inter, &ir, &blocks, &hbonds, &wi, logger);
        s += std::string("system ") + *title + "\n";
        put(s, static_cast<int>(comb));
        put(s, reppow);
        put(s, fudgeQQ);
        put(s, scaling);
        put(s, static_cast<int>(hbonds));
        s += "\n";
        for (int i = 0; i < static_cast<int>(atypes.size()); i++)
        {
            s += *atypes.atomNameFromAtomType(i);
            put(s, *atypes.atomMassFromAtomType(i));
            put(s, *atypes.atomChargeFromAtomType(i));
            put(s, static_cast<int>(*atypes.atomParticleTypeFromAtomType(i)));
            put(s, *atypes.bondAtomTypeFromAtomType(i));
            put(s, *atypes.atomNumberFromAtomType(i));
            for (int j = 0; j < 3; j++)
            {
                put(s, *atypes.atomNonBondedParamFromAtomType(i, j));
            }
            s += "\n";
        }
        putInteractions(s, table, true);
        for (auto& m : mols)
        {
            s += std::string("molecule ") + *m.name;
            put(s, m.nrexcl);
            put(s, static_cast<int>(m.bProcessed));
            s += "\n";
            for (int i = 0; i < m.atoms.nr; i++)
            {
                const t_atom&    a = m.atoms.atom[i];
                const t_resinfo& r = m.atoms.resinfo[a.resind];
                s += std::string(*m.atoms.atomname[i]) + " " + *m.atoms.atomtype[i] + " " + *m.atoms.atomtypeB[i] + " "
                     + *r.name + " " + std::to_string(r.nr) + "/" + std::to_string(static_cast<int>(r.ic));
                put(s, a.m);
                put(s, a.q);
                put(s, a.mB);
                put(s, a.qB);
                put(s, static_cast<int>(a.type));
                put(s, static_cast<int>(a.typeB));
                put(s, static_cast<int>(a.ptype));
                put(s, a.resind);
                put(s, a.atomnumber);
                s += "\n";
            }
            for (gmx::Index i = 0; i < m.excls.ssize(); i++)
            {
                s += "excl";
                for (const int j : m.excls[i])
                {
                    put(s, j);
                }
                s += "\n";
            }
            putInteractions(s, m.interactions, true);
        }
        if (inter)
        {
            s += "intermolecular\n";
            putInteractions(s, inter->interactions, true);
        }
        for (const auto& b : blocks)
        {
            s += "block";
            put(s, b.type);
            put(s, b.nmol);
            s += "\n";
        }
        int left = symtab.nr;
        for (const t_symbuf* b = symtab.symbuf; b != nullptr; b = b->next)
        {
            for (int i = 0; i < b->bufsize && left > 0; i++, left--)
            {
                s += std::string("name ") + b->buf[i] + "\n";
            }
        }
    }
    catch (const FatalError& e)
    {
        s = "fatal " + e.message + "\n";
    }
    catch (...)
    {
        rc = -1;
    }
    std::fflush(stderr);
    dup2(saved, 2);
    close(saved);
    std::filesystem::current_path(before);
    s = std::to_string(wi.noteCount()) + " notes, " + std::to_string(wi.warningCount()) + " warnings, "
        + std::to_string(wi.errorCount()) + " errors\n" + s;
    return rc < 0 ? rc : give(s, out, cap);
}

} // extern "C"

extern "C" {

// Reads a parameter file with get_ir and writes it to `mdpOut`. The input record is written to
// `tprOut` with the topology and state of the run input file `tprIn`. The text has the messages
// counted, then the options for the preparation; after a fatal error it is "fatal message".
int gmxo_run_parameters(const char* mdp,
                        const char* mdpOut,
                        const char* tprIn,
                        const char* tprOut,
                        const char* messages,
                        int         check,
                        char*       out,
                        int         cap)
{
    std::string    s;
    WarningHandler wi(true, 1000000);
    int            rc = 0;
    std::fflush(stderr);
    const int saved = dup(2);
    const int file  = open(messages, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    dup2(file, 2);
    close(file);
    gmx_set_error_handler(throwFatal);
    std::vector<char> include(1 << 16), define(1 << 16);
    try
    {
        gmx::t_gromppopts opts;
        opts.include = include.data();
        opts.define  = define.data();
        gmx::MDModules modules;
        t_inputrec     ir;
        gmx::get_ir(mdp, mdpOut, &modules, &ir, &opts, WriteMdpHeader::no, &wi);
        if (check != 0)
        {
            modules.subscribeToPreProcessingNotifications();
            gmx::check_ir(mdp, &modules, &ir, &opts, &wi);
            syncOutputControl(&ir);
        }
        s += std::string("include ") + opts.include + "\ndefine " + opts.define + "\n";
        put(s, opts.nshake);
        put(s, static_cast<int>(opts.bGenVel));
        put(s, opts.tempi);
        put(s, static_cast<int>(opts.bMadeSeed));
        put(s, opts.bMadeSeed ? 0 : opts.seed);
        put(s, static_cast<int>(opts.bOrire));
        put(s, static_cast<int>(opts.bMorse));
        put(s, static_cast<int>(opts.deformInitFlow));
        s += "\n";
        for (const char* type : opts.wall_atomtype)
        {
            s += type != nullptr ? std::string("wall ") + type + "\n" : "";
        }
        if (opts.couple_moltype != nullptr)
        {
            s += std::string("couple ") + opts.couple_moltype;
            put(s, opts.couple_lam0);
            put(s, opts.couple_lam1);
            put(s, static_cast<int>(opts.bCoupleIntra));
            s += "\n";
        }
        t_inputrec old;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(tprIn, &old, &state, &mtop);
        if (!ir.internalParameters)
        {
            ir.internalParameters = std::make_unique<gmx::KeyValueTreeObject>();
        }
        write_tpx_state(tprOut, &ir, &state, mtop);
    }
    catch (const FatalError& e)
    {
        s = "fatal " + e.message + "\n";
    }
    catch (const std::exception& e)
    {
        s = std::string("fatal ") + e.what() + "\n";
    }
    catch (...)
    {
        rc = -1;
    }
    gmx::done_inputrec_strings();
    std::fflush(stderr);
    dup2(saved, 2);
    close(saved);
    s = std::to_string(wi.noteCount()) + " notes, " + std::to_string(wi.warningCount()) + " warnings, "
        + std::to_string(wi.errorCount()) + " errors\n" + s;
    return rc < 0 ? rc : give(s, out, cap);
}

} // extern "C"
