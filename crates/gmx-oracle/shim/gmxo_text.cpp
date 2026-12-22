// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the text formats of the pinned GROMACS: index files, default index groups and
// GROMOS-96 files. Same rules as gmxo_shim.cpp. Results go through one text form that the
// tests write for the port's results too: integers in decimal, floating-point values as
// the hexadecimal digits of their bits.

#include "gmxpre.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <string>
#include <vector>

#include "gromacs/fileio/g96io.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/fileio/trxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/topology/index.h"
#include "gromacs/topology/mtop_util.h"
#include "gromacs/topology/symtab.h"
#include "gromacs/topology/topology.h"
#include "gromacs/trajectory/trajectoryframe.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/cstringutil.h"
#include "gromacs/utility/datafilefinder.h"
#include "gromacs/utility/futil.h"
#include "gromacs/utility/smalloc.h"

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

//! Lets GROMACS find its library files without the set-up of its command-line programs.
void useLibraryDirectory(const char* lib)
{
    static gmx::DataFileFinder finder;
    setenv("GMXLIB", lib, 1);
    finder.setSearchPathFromEnv("GMXLIB");
    gmx::setLibraryFileFinder(&finder);
}

int give(const std::string& s, char* out, int cap)
{
    if (static_cast<int>(s.size()) <= cap)
    {
        std::copy(s.begin(), s.end(), out);
    }
    return static_cast<int>(s.size());
}

std::string groupsText(gmx::ArrayRef<const IndexGroup> groups)
{
    std::string s;
    for (const auto& g : groups)
    {
        s += "[" + g.name + "]";
        for (const int i : g.particleIndices)
        {
            s += " " + std::to_string(i);
        }
        s += "\n";
    }
    return s;
}

std::string bits(float v)
{
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    char buf[16];
    std::snprintf(buf, sizeof(buf), " %08" PRIx32, u);
    return buf;
}

void vectorsText(std::string* s, const char* what, const rvec* v, int n)
{
    *s += what;
    for (int i = 0; i < n; i++)
    {
        for (int d = 0; d < DIM; d++)
        {
            *s += bits(v[i][d]);
        }
    }
    *s += "\n";
}

} // namespace

extern "C" {

/*! init_index. Returns the length of the text; it is written when it fits. */
int gmxo_index_read(const char* path, char* out, int cap)
{
    return guarded([&]() { return give(groupsText(init_index(path)), out, cap); });
}

/*! init_index of one file and write_index of the result to another. */
int gmxo_index_rewrite(const char* from, const char* to, int duplicate, int numAtoms)
{
    return guarded([&]() {
        write_index(to, init_index(from), duplicate != 0, numAtoms);
        return 0;
    });
}

/*! find_group among the groups of a file: the index, or -1. */
int gmxo_find_group(const char* path, const char* const* names, int n, int* found)
{
    return guarded([&]() {
        const std::vector<IndexGroup> groups = init_index(path);
        for (int i = 0; i < n; i++)
        {
            found[i] = find_group(names[i], groups);
        }
        return 0;
    });
}

/*! analyse for the atoms of a run input file; lib is the directory of residuetypes.dat. */
int gmxo_default_groups(const char* lib, const char* tpr, char* out, int cap)
{
    useLibraryDirectory(lib);
    return guarded([&]() {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(tpr, &ir, &state, &mtop);
        t_atoms           atoms  = gmx_mtop_global_atoms(mtop);
        const std::string result = groupsText(analyse(&atoms, FALSE, FALSE));
        done_atom(&atoms);
        return give(result, out, cap);
    });
}

/*! analyse for given atoms: residue of each atom, names of atoms and residues. */
int gmxo_default_groups_of(const char* lib, int nr, int nres, const int* resind, const char* const* atomNames, const char* const* resNames, char* out, int cap)
{
    useLibraryDirectory(lib);
    return guarded([&]() {
        t_atoms atoms;
        init_t_atoms(&atoms, nr, FALSE);
        t_symtab symtab;
        open_symtab(&symtab);
        atoms.nres = nres;
        for (int i = 0; i < nr; i++)
        {
            atoms.atom[i].resind = resind[i];
            atoms.atomname[i]    = put_symtab(&symtab, atomNames[i]);
        }
        srenew(atoms.resinfo, nres);
        for (int i = 0; i < nres; i++)
        {
            atoms.resinfo[i].name = put_symtab(&symtab, resNames[i]);
        }
        const std::string result = groupsText(analyse(&atoms, FALSE, FALSE));
        done_symtab(&symtab);
        return give(result, out, cap);
    });
}

/*! read_g96_conf until no positions are left, then, when rewrite is given, write_g96_conf of
 *  every frame to that file. maxAtoms is at least the number of lines of the file.
 */
int gmxo_g96_read(const char* path, const char* rewrite, int maxAtoms, char* out, int cap)
{
    return guarded([&]() {
        FILE* fp = std::fopen(path, "r");
        if (fp == nullptr)
        {
            return -3;
        }
        FILE* to = rewrite ? std::fopen(rewrite, "w") : nullptr;
        t_symtab symtab;
        open_symtab(&symtab);
        std::vector<char> line(STRLEN, '\0');
        std::string       s;
        std::string       title;
        while (true)
        {
            t_atoms atoms;
            init_t_atoms(&atoms, maxAtoms, FALSE);
            std::vector<gmx::RVec> x(maxAtoms, { 0, 0, 0 });
            std::vector<gmx::RVec> v(maxAtoms, { 0, 0, 0 });
            t_trxframe             fr;
            clear_trxframe(&fr, TRUE);
            fr.natoms  = -1;
            fr.atoms   = &atoms;
            fr.x       = as_rvec_array(x.data());
            fr.v       = as_rvec_array(v.data());
            char* name = nullptr;
            const int n = read_g96_conf(fp, path, &name, &fr, &symtab, line.data());
            if (name != nullptr)
            {
                title = name;
                s += "title " + title + "\n";
                sfree(name);
            }
            if (n <= 0)
            {
                break;
            }
            s += "frame " + std::to_string(n) + "\n";
            if (fr.bStep)
            {
                uint64_t   u    = 0;
                const double t  = fr.time;
                std::memcpy(&u, &t, sizeof(u));
                char buf[64];
                std::snprintf(buf, sizeof(buf), "step %" PRId64 " %016" PRIx64 "\n", fr.step, u);
                s += buf;
            }
            if (fr.bAtoms)
            {
                for (int i = 0; i < n; i++)
                {
                    const t_resinfo& ri = atoms.resinfo[atoms.atom[i].resind];
                    s += std::to_string(ri.nr) + " " + *ri.name + " " + *atoms.atomname[i] + "\n";
                }
            }
            vectorsText(&s, "x", fr.x, n);
            if (fr.bV)
            {
                vectorsText(&s, "v", fr.v, n);
            }
            if (fr.bBox)
            {
                vectorsText(&s, "box", fr.box, DIM);
            }
            if (to != nullptr)
            {
                write_g96_conf(to, title.c_str(), &fr, 0, nullptr);
            }
            fr.x     = nullptr;
            fr.v     = nullptr;
            fr.atoms = nullptr;
        }
        std::fclose(fp);
        if (to != nullptr)
        {
            std::fclose(to);
        }
        return give(s, out, cap);
    });
}

} // extern "C"
