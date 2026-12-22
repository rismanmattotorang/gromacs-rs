// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the PDB files of the pinned GROMACS. Same rules as gmxo_shim.cpp; results as
// text as in gmxo_text.cpp.

#include "gmxpre.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "gromacs/fileio/pdbio.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/topology/symtab.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/cstringutil.h"
#include "gromacs/utility/smalloc.h"

namespace
{

std::string bits(float v)
{
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    char buf[16];
    std::snprintf(buf, sizeof(buf), " %08" PRIx32, u);
    return buf;
}

std::string number(int64_t v)
{
    return ' ' + std::to_string(v);
}

int give(const std::string& s, char* out, int cap)
{
    if (static_cast<int>(s.size()) <= cap)
    {
        std::copy(s.begin(), s.end(), out);
    }
    return static_cast<int>(s.size());
}

std::string connectionText(gmx_conect conect)
{
    std::string s = "conect";
    for (int i = 0; i < gmx_conect_nconect(conect); i++)
    {
        int ai, aj;
        gmx_conect_get(conect, i, &ai, &aj);
        s += number(ai) + number(aj);
    }
    return s + '\n';
}

} // namespace

extern "C"
{

struct GmxoPdbOptions
{
    int chain;    //!< Chain for all atoms, ' ' for those of the residues.
    int every;    //!< Write every n-th atom.
    int pqr;      //!< PQR format.
    int standard; //!< Standard compliant mode.
    int conect;   //!< Write the connections.
};

//! read_pdbfile until the end of the file; with rewrite, all models go to that file.
int gmxo_pdb_read(const char* path, const char* rewrite, const GmxoPdbOptions* options, int maxAtoms, char* out, int cap)
{
    try
    {
        FILE*       in = std::fopen(path, "r");
        FILE*       to = rewrite != nullptr ? std::fopen(rewrite, "w") : nullptr;
        std::string s;
        while (true)
        {
            t_symtab symtab;
            open_symtab(&symtab);
            t_atoms atoms;
            init_t_atoms(&atoms, maxAtoms, TRUE);
            std::vector<gmx::RVec> x(maxAtoms);
            std::vector<char>      title(STRLEN + 1);
            int                    model = 0;
            PbcType                pbcType;
            matrix                 box;
            gmx_conect             conect = gmx_conect_init();
            const int              n      = read_pdbfile(
                    in, title.data(), &model, &atoms, &symtab, as_rvec_array(x.data()), &pbcType, box, conect);
            if (n == 0)
            {
                break;
            }
            atoms.nr = n;
            s += "title " + std::string(title.data()) + "\nmodel" + number(model)
                 + number(static_cast<int>(pbcType)) + "\nbox";
            for (int i = 0; i < 9; i++)
            {
                s += bits(box[i / 3][i % 3]);
            }
            s += '\n';
            for (int i = 0; i < n; i++)
            {
                const t_pdbinfo& p = atoms.pdbinfo[i];
                s += std::string(p.type == PdbRecordType::Atom ? "atom" : "hetatm") + number(p.atomnr) + " ["
                     + *atoms.atomname[i] + "] [" + p.atomnm + "] [" + atoms.atom[i].elem + "]"
                     + number(static_cast<unsigned char>(p.altloc)) + number(atoms.atom[i].resind)
                     + bits(p.occup) + bits(p.bfac) + bits(x[i][0]) + bits(x[i][1]) + bits(x[i][2]);
                if (p.bAnisotropic)
                {
                    for (int u : p.uij)
                    {
                        s += number(u);
                    }
                }
                s += '\n';
            }
            for (int i = 0; i < atoms.nres; i++)
            {
                const t_resinfo& r = atoms.resinfo[i];
                s += "residue [" + std::string(*r.name) + "]" + number(r.nr) + number(r.ic)
                     + number(static_cast<unsigned char>(r.chainid)) + number(r.chainnum) + '\n';
            }
            s += connectionText(conect);
            if (to != nullptr)
            {
                std::vector<int> index;
                for (int i = 0; i < n; i += options->every)
                {
                    index.push_back(i);
                }
                write_pdbfile_indexed(to, title[0] != '\0' ? title.data() : "gromacs-rs", &atoms,
                                      as_rvec_array(x.data()), pbcType, box, options->chain, model,
                                      index.size(), index.data(), options->conect ? conect : nullptr,
                                      options->pqr != 0, options->standard != 0);
            }
            gmx_conect_done(conect);
            done_atom(&atoms);
            done_symtab(&symtab);
        }
        std::fclose(in);
        if (to != nullptr)
        {
            std::fclose(to);
        }
        return give(s, out, cap);
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

struct GmxoPdbAtom
{
    char  name[16];
    char  resname[16];
    char  elem[4];
    int   hetatm;
    int   altloc;
    int   resnr;
    int   ic;
    int   chain;
    int   anisotropic;
    int   uij[6];
    float occup;
    float bfac;
    float x[3];
};

//! write_pdbfile_indexed for given atoms, each in a residue of its own.
int gmxo_pdb_write(const char* path, const char* title, int model, int pbcType, const float* box9, int n, const GmxoPdbAtom* in, const GmxoPdbOptions* options)
{
    try
    {
        t_symtab symtab;
        open_symtab(&symtab);
        t_atoms atoms;
        init_t_atoms(&atoms, n, TRUE);
        atoms.havePdbInfo = TRUE;
        atoms.nres        = n;
        std::vector<gmx::RVec> x;
        std::vector<int>       index;
        for (int i = 0; i < n; i++)
        {
            const GmxoPdbAtom& a = in[i];
            atoms.atom[i].resind = i;
            atoms.atomname[i]    = put_symtab(&symtab, a.name);
            std::memcpy(atoms.atom[i].elem, a.elem, sizeof(a.elem));
            t_atoms_set_resinfo(&atoms, i, &symtab, a.resname, a.resnr, a.ic, 0, a.chain);
            t_pdbinfo& p = atoms.pdbinfo[i];
            gmx_pdbinfo_init_default(&p);
            p.type         = a.hetatm ? PdbRecordType::Hetatm : PdbRecordType::Atom;
            p.altloc       = a.altloc;
            p.occup        = a.occup;
            p.bfac         = a.bfac;
            p.bAnisotropic = a.anisotropic != 0;
            std::copy(a.uij, a.uij + 6, p.uij);
            x.emplace_back(a.x[0], a.x[1], a.x[2]);
            if (i % options->every == 0)
            {
                index.push_back(i);
            }
        }
        matrix box;
        std::memcpy(box, box9, sizeof(box));
        FILE* to = std::fopen(path, "w");
        write_pdbfile_indexed(to, title, &atoms, as_rvec_array(x.data()), static_cast<PbcType>(pbcType),
                              box, options->chain, model, index.size(), index.data(), nullptr,
                              options->pqr != 0, options->standard != 0);
        std::fclose(to);
        done_atom(&atoms);
        done_symtab(&symtab);
        return 0;
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

//! gmx_conect_generate for the system of a run input file.
int gmxo_pdb_connections(const char* tpr, char* out, int cap)
{
    try
    {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(tpr, &ir, &state, &mtop);
        gmx_conect        conect = gmx_conect_generate(mtop);
        const std::string s      = connectionText(conect);
        gmx_conect_done(conect);
        return give(s, out, cap);
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

} // extern "C"
