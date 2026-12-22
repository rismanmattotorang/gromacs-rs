// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the energy files of the pinned GROMACS. Same rules as gmxo_shim.cpp. Files
// come back as text, as in gmxo_text.cpp: integers in decimal, floating-point values as the
// hexadecimal digits of their bits.

#include "gmxpre.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <algorithm>
#include <string>
#include <vector>

#include "gromacs/fileio/enxio.h"
#include "gromacs/fileio/gmxfio.h"
#include "gromacs/fileio/gmxfio_xdr.h"
#include "gromacs/trajectory/energyframe.h"
#include "gromacs/utility/arrayref.h"

namespace
{

void put(std::string* s, int64_t v)
{
    *s += ' ' + std::to_string(v);
}

void put(std::string* s, float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[16];
    std::snprintf(buf, sizeof(buf), " %08" PRIx32, bits);
    *s += buf;
}

void put(std::string* s, double v)
{
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[24];
    std::snprintf(buf, sizeof(buf), " %016" PRIx64, bits);
    *s += buf;
}

std::string frameText(const t_enxframe& fr)
{
    std::string s = "frame";
    put(&s, fr.t);
    put(&s, fr.step);
    put(&s, fr.nsteps);
    put(&s, fr.dt);
    put(&s, static_cast<int64_t>(fr.nsum));
    s += '\n';
    for (int i = 0; i < fr.nre; i++)
    {
        s += 'e';
        put(&s, fr.ener[i].e);
        // Without sums these are left from an earlier frame.
        if (fr.nsum > 0)
        {
            put(&s, fr.ener[i].sumSqDev);
            put(&s, fr.ener[i].esum);
        }
        s += '\n';
    }
    for (int b = 0; b < fr.nblock; b++)
    {
        s += "block";
        put(&s, static_cast<int64_t>(fr.block[b].id));
        s += '\n';
        for (int i = 0; i < fr.block[b].nsub; i++)
        {
            const t_enxsubblock& sub = fr.block[b].sub[i];
            s += "sub";
            put(&s, static_cast<int64_t>(static_cast<int>(sub.type)));
            for (int k = 0; k < sub.nr; k++)
            {
                switch (sub.type)
                {
                    case XdrDataType::Int: put(&s, static_cast<int64_t>(sub.ival[k])); break;
                    case XdrDataType::Float: put(&s, sub.fval[k]); break;
                    case XdrDataType::Double: put(&s, sub.dval[k]); break;
                    case XdrDataType::Int64: put(&s, sub.lval[k]); break;
                    case XdrDataType::Char: put(&s, static_cast<int64_t>(sub.cval[k])); break;
                    default: break;
                }
            }
            s += '\n';
        }
    }
    return s;
}

} // namespace

extern "C"
{

//! Reads a file; with rewrite, also writes all frames to it, with nsum set to forceNsum if that is not negative.
int gmxo_edr_read(const char* path, const char* rewrite, int forceNsum, char* out, int cap)
{
    try
    {
        ener_file_t                    in    = open_enx(path, "r");
        const std::vector<gmx_enxnm_t> names = readEnxNames(in);
        ener_file_t                    to    = nullptr;
        if (rewrite != nullptr)
        {
            std::remove(rewrite);
            to = open_enx(rewrite, "w");
            writeEnxNames(to, names);
        }
        std::string text = gmx_fio_is_double(enx_file_pointer(in)) ? "double\n" : "single\n";
        for (const gmx_enxnm_t& name : names)
        {
            text += name.name + "|" + name.unit + "\n";
        }
        t_enxframe fr = {};
        init_enxframe(&fr);
        while (do_enx(in, &fr))
        {
            text += frameText(fr);
            if (to != nullptr)
            {
                if (forceNsum >= 0)
                {
                    fr.nsum = forceNsum;
                }
                do_enx(to, &fr);
            }
        }
        free_enxframe(&fr);
        done_ener_file(in);
        if (to != nullptr)
        {
            done_ener_file(to);
        }
        if (static_cast<int>(text.size()) <= cap)
        {
            std::copy(text.begin(), text.end(), out);
        }
        return static_cast<int>(text.size());
    }
    catch (const std::exception&)
    {
        return -1;
    }
}

} // extern "C"
