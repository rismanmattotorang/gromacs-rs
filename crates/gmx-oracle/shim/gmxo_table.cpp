// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over make_bonded_table (forcetable.cpp) of the pinned GROMACS. Same rules as
// gmxo_shim.cpp.

#include <cstdio>
#include <cstring>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <string>

#include "gromacs/mdtypes/fcdata.h"
#include "gromacs/tables/forcetable.h"
#include "gromacs/utility/fatalerror.h"

namespace
{

struct FatalError
{
    std::string message;
};

[[noreturn]] void throwFatal(const char* /*title*/,
                             const std::string& msg,
                             const std::filesystem::path& /*file*/,
                             int /*line*/)
{
    throw FatalError{ msg };
}

} // namespace

extern "C"
{

    /*! Reads a table for bonds (0), angles (1) or dihedrals (2). data has space for capacity
     *  numbers, text for textSize characters: of the log, or the message of a fatal error.
     *  Returns the number of points, -1 for a fatal error, or less.
     */
    int gmxo_bonded_table(const char* file, int angle, float* scale, float* data, int capacity, char* text, int textSize)
    {
        gmx_set_error_handler(throwFatal);
        FILE* log = std::tmpfile();
        if (log == nullptr)
        {
            return -2;
        }
        int result = -3;
        text[0]    = 0;
        try
        {
            const bondedtable_t table = gmx::make_bonded_table(log, file, angle);
            if (static_cast<int>(table.data.size()) <= capacity)
            {
                std::copy(table.data.begin(), table.data.end(), data);
                *scale = table.scale;
                result = table.n;
            }
            std::rewind(log);
            text[std::fread(text, 1, textSize - 1, log)] = 0;
        }
        catch (const FatalError& error)
        {
            std::strncpy(text, error.message.c_str(), textSize - 1);
            text[textSize - 1] = 0;
            result             = -1;
        }
        catch (const std::exception&)
        {
        }
        catch (...)
        {
        }
        std::fclose(log);
        return result;
    }

} // extern "C"
