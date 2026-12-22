// SPDX-License-Identifier: LGPL-2.1-or-later
//
// C ABI over the preparation tools of the pinned GROMACS (gmxpreprocess). Same rules as
// gmxo_shim.cpp; results are text, as in gmxo_text.cpp.

#include "gmxpre.h"

#include <cstdlib>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "gromacs/gmxpreprocess/gmxcpp.h"
#include "gromacs/utility/cstringutil.h"
#include "gromacs/utility/datafilefinder.h"
#include "gromacs/utility/futil.h"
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
