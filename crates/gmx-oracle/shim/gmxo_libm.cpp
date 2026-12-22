// SPDX-License-Identifier: LGPL-2.1-or-later
//
// One C library for both sides of a differential test (SPECS 6.5, docs/findings.md F-31).
// Rust's compiler_builtins carries its own cbrt and cbrtf, and on Linux a Rust executable
// links those statically while libgromacs calls the C library's; the two differ in the
// last bit. The build script passes --wrap for both names, so that the port's calls in
// this package's test executables arrive here and go to the C library as well.

#include <dlfcn.h>

#include <cstdlib>

namespace
{

void* cLibrarySymbol(const char* name)
{
    void* lib = dlopen("libm.so.6", RTLD_LAZY);
    void* fn  = lib != nullptr ? dlsym(lib, name) : nullptr;
    if (fn == nullptr)
    {
        // Continuing would compare two different libraries without saying so.
        std::abort();
    }
    return fn;
}

} // namespace

extern "C" {

float __wrap_cbrtf(float x)
{
    static const auto fn = reinterpret_cast<float (*)(float)>(cLibrarySymbol("cbrtf"));
    return fn(x);
}

double __wrap_cbrt(double x)
{
    static const auto fn = reinterpret_cast<double (*)(double)>(cLibrarySymbol("cbrt"));
    return fn(x);
}

} // extern "C"
