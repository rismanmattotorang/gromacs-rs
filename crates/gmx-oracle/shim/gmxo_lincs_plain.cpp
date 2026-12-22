// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Upstream's lincs.cpp compiled a second time without SIMD, for a bitwise comparison with
// its plain C++ path. The oracle library holds only the SIMD path. The public names are
// changed, so that both versions can live in one program; enumerators called Lincs are
// renamed with them, which leaves their values as they are.

#include "gmxpre.h"

#include "config.h"

#undef GMX_SIMD_X86_SSE2
#undef GMX_SIMD_X86_SSE4_1
#undef GMX_SIMD_X86_AVX_128_FMA
#undef GMX_SIMD_X86_AVX_256
#undef GMX_SIMD_X86_AVX2_256
#undef GMX_SIMD_X86_AVX2_128
#undef GMX_SIMD_X86_AVX_512
#undef GMX_SIMD_ARM_NEON_ASIMD
#undef GMX_SIMD_ARM_SVE
#undef GMX_SIMD_IBM_VSX
#undef GMX_SIMD_REFERENCE
#define GMX_SIMD_X86_SSE2 0
#define GMX_SIMD_X86_SSE4_1 0
#define GMX_SIMD_X86_AVX_128_FMA 0
#define GMX_SIMD_X86_AVX_256 0
#define GMX_SIMD_X86_AVX2_256 0
#define GMX_SIMD_X86_AVX2_128 0
#define GMX_SIMD_X86_AVX_512 0
#define GMX_SIMD_ARM_NEON_ASIMD 0
#define GMX_SIMD_ARM_SVE 0
#define GMX_SIMD_IBM_VSX 0
#define GMX_SIMD_REFERENCE 0

#define Lincs PlainLincs
#define init_lincs plain_init_lincs
#define done_lincs plain_done_lincs
#define set_lincs plain_set_lincs
#define constrain_lincs plain_constrain_lincs
#define lincs_rmsd plain_lincs_rmsd
#define count_triangle_constraints plain_count_triangle_constraints

#include "gromacs/mdlib/lincs.cpp"

#define GMXO_LINCS_FUNCTION gmxo_lincs_plain
#include "gmxo_lincs.cpp"
