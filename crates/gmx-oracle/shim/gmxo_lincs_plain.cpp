// SPDX-License-Identifier: LGPL-2.1-or-later
//
// Upstream's lincs.cpp compiled a second time without SIMD, for a bitwise comparison with
// its plain C++ path. The oracle library holds only the SIMD path. The public names are
// changed, so that both versions can live in one program; enumerators called Lincs are
// renamed with them, which leaves their values as they are.

#include "gmxpre.h"

#include "config.h"

#include "gmxo_plain.h"

#include "gromacs/mdlib/lincs.cpp"

#define GMXO_LINCS_FUNCTION gmxo_lincs_plain
#include "gmxo_lincs.cpp"
