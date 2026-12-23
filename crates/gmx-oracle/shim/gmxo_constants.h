// SPDX-License-Identifier: LGPL-2.1-or-later
//
// The interaction constants that several shims need.

#ifndef GMXO_CONSTANTS_H
#define GMXO_CONSTANTS_H

#include "gromacs/mdtypes/interaction_const.h"
#include "gromacs/mdtypes/md_enums.h"

//! init_interaction_const and init_interaction_const_tables, see gmxo_interaction_constants.
interaction_const_t gmxoInteractionConstants(const int*   types4,
                                             const float* in9,
                                             int          fep,
                                             LongRangeVdW pmeRule);

#endif
