// SPDX-License-Identifier: LGPL-2.1-or-later
//
// gmx-oracle shim: a C ABI over the pinned C++ GROMACS, used only by tests.
//
// Rules (CLAUDE.md rule 7, SPECS R9): one call per batch, never per element; no C++
// exception crosses the boundary; plain arrays in, plain arrays out. Inputs that make
// GROMACS call gmx_fatal (which exits the process) must be filtered by the caller; each
// such case is noted at the function.
#include "gmxpre.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <limits>
#include <string>
#include <vector>

#include "gromacs/fileio/groio.h"
#include "gromacs/fileio/tpxio.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/multipletimestepping.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/topology/ifunc.h"
#include "gromacs/topology/topology.h"
#include "gromacs/utility/keyvaluetree.h"
#include "gromacs/fileio/trrio.h"
#include "gromacs/fileio/xdrf.h"
#include "gromacs/fileio/xtcio.h"
#include "gromacs/math/units.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/topology/symtab.h"
#include "gromacs/listed_forces/bonded.h"
#include "gromacs/math/paddedvector.h"
#include "gromacs/mdlib/constr.h"
#include "gromacs/mdlib/gmx_omp_nthreads.h"
#include "gromacs/mdlib/settle.h"
#include "gromacs/mdlib/shake.h"
#include "gromacs/gmxlib/nrnb.h"
#include "gromacs/topology/idef.h"
#include "gromacs/mdlib/update.h"
#include "gromacs/mdtypes/group.h"
#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/mdtypes/state.h"
#include "gromacs/simd/simd.h"
#include "gromacs/utility/alignedallocator.h"
#include "gromacs/utility/matrix.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/vec.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/random/gammadistribution.h"
#include "gromacs/random/normaldistribution.h"
#include "gromacs/random/tabulatednormaldistribution.h"
#include "gromacs/random/threefry.h"
#include "gromacs/random/uniformintdistribution.h"
#include "gromacs/random/uniformrealdistribution.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/baseversion.h"
#include "gromacs/utility/exceptions.h"
#include "gromacs/utility/smalloc.h"
#include "gromacs/utility/vectypes.h"

namespace
{

//! View nine floats as a GROMACS matrix (row-major, same layout).
const rvec* asMatrix(const float* box9)
{
    return reinterpret_cast<const rvec*>(box9);
}
rvec* asMatrix(float* box9)
{
    return reinterpret_cast<rvec*>(box9);
}
gmx::ArrayRef<gmx::RVec> asRVecs(float* x, std::size_t n)
{
    return gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(x), n);
}

template<unsigned int rounds, unsigned int bits>
int threefryStream(uint64_t k0, uint64_t k1, uint64_t c0, uint64_t c1, uint64_t discard, uint64_t* out, std::size_t n, std::size_t* produced)
{
    *produced = 0;
    try
    {
        gmx::ThreeFry2x64General<rounds, bits> rng(k0, k1);
        rng.restart(c0, c1);
        if (discard > 0)
        {
            rng.discard(discard);
        }
        for (std::size_t i = 0; i < n; i++)
        {
            out[i] = rng();
            *produced = i + 1;
        }
        return 0;
    }
    catch (const gmx::InternalError&)
    {
        return 1;
    }
    catch (...)
    {
        return 2;
    }
}

} // namespace

extern "C"
{

//! GROMACS version string of the oracle build.
const char* gmxo_version()
{
    return gmx_version();
}

//! 1 if the oracle is a double-precision build.
int gmxo_is_double()
{
    return GMX_DOUBLE;
}

/*! Threefry2x64 stream: key (k0, k1) as raw words, restart(c0, c1), discard, then n draws.
 *  Returns 0 on success, 1 if GROMACS threw InternalError (counter reserved or
 *  exhausted), 2 for any other exception, 3 for an unsupported (rounds, bits) pair.
 *  *produced is the number of values written before any exception. */
int gmxo_threefry(unsigned int rounds, unsigned int bits, uint64_t k0, uint64_t k1, uint64_t c0, uint64_t c1, uint64_t discard, uint64_t* out, std::size_t n, std::size_t* produced)
{
#define GMXO_CASE(R, B) \
    if (rounds == R && bits == B) \
    { \
        return threefryStream<R, B>(k0, k1, c0, c1, discard, out, n, produced); \
    }
#define GMXO_BITS(B) GMXO_CASE(13, B) GMXO_CASE(20, B) GMXO_CASE(40, B)
    GMXO_BITS(1)
    GMXO_BITS(2)
    GMXO_BITS(3)
    GMXO_BITS(8)
    GMXO_BITS(10)
    GMXO_BITS(16)
    GMXO_BITS(32)
    GMXO_BITS(63)
    GMXO_BITS(64)
    GMXO_BITS(65)
    GMXO_BITS(66)
    GMXO_BITS(127)
    GMXO_BITS(128)
#undef GMXO_BITS
#undef GMXO_CASE
    *produced = 0;
    return 3;
}

#define GMXO_DIST(NAME, T, DIST, P1, P2) \
    int NAME(uint64_t k0, uint64_t k1, T P1, T P2, T* out, std::size_t n) \
    { \
        try \
        { \
            gmx::ThreeFry2x64<64> rng(k0, k1); \
            DIST                  dist(P1, P2); \
            for (std::size_t i = 0; i < n; i++) \
            { \
                out[i] = dist(rng); \
            } \
            return 0; \
        } \
        catch (...) \
        { \
            return 2; \
        } \
    }
//! Caller guarantees a < b (GROMACS asserts and aborts otherwise).
GMXO_DIST(gmxo_uniform_real_f32, float, gmx::UniformRealDistribution<float>, a, b)
GMXO_DIST(gmxo_uniform_real_f64, double, gmx::UniformRealDistribution<double>, a, b)
GMXO_DIST(gmxo_normal_f32, float, gmx::NormalDistribution<float>, mean, stddev)
GMXO_DIST(gmxo_normal_f64, double, gmx::NormalDistribution<double>, mean, stddev)
//! Caller guarantees alpha > 0 and theta > 0.
GMXO_DIST(gmxo_gamma_f32, float, gmx::GammaDistribution<float>, alpha, theta)
GMXO_DIST(gmxo_tabulated_normal_f32, float, gmx::TabulatedNormalDistribution<float>, mean, stddev)
//! Caller guarantees a <= b and that b - a does not overflow.
GMXO_DIST(gmxo_uniform_int_i32, int32_t, gmx::UniformIntDistribution<int32_t>, a, b)
GMXO_DIST(gmxo_uniform_int_i64, int64_t, gmx::UniformIntDistribution<int64_t>, a, b)
GMXO_DIST(gmxo_uniform_int_u32, uint32_t, gmx::UniformIntDistribution<uint32_t>, a, b)
//! Caller additionally guarantees b - a < 2^63 (GROMACS shifts by 64 bits otherwise: UB).
GMXO_DIST(gmxo_uniform_int_u64, uint64_t, gmx::UniformIntDistribution<uint64_t>, a, b)
#undef GMXO_DIST

//! generateCanonical<float, bits> for bits in {16, 24} and <double, bits> for {32, 53}.
int gmxo_canonical_f32(uint64_t k0, uint64_t k1, unsigned int bits, float* out, std::size_t n)
{
    try
    {
        gmx::ThreeFry2x64<64> rng(k0, k1);
        for (std::size_t i = 0; i < n; i++)
        {
            if (bits == 24)
            {
                out[i] = gmx::generateCanonical<float, 24>(rng);
            }
            else if (bits == 16)
            {
                out[i] = gmx::generateCanonical<float, 16>(rng);
            }
            else
            {
                return 3;
            }
        }
        return 0;
    }
    catch (...)
    {
        return 2;
    }
}
int gmxo_canonical_f64(uint64_t k0, uint64_t k1, unsigned int bits, double* out, std::size_t n)
{
    try
    {
        gmx::ThreeFry2x64<64> rng(k0, k1);
        for (std::size_t i = 0; i < n; i++)
        {
            if (bits == 53)
            {
                out[i] = gmx::generateCanonical<double, 53>(rng);
            }
            else if (bits == 32)
            {
                out[i] = gmx::generateCanonical<double, 32>(rng);
            }
            else
            {
                return 3;
            }
        }
        return 0;
    }
    catch (...)
    {
        return 2;
    }
}

//! The ten RandomDomain values, in declaration order.
void gmxo_random_domains(uint64_t* out10)
{
    const gmx::RandomDomain d[10] = { gmx::RandomDomain::Other,
                                      gmx::RandomDomain::MaxwellVelocities,
                                      gmx::RandomDomain::TestParticleInsertion,
                                      gmx::RandomDomain::UpdateCoordinates,
                                      gmx::RandomDomain::UpdateConstraints,
                                      gmx::RandomDomain::Thermostat,
                                      gmx::RandomDomain::Barostat,
                                      gmx::RandomDomain::ReplicaExchange,
                                      gmx::RandomDomain::ExpandedEnsemble,
                                      gmx::RandomDomain::AwhBiasing };
    for (int i = 0; i < 10; i++)
    {
        out10[i] = static_cast<uint64_t>(d[i]);
    }
}

//! Constants of math/units.h, in the order of gmx_core::units (see lib.rs UNIT_NAMES).
void gmxo_units(double* out)
{
    const double v[] = { gmx::c_angstrom,     gmx::c_kilo,          gmx::c_nano,
                         gmx::c_pico,         gmx::c_nm2A,          gmx::c_cal2Joule,
                         gmx::c_electronCharge, gmx::c_amu,         gmx::c_boltzmann,
                         gmx::c_avogadro,     gmx::c_universalGasConstant, gmx::c_boltz,
                         gmx::c_faraday,      gmx::c_planck1,       gmx::c_planck,
                         gmx::c_epsilon0Si,   gmx::c_epsilon0,      gmx::c_speedOfLight,
                         gmx::c_rydberg,      gmx::c_one4PiEps0,    gmx::c_barMdunits,
                         gmx::c_presfac,      gmx::c_debye2Enm,     gmx::c_enm2Debye,
                         gmx::c_fieldfac,     gmx::c_hartree2Kj,    gmx::c_bohr2Nm,
                         gmx::c_hartreeBohr2Md, gmx::c_rad2Deg,     gmx::c_deg2Rad };
    std::memcpy(out, v, sizeof(v));
}

// ---------------------------------------------------------------------------------
// Periodic boundary conditions
// ---------------------------------------------------------------------------------

//! Flat copy of t_pbc.
struct GmxoPbc
{
    int32_t pbcType;
    int32_t ndim_ePBC;
    int32_t pbcTypeDX;
    int32_t dim;
    float   box[9];
    float   fbox_diag[3];
    float   hbox_diag[3];
    float   mhbox_diag[3];
    float   max_cutoff2;
    int32_t ntric_vec;
    int32_t tric_shift[3 * MAX_NTRICVEC];
    float   tric_vec[3 * MAX_NTRICVEC];
};

static void exportPbc(const t_pbc& pbc, GmxoPbc* out)
{
    std::memset(out, 0, sizeof(*out));
    out->pbcType   = static_cast<int32_t>(pbc.pbcType);
    out->ndim_ePBC = pbc.ndim_ePBC;
    out->pbcTypeDX = pbc.pbcTypeDX;
    out->dim       = pbc.dim;
    std::memcpy(out->box, pbc.box, sizeof(out->box));
    std::memcpy(out->fbox_diag, pbc.fbox_diag, sizeof(out->fbox_diag));
    std::memcpy(out->hbox_diag, pbc.hbox_diag, sizeof(out->hbox_diag));
    std::memcpy(out->mhbox_diag, pbc.mhbox_diag, sizeof(out->mhbox_diag));
    out->max_cutoff2 = pbc.max_cutoff2;
    out->ntric_vec   = pbc.ntric_vec;
    std::memcpy(out->tric_shift, pbc.tric_shift, sizeof(out->tric_shift));
    std::memcpy(out->tric_vec, pbc.tric_vec, sizeof(out->tric_vec));
}

/*! Fill a t_pbc. With cells == nullptr this is set_pbc; otherwise set_pbc_dd.
 *  Returns 0 if set_pbc_dd returned a null pointer (no PBC needed), else 1.
 *  Caller must not combine screw PBC with one cell in x (gmx_incons exits). */
static int fillPbc(t_pbc* pbc, int pbcType, const int* cells, int singleDir, const float* box9)
{
    std::memset(static_cast<void*>(pbc), 0, sizeof(*pbc));
    pbc->dim = -1;
    if (cells == nullptr)
    {
        set_pbc(pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        return 1;
    }
    const gmx::IVec c(cells[0], cells[1], cells[2]);
    return set_pbc_dd(pbc, static_cast<PbcType>(pbcType), &c, singleDir != 0, asMatrix(box9)) != nullptr ? 1 : 0;
}

int gmxo_set_pbc(int pbcType, const int* cells, int singleDir, const float* box9, GmxoPbc* out)
{
    t_pbc     pbc;
    const int used = fillPbc(&pbc, pbcType, cells, singleDir, box9);
    exportPbc(pbc, out);
    return used;
}

/*! pbc_dx for n pairs. Caller must not pass a setup that selects a 1-D algorithm
 *  (gmx_fatal exits) or inputs for which the reduction loops do not terminate. */
void gmxo_pbc_dx(int pbcType, const int* cells, int singleDir, const float* box9, const float* x1, const float* x2, std::size_t n, float* dx)
{
    t_pbc pbc;
    fillPbc(&pbc, pbcType, cells, singleDir, box9);
    for (std::size_t i = 0; i < n; i++)
    {
        pbc_dx(&pbc, x1 + 3 * i, x2 + 3 * i, dx + 3 * i);
    }
}

void gmxo_pbc_dx_d(int pbcType, const int* cells, int singleDir, const float* box9, const double* x1, const double* x2, std::size_t n, double* dx)
{
    t_pbc pbc;
    fillPbc(&pbc, pbcType, cells, singleDir, box9);
    for (std::size_t i = 0; i < n; i++)
    {
        pbc_dx_d(&pbc, x1 + 3 * i, x2 + 3 * i, dx + 3 * i);
    }
}

//! pbc_dx_aiuc for n pairs; cells may be null (set_pbc) or three cell counts (set_pbc_dd).
void gmxo_pbc_dx_aiuc(int pbcType, const int* cells, int singleDir, const float* box9, const float* x1, const float* x2, std::size_t n, float* dx, int* shiftIndex)
{
    t_pbc pbc;
    fillPbc(&pbc, pbcType, cells, singleDir, box9);
    if (pbc.pbcType == PbcType::No)
    {
        pbc.pbcTypeDX = 9; // epbcdxNOPBC: set_pbc_dd leaves the field unset in this case
    }
    for (std::size_t i = 0; i < n; i++)
    {
        shiftIndex[i] = pbc_dx_aiuc(&pbc, x1 + 3 * i, x2 + 3 * i, dx + 3 * i);
    }
}

//! Returns a static string or null.
const char* gmxo_check_box(int pbcType, const float* box9)
{
    return check_box(static_cast<PbcType>(pbcType), asMatrix(box9));
}

float gmxo_max_cutoff2(int pbcType, const float* box9)
{
    return max_cutoff2(static_cast<PbcType>(pbcType), asMatrix(box9));
}

int gmxo_guess_pbc_type(const float* box9)
{
    return static_cast<int>(guessPbcType(asMatrix(box9)));
}

//! Caller must keep |box[v][d]| below ten box lengths (gmx_fatal exits otherwise).
int gmxo_correct_box(float* box9)
{
    return correct_box(nullptr, 0, asMatrix(box9)) ? 1 : 0;
}

void gmxo_calc_shifts(const float* box9, float* out /* 3 * 45 */)
{
    calc_shifts(asMatrix(box9), asRVecs(out, gmx::c_numShiftVectors));
}

void gmxo_calc_box_center(int ecenter, const float* box9, float* out3)
{
    calc_box_center(ecenter, asMatrix(box9), out3);
}

void gmxo_calc_triclinic_images(const float* box9, float* out /* 3 * 14 */)
{
    calc_triclinic_images(asMatrix(box9), reinterpret_cast<rvec*>(out));
}

void gmxo_calc_compact_unitcell_vertices(int ecenter, const float* box9, float* out /* 3 * 24 */)
{
    calc_compact_unitcell_vertices(ecenter, asMatrix(box9), reinterpret_cast<rvec*>(out));
}

void gmxo_compact_unitcell_edges(int* out /* 2 * 36 */)
{
    int* edge = compact_unitcell_edges();
    std::memcpy(out, edge, sizeof(int) * 2 * NCUCEDGE);
    sfree(edge);
}

//! Caller must not pass screw PBC (gmx_fatal exits).
void gmxo_put_atoms_in_box(int pbcType, const float* box9, float* x, std::size_t n)
{
    put_atoms_in_box(static_cast<PbcType>(pbcType), asMatrix(box9), asRVecs(x, n));
}

void gmxo_put_atoms_in_box_deform(int pbcType, const float* box9, const float* deform9, float* x, float* v, std::size_t n)
{
    put_atoms_in_box_omp(static_cast<PbcType>(pbcType), asMatrix(box9), true, asMatrix(deform9), asRVecs(x, n), asRVecs(v, n), 1);
}

void gmxo_put_atoms_in_triclinic_unitcell(int ecenter, const float* box9, float* x, std::size_t n)
{
    put_atoms_in_triclinic_unitcell(ecenter, asMatrix(box9), asRVecs(x, n));
}

//! Caller must pass a supported box (gmx_fatal exits otherwise).
void gmxo_put_atoms_in_compact_unitcell(int pbcType, int ecenter, const float* box9, float* x, std::size_t n)
{
    put_atoms_in_compact_unitcell(static_cast<PbcType>(pbcType), ecenter, asMatrix(box9), asRVecs(x, n));
}

void gmxo_matrix_convert(const float* lengths3, const float* anglesDeg3, float* box9)
{
    matrix box;
    std::memset(box, 0, sizeof(box));
    matrix_convert(box, lengths3, anglesDeg3);
    std::memcpy(box9, box, sizeof(box));
}

void gmxo_set_box_deformation_rate(const float* deform9, const float* box9, float* out9)
{
    setBoxDeformationRate(asMatrix(deform9), asMatrix(box9), asMatrix(out9));
}

void gmxo_correct_velocity_for_displacement(int invert, const float* rate9, float* v3, const float* displacement3)
{
    if (invert != 0)
    {
        correctVelocityForDisplacement<true>(asMatrix(rate9), v3, displacement3);
    }
    else
    {
        correctVelocityForDisplacement<false>(asMatrix(rate9), v3, displacement3);
    }
}

//! Caller must not pass PbcType::Unset (release assert aborts).
int gmxo_num_pbc_dimensions(int pbcType)
{
    return numPbcDimensions(static_cast<PbcType>(pbcType));
}

int gmxo_xyz_to_shift_index(int x, int y, int z)
{
    return gmx::xyzToShiftIndex(x, y, z);
}

void gmxo_shift_index_to_xyz(int shiftIndex, int* out3)
{
    const gmx::IVec v = gmx::shiftIndexToXYZ(shiftIndex);
    out3[0]           = v[0];
    out3[1]           = v[1];
    out3[2]           = v[2];
}

int gmxo_shift_index_to_x_dim(int shiftIndex)
{
    return gmx::shiftIndexToXDim(shiftIndex);
}

} // extern "C"

// ---------------------------------------------------------------------------
// XDR primitives and compressed coordinates (fileio/libxdrf.cpp).
//
// GROMACS only exports the stdio flavour of XDR, so each call goes through an
// anonymous temporary file. Status: 1 = success (the GROMACS convention), 0 = GROMACS
// reported failure, negative = shim problem (-1 no temporary file, -2 exception,
// -3 output buffer too small).

namespace
{

//! Copy the contents of \p fp to \p out; returns false if it does not fit.
bool slurp(FILE* fp, unsigned char* out, std::size_t cap, std::size_t* len)
{
    std::fflush(fp);
    const long n = std::ftell(fp);
    std::rewind(fp);
    *len = n < 0 ? 0 : static_cast<std::size_t>(n);
    if (n < 0 || *len > cap)
    {
        return false;
    }
    return std::fread(out, 1, *len, fp) == *len;
}

} // namespace

extern "C"
{

//! xdr_int, xdr_float, xdr_double, xdr_int64, xdr_string, xdr_opaque, xdr_vector(float) in this order.
int gmxo_xdr_primitives(int i, float f, double d, int64_t l, const char* str, const unsigned char* opaque, unsigned int nOpaque, const float* vec, unsigned int nVec, unsigned char* out, std::size_t cap, std::size_t* len)
{
    FILE* fp = std::tmpfile();
    if (fp == nullptr)
    {
        return -1;
    }
    int rc = 1;
    try
    {
        XDR xdrs;
        xdrstdio_create(&xdrs, fp, XDR_ENCODE);
        std::vector<char>          s(str, str + std::strlen(str) + 1);
        char*                      sp = s.data();
        std::vector<unsigned char> o(opaque, opaque + nOpaque);
        std::vector<float>         v(vec, vec + nVec);
        rc = rc && xdr_int(&xdrs, &i);
        rc = rc && xdr_float(&xdrs, &f);
        rc = rc && xdr_double(&xdrs, &d);
        rc = rc && xdr_int64(&xdrs, &l);
        rc = rc && xdr_string(&xdrs, &sp, static_cast<unsigned int>(s.size()));
        rc = rc && xdr_opaque(&xdrs, reinterpret_cast<char*>(o.data()), nOpaque);
        rc = rc && xdr_vector(&xdrs, reinterpret_cast<char*>(v.data()), nVec, sizeof(float), reinterpret_cast<xdrproc_t>(xdr_float));
        xdr_destroy(&xdrs);
    }
    catch (...)
    {
        rc = -2;
    }
    if (!slurp(fp, out, cap, len) && rc > 0)
    {
        rc = -3;
    }
    std::fclose(fp);
    return rc;
}

/*! xdr3dfcoord, encoding. The caller guarantees a valid magic number, natoms within the
 * limit of that magic number, and coordinates for which GROMACS has defined behaviour
 * (see the Rust wrapper). */
int gmxo_xdr3dfcoord_encode(const float* x, int natoms, float precision, int magic, unsigned char* out, std::size_t cap, std::size_t* len)
{
    FILE* fp = std::tmpfile();
    if (fp == nullptr)
    {
        return -1;
    }
    int rc = 0;
    try
    {
        XDR xdrs;
        xdrstdio_create(&xdrs, fp, XDR_ENCODE);
        std::vector<float> copy(x, x + 3 * static_cast<std::size_t>(natoms));
        copy.resize(copy.size() + 3); // xdr3dfcoord may not be given a null pointer
        int   size = natoms;
        float prec = precision;
        rc         = xdr3dfcoord(&xdrs, copy.data(), &size, &prec, magic);
        xdr_destroy(&xdrs);
    }
    catch (...)
    {
        rc = -2;
    }
    if (!slurp(fp, out, cap, len) && rc > 0)
    {
        rc = -3;
    }
    std::fclose(fp);
    return rc;
}

/*! xdr3dfcoord, decoding \p len bytes. \p x has room for \p natoms atoms. The caller
 * guarantees that the stream was written by GROMACS for exactly \p natoms atoms:
 * GROMACS does not validate the stream and writes out of bounds for corrupt input. */
int gmxo_xdr3dfcoord_decode(const unsigned char* in, std::size_t len, int natoms, int magic, float* x, float* precision, std::size_t* consumed)
{
    FILE* fp = std::tmpfile();
    if (fp == nullptr)
    {
        return -1;
    }
    int rc = 0;
    try
    {
        if (std::fwrite(in, 1, len, fp) != len)
        {
            std::fclose(fp);
            return -1;
        }
        std::rewind(fp);
        XDR xdrs;
        xdrstdio_create(&xdrs, fp, XDR_DECODE);
        std::vector<float> buf(3 * static_cast<std::size_t>(natoms) + 3);
        int                size = natoms;
        rc                      = xdr3dfcoord(&xdrs, buf.data(), &size, precision, magic);
        if (size != natoms)
        {
            rc = 0;
        }
        else
        {
            std::memcpy(x, buf.data(), 3 * static_cast<std::size_t>(natoms) * sizeof(float));
        }
        const long pos = std::ftell(fp);
        *consumed      = pos < 0 ? 0 : static_cast<std::size_t>(pos);
        xdr_destroy(&xdrs);
    }
    catch (...)
    {
        rc = -2;
    }
    std::fclose(fp);
    return rc;
}

} // extern "C"

// ---------------------------------------------------------------------------
// XTC files (fileio/xtcio.cpp). Status as above: 1 success, 0 GROMACS failure,
// -2 exception. GROMACS aborts on a missing file or a wrong magic number; the Rust
// wrapper excludes both.

extern "C"
{

//! write_xtc for \p nframes frames of \p natoms atoms to a new file.
int gmxo_xtc_write_file(const char* path, int nframes, int natoms, const int64_t* steps, const float* times, const float* boxes9, const float* x, const float* precisions)
{
    try
    {
        t_fileio* fio = open_xtc(path, "w");
        int       rc  = 1;
        for (int f = 0; f < nframes && rc == 1; f++)
        {
            matrix box;
            std::memcpy(box, boxes9 + 9 * f, sizeof(box));
            std::vector<float> copy(3 * static_cast<std::size_t>(natoms) + 3);
            std::memcpy(copy.data(), x + 3 * static_cast<std::size_t>(natoms) * f, 3 * static_cast<std::size_t>(natoms) * sizeof(float));
            rc = write_xtc(fio, natoms, steps[f], times[f], box, reinterpret_cast<const rvec*>(copy.data()), precisions[f]);
        }
        close_xtc(fio);
        return rc;
    }
    catch (...)
    {
        return -2;
    }
}

//! read_first_xtc / read_next_xtc: up to \p maxFrames frames of exactly \p natoms atoms.
int gmxo_xtc_read_file(const char* path, int natoms, int maxFrames, int64_t* steps, float* times, float* boxes9, float* x, float* precisions, int* nframes)
{
    *nframes = 0;
    try
    {
        t_fileio* fio = open_xtc(path, "r");
        int       n   = 0;
        int64_t   step;
        real      time, prec;
        matrix    box;
        rvec*     xr = nullptr;
        gmx_bool  bOK;
        int       rc = 1;
        int       ok = read_first_xtc(fio, &n, &step, &time, box, &xr, &prec, &bOK);
        if (ok && n != natoms)
        {
            rc = 0;
            ok = 0;
        }
        while (ok && *nframes < maxFrames)
        {
            const int f = *nframes;
            steps[f]    = step;
            times[f]    = time;
            precisions[f] = prec;
            std::memcpy(boxes9 + 9 * f, box, sizeof(box));
            std::memcpy(x + 3 * static_cast<std::size_t>(natoms) * f, xr, 3 * static_cast<std::size_t>(natoms) * sizeof(float));
            (*nframes)++;
            ok = read_next_xtc(fio, natoms, &step, &time, box, xr, &prec, &bOK);
        }
        if (!bOK)
        {
            rc = 0;
        }
        sfree(xr);
        close_xtc(fio);
        return rc;
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"

// ---------------------------------------------------------------------------
// TRR files (fileio/trrio.cpp). Flags per frame: 1 box, 2 x, 4 v, 8 f.

extern "C"
{

int gmxo_trr_write_file(const char* path, int nframes, int natoms, const int64_t* steps, const float* times, const float* lambdas, const int* flags, const float* boxes9, const float* x, const float* v, const float* f)
{
    try
    {
        t_fileio*         fio = gmx_trr_open(path, "w");
        const std::size_t n3  = 3 * static_cast<std::size_t>(natoms);
        for (int i = 0; i < nframes; i++)
        {
            matrix box;
            std::memcpy(box, boxes9 + 9 * i, sizeof(box));
            gmx_trr_write_frame(fio, steps[i], times[i], lambdas[i], (flags[i] & 1) ? box : nullptr, natoms,
                                (flags[i] & 2) ? reinterpret_cast<const rvec*>(x + n3 * i) : nullptr,
                                (flags[i] & 4) ? reinterpret_cast<const rvec*>(v + n3 * i) : nullptr,
                                (flags[i] & 8) ? reinterpret_cast<const rvec*>(f + n3 * i) : nullptr);
        }
        gmx_trr_close(fio);
        return 1;
    }
    catch (...)
    {
        return -2;
    }
}

int gmxo_trr_read_file(const char* path, int natoms, int maxFrames, int64_t* steps, float* times, float* lambdas, int* flags, int* isDouble, float* boxes9, float* x, float* v, float* f, int* nframes)
{
    *nframes = 0;
    try
    {
        t_fileio*         fio = gmx_trr_open(path, "r");
        const std::size_t n3  = 3 * static_cast<std::size_t>(natoms);
        int               rc  = 1;
        while (*nframes < maxFrames)
        {
            gmx_trr_header_t header;
            gmx_bool         bOK;
            if (!gmx_trr_read_frame_header(fio, &header, &bOK))
            {
                if (!bOK)
                {
                    rc = 0;
                }
                break;
            }
            if (header.natoms != natoms)
            {
                rc = 0;
                break;
            }
            const int i = *nframes;
            matrix    box;
            if (!gmx_trr_read_frame_data(fio, &header, box, reinterpret_cast<rvec*>(x + n3 * i), reinterpret_cast<rvec*>(v + n3 * i), reinterpret_cast<rvec*>(f + n3 * i)))
            {
                rc = 0;
                break;
            }
            steps[i]   = header.step;
            times[i]   = header.t;
            lambdas[i] = header.lambda;
            flags[i]   = (header.box_size ? 1 : 0) | (header.x_size ? 2 : 0) | (header.v_size ? 4 : 0) | (header.f_size ? 8 : 0);
            const unsigned int any = header.box_size ? header.box_size / 9 : (header.x_size ? header.x_size : (header.v_size ? header.v_size : header.f_size)) / (3 * static_cast<unsigned int>(natoms));
            isDouble[i]            = (any == 8) ? 1 : 0;
            if (header.box_size)
            {
                std::memcpy(boxes9 + 9 * i, box, sizeof(box));
            }
            (*nframes)++;
        }
        gmx_trr_close(fio);
        return rc;
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"

// ---------------------------------------------------------------------------
// GRO files (fileio/groio.cpp). Names are exchanged in cells of 8 bytes,
// NUL-terminated. GROMACS aborts on malformed files; the Rust wrapper only passes
// files the port has parsed.

extern "C"
{

int gmxo_gro_natoms(const char* path)
{
    try
    {
        int natoms = -1;
        get_coordnum(path, &natoms);
        return natoms;
    }
    catch (...)
    {
        return -2;
    }
}

//! gmx_gro_read_conf. Arrays hold \p natoms entries; \p title holds \p titleCap bytes.
int gmxo_gro_read(const char* path, int natoms, char* title, std::size_t titleCap, int* resnr, int* resind, char* resnames8, char* names8, float* x, float* v, float* box9, int* nres)
{
    try
    {
        t_symtab symtab;
        open_symtab(&symtab);
        t_atoms atoms;
        init_t_atoms(&atoms, natoms, FALSE);
        char*  name = nullptr;
        matrix box;
        gmx_gro_read_conf(path, &symtab, &name, &atoms, reinterpret_cast<rvec*>(x), reinterpret_cast<rvec*>(v), box);
        std::memcpy(box9, box, sizeof(box));
        std::snprintf(title, titleCap, "%s", name);
        sfree(name);
        *nres = atoms.nres;
        for (int i = 0; i < natoms; i++)
        {
            const int r = atoms.atom[i].resind;
            resind[i]   = r;
            resnr[i]    = atoms.resinfo[r].nr;
            std::snprintf(resnames8 + 8 * i, 8, "%s", *atoms.resinfo[r].name);
            std::snprintf(names8 + 8 * i, 8, "%s", *atoms.atomname[i]);
        }
        done_atom(&atoms);
        done_symtab(&symtab);
        return 1;
    }
    catch (...)
    {
        return -2;
    }
}

//! write_conf_p. \p v may be null. One residue per run of equal \p resind.
int gmxo_gro_write(const char* path, const char* title, int natoms, const int* resnr, const int* resind, const char* resnames8, const char* names8, const float* x, const float* v, const float* box9)
{
    try
    {
        t_symtab symtab;
        open_symtab(&symtab);
        t_atoms atoms;
        init_t_atoms(&atoms, natoms, FALSE);
        int nres = 0;
        for (int i = 0; i < natoms; i++)
        {
            atoms.atom[i].resind = resind[i];
            atoms.atomname[i]    = put_symtab(&symtab, names8 + 8 * i);
            t_atoms_set_resinfo(&atoms, i, &symtab, resnames8 + 8 * i, resnr[i], ' ', 0, ' ');
            nres = std::max(nres, resind[i] + 1);
        }
        atoms.nres = nres;
        matrix box;
        std::memcpy(box, box9, sizeof(box));
        write_conf_p(path, title, &atoms, reinterpret_cast<const rvec*>(x), reinterpret_cast<const rvec*>(v), box);
        done_atom(&atoms);
        done_symtab(&symtab);
        return 1;
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"

// ---------------------------------------------------------------------------------
// Canonical dumps: a flat stream of labelled native-endian items that the Rust side
// rebuilds from its own data structures and compares byte for byte.
// ---------------------------------------------------------------------------------

namespace
{

std::vector<char> g_out;

void putRaw(const void* p, std::size_t n)
{
    const char* c = static_cast<const char*>(p);
    g_out.insert(g_out.end(), c, c + n);
}
void putI(int v)
{
    putRaw(&v, sizeof(v));
}
void putL(std::int64_t v)
{
    putRaw(&v, sizeof(v));
}
void putF(float v)
{
    putRaw(&v, sizeof(v));
}
void putD(double v)
{
    putRaw(&v, sizeof(v));
}
void putS(const char* s)
{
    const int n = static_cast<int>(std::strlen(s));
    putI(n);
    putRaw(s, n);
}
//! A label: marks the start of a section, to locate a difference.
void label(const char* s)
{
    putI(-0x4c41424c);
    putS(s);
}
void putIA(const int* a, std::size_t n)
{
    putI(static_cast<int>(n));
    putRaw(a, n * sizeof(int));
}
void putFA(const float* a, std::size_t n)
{
    putI(static_cast<int>(n));
    putRaw(a, n * sizeof(float));
}
void putRvecs(gmx::ArrayRef<const gmx::RVec> a)
{
    putI(static_cast<int>(a.size()));
    for (const gmx::RVec& v : a)
    {
        putF(v[0]);
        putF(v[1]);
        putF(v[2]);
    }
}
void putMatrix(const matrix m)
{
    putRaw(m, sizeof(matrix));
}

void putIlists(const InteractionLists& il)
{
    for (const auto ftype : gmx::EnumerationWrapper<InteractionFunction>{})
    {
        putIA(il[ftype].iatoms.data(), il[ftype].iatoms.size());
    }
}

void putKvtObject(const gmx::KeyValueTreeObject& obj);

void putKvtValue(const gmx::KeyValueTreeValue& v)
{
    if (v.isObject())
    {
        putI('O');
        putKvtObject(v.asObject());
    }
    else if (v.isArray())
    {
        putI('A');
        putI(static_cast<int>(v.asArray().values().size()));
        for (const auto& item : v.asArray().values())
        {
            putKvtValue(item);
        }
    }
    else if (v.isType<std::string>())
    {
        putI('s');
        putS(v.cast<std::string>().c_str());
    }
    else if (v.isType<bool>())
    {
        putI('b');
        putI(v.cast<bool>() ? 1 : 0);
    }
    else if (v.isType<char>())
    {
        putI('c');
        putI(static_cast<signed char>(v.cast<char>()));
    }
    else if (v.isType<unsigned char>())
    {
        putI('u');
        putI(v.cast<unsigned char>());
    }
    else if (v.isType<int>())
    {
        putI('i');
        putI(v.cast<int>());
    }
    else if (v.isType<std::int64_t>())
    {
        putI('l');
        putL(v.cast<std::int64_t>());
    }
    else if (v.isType<float>())
    {
        putI('f');
        putF(v.cast<float>());
    }
    else if (v.isType<double>())
    {
        putI('d');
        putD(v.cast<double>());
    }
    else
    {
        putI('?');
    }
}

void putKvtObject(const gmx::KeyValueTreeObject& obj)
{
    putI(static_cast<int>(obj.properties().size()));
    for (const auto& prop : obj.properties())
    {
        putS(prop.key().c_str());
        putKvtValue(prop.value());
    }
}

void putMtop(gmx_mtop_t& mtop)
{
    label("mtop");
    putS(*mtop.name);
    putI(mtop.natoms);
    label("ffparams");
    const gmx_ffparams_t& ff = mtop.ffparams;
    putI(ff.atnr);
    putI(ff.numTypes());
    putD(ff.reppow);
    putF(ff.fudgeQQ);
    for (int i = 0; i < ff.numTypes(); i++)
    {
        static_assert(sizeof(t_iparams) == 48, "the union image is twelve 4-byte cells");
        putI(static_cast<int>(ff.functype[i]));
        putRaw(&ff.iparams[i], sizeof(t_iparams));
    }
    label("cmap");
    putI(static_cast<int>(mtop.ffparams.cmapGrids.size()));
    for (auto& grid : mtop.ffparams.cmapGrids)
    {
        putI(static_cast<int>(grid.extent(0)));
        for (std::array<real, 4>& e : grid)
        {
            putRaw(e.data(), 4 * sizeof(real));
        }
    }
    putI(static_cast<int>(mtop.moltype.size()));
    for (const gmx_moltype_t& molt : mtop.moltype)
    {
        label("moltype");
        putS(*molt.name);
        const t_atoms& atoms = molt.atoms;
        putI(atoms.nr);
        putI(atoms.nres);
        for (int i = 0; i < atoms.nr; i++)
        {
            const t_atom& a = atoms.atom[i];
            putF(a.m);
            putF(a.q);
            putF(a.mB);
            putF(a.qB);
            putI(a.type);
            putI(a.typeB);
            putI(static_cast<int>(a.ptype));
            putI(a.resind);
            putI(a.atomnumber);
            putS(a.elem);
            putS(*atoms.atomname[i]);
            putS(*atoms.atomtype[i]);
            putS(*atoms.atomtypeB[i]);
        }
        for (int r = 0; r < atoms.nres; r++)
        {
            putS(*atoms.resinfo[r].name);
            putI(atoms.resinfo[r].nr);
            putI(atoms.resinfo[r].ic);
        }
        label("ilist");
        putIlists(molt.ilist);
        label("excls");
        putIA(molt.excls.listRangesView().data(), molt.excls.listRangesView().size());
        putIA(molt.excls.elementsView().data(), molt.excls.elementsView().size());
    }
    label("molblock");
    putI(static_cast<int>(mtop.molblock.size()));
    for (const gmx_molblock_t& molb : mtop.molblock)
    {
        putI(molb.type);
        putI(molb.nmol);
        putRvecs(molb.posres_xA);
        putRvecs(molb.posres_xB);
    }
    label("intermolecular");
    putI(mtop.bIntermolecularInteractions ? 1 : 0);
    if (mtop.bIntermolecularInteractions)
    {
        putIlists(*mtop.intermolecular_ilist);
    }
    label("groups");
    for (const auto g : gmx::keysOf(mtop.groups.groups))
    {
        putIA(mtop.groups.groups[g].data(), mtop.groups.groups[g].size());
    }
    putI(static_cast<int>(mtop.groups.groupNames.size()));
    for (char** name : mtop.groups.groupNames)
    {
        putS(*name);
    }
    for (const auto g : gmx::keysOf(mtop.groups.groupNumbers))
    {
        putI(static_cast<int>(mtop.groups.groupNumbers[g].size()));
        putRaw(mtop.groups.groupNumbers[g].data(), mtop.groups.groupNumbers[g].size());
    }
    putIA(mtop.intermolecularExclusionGroup.data(), mtop.intermolecularExclusionGroup.size());
    label("derived");
    putI(mtop.maxResiduesPerMoleculeToTriggerRenumber());
    putI(mtop.maxResNumberNotRenumbered());
    for (const MoleculeBlockIndices& m : mtop.moleculeBlockIndices)
    {
        putI(m.numAtomsPerMolecule);
        putI(m.globalAtomStart);
        putI(m.globalAtomEnd);
        putI(m.globalResidueStart);
        putI(m.residueNumberStart);
        putI(m.moleculeIndexStart);
    }
}

void putInputrec(const t_inputrec& ir)
{
    label("ir");
    putI(ir.tpxFileVersion);
    putI(static_cast<int>(ir.eI));
    putL(ir.nsteps);
    putL(ir.init_step);
    putI(ir.simulation_part);
    putI(ir.useMts ? 1 : 0);
    putI(static_cast<int>(ir.mtsLevels.size()));
    for (const auto& l : ir.mtsLevels)
    {
        putI(static_cast<int>(l.forceGroups.to_ulong()));
        putI(l.stepFactor);
    }
    putF(ir.massRepartitionFactor);
    putI(static_cast<int>(ir.ensembleTemperatureSetting));
    putF(ir.ensembleTemperature);
    putI(static_cast<int>(ir.cutoff_scheme));
    putI(ir.nstlist);
    putF(ir.rtpi);
    putI(ir.nstcomm);
    putI(static_cast<int>(ir.comm_mode));
    putI(ir.nstcgsteep);
    putI(ir.nbfgscorr);
    putD(ir.init_t);
    putD(ir.delta_t);
    putF(ir.verletbuf_tol);
    putF(ir.verletBufferPressureTolerance);
    putF(ir.rlist);
    putI(ir.useTwinRange ? 1 : 0);
    label("ir-nonbonded");
    putI(static_cast<int>(ir.coulombtype));
    putI(static_cast<int>(ir.coulomb_modifier));
    putF(ir.rcoulomb_switch);
    putF(ir.rcoulomb);
    putI(static_cast<int>(ir.vdwtype));
    putI(static_cast<int>(ir.vdw_modifier));
    putF(ir.rvdw_switch);
    putF(ir.rvdw);
    putI(static_cast<int>(ir.eDispCorr));
    putF(ir.epsilon_r);
    putF(ir.epsilon_rf);
    putF(ir.tabext);
    putI(ir.implicit_solvent ? 1 : 0);
    putF(ir.fourier_spacing);
    putI(ir.nkx);
    putI(ir.nky);
    putI(ir.nkz);
    putI(ir.pme_order);
    putF(ir.ewald_rtol);
    putF(ir.ewald_rtol_lj);
    putI(static_cast<int>(ir.ewald_geometry));
    putF(ir.epsilon_surface);
    putI(static_cast<int>(ir.ljpme_combination_rule));
    label("ir-coupling");
    putI(ir.bContinuation ? 1 : 0);
    putI(static_cast<int>(ir.etc));
    putI(ir.bPrintNHChains ? 1 : 0);
    putI(ir.nsttcouple);
    putI(static_cast<int>(ir.pressureCouplingOptions.epc));
    putI(static_cast<int>(ir.pressureCouplingOptions.epct));
    putI(ir.pressureCouplingOptions.nstpcouple);
    putF(ir.pressureCouplingOptions.tau_p);
    putMatrix(ir.pressureCouplingOptions.ref_p);
    putMatrix(ir.pressureCouplingOptions.compress);
    putI(static_cast<int>(ir.pressureCouplingOptions.refcoord_scaling));
    putRvecs(ir.posresCom);
    putRvecs(ir.posresComB);
    putI(ir.andersen_seed);
    putF(ir.shake_tol);
    label("ir-fep");
    putI(static_cast<int>(ir.efep));
    const t_lambda& f = *ir.fepvals;
    putI(f.init_fep_state);
    putD(f.init_lambda_without_states);
    putD(f.delta_lambda);
    putI(f.n_lambda);
    for (const auto g : gmx::keysOf(f.all_lambda))
    {
        putI(static_cast<int>(f.all_lambda[g].size()));
        putRaw(f.all_lambda[g].data(), f.all_lambda[g].size() * sizeof(double));
        putI(f.separate_dvdl[g] ? 1 : 0);
    }
    putF(f.sc_alpha);
    putI(f.sc_power);
    putF(f.sc_r_power);
    putF(f.sc_sigma);
    putF(f.sc_sigma_min);
    putI(f.bScCoul ? 1 : 0);
    putI(f.nstdhdl);
    putI(static_cast<int>(f.separate_dhdl_file));
    putI(static_cast<int>(f.dhdl_derivatives));
    putI(f.dh_hist_size);
    putD(f.dh_hist_spacing);
    putI(static_cast<int>(f.edHdLPrintEnergy));
    putI(static_cast<int>(f.softcoreFunction));
    putF(f.scGapsysScaleLinpointLJ);
    putF(f.scGapsysScaleLinpointQ);
    putF(f.scGapsysSigmaLJ);
    putI(f.lambda_neighbors);
    putI(f.lambda_start_n);
    putI(f.lambda_stop_n);
    label("ir-simtemp");
    putI(ir.bSimTemp ? 1 : 0);
    if (ir.bSimTemp)
    {
        const t_simtemp& s = *ir.simtempvals;
        putI(static_cast<int>(s.eSimTempScale));
        putF(s.simtemp_high);
        putF(s.simtemp_low);
        putFA(s.temperatures.data(), s.temperatures.size());
    }
    label("ir-expanded");
    putI(ir.bExpanded ? 1 : 0);
    if (ir.bExpanded)
    {
        const t_expanded& e = *ir.expandedvals;
        putFA(e.initLambdaWeights.data(), e.initLambdaWeights.size());
        putI(e.nstexpanded);
        putI(static_cast<int>(e.elmcmove));
        putI(static_cast<int>(e.elamstats));
        putI(e.lmc_repeats);
        putI(e.gibbsdeltalam);
        putI(e.lmc_forced_nstart);
        putI(e.lmc_seed);
        putF(e.mc_temp);
        putI(e.bSymmetrizedTMatrix ? 1 : 0);
        putI(e.nstTij);
        putI(e.minvarmin);
        putI(e.c_range);
        putF(e.wl_scale);
        putF(e.wl_ratio);
        putF(e.init_wl_delta);
        putI(e.bWLoneovert ? 1 : 0);
        putI(static_cast<int>(e.elmceq));
        putI(e.equil_steps);
        putI(e.equil_samples);
        putI(e.equil_n_at_lam);
        putF(e.equil_wl_delta);
        putF(e.equil_ratio);
        putFA(e.initLambdaCounts.data(), e.initLambdaCounts.size());
        putFA(e.initWlHistogramCounts.data(), e.initWlHistogramCounts.size());
    }
    label("ir-restraints");
    putI(static_cast<int>(ir.eDisre));
    putI(static_cast<int>(ir.eDisreWeighting));
    putI(ir.bDisreMixed ? 1 : 0);
    putF(ir.dr_fc);
    putF(ir.dr_tau);
    putI(ir.nstdisreout);
    putF(ir.orires_fc);
    putF(ir.orires_tau);
    putI(ir.nstorireout);
    putF(ir.em_stepsize);
    putF(ir.em_tol);
    putI(ir.bShakeSOR ? 1 : 0);
    putI(ir.niter);
    putF(ir.fc_stepsize);
    putI(static_cast<int>(ir.eConstrAlg));
    putI(ir.nProjOrder);
    putF(ir.LincsWarnAngle);
    putI(ir.nLincsIter);
    putF(ir.bd_fric);
    putL(ir.ld_seed);
    putMatrix(ir.deform);
    putF(ir.cos_accel);
    putI(ir.userint1);
    putI(ir.userint2);
    putI(ir.userint3);
    putI(ir.userint4);
    putF(ir.userreal1);
    putF(ir.userreal2);
    putF(ir.userreal3);
    putF(ir.userreal4);
    putI(ir.bAdress ? 1 : 0);
    putI(ir.bPull ? 1 : 0);
    putI(ir.bDoAwh ? 1 : 0);
    putI(ir.bRot ? 1 : 0);
    putI(ir.bIMD ? 1 : 0);
    if (ir.bIMD)
    {
        putIA(ir.imd->ind, ir.imd->nat);
    }
    label("ir-opts");
    const t_grpopts& o = ir.opts;
    putI(o.ngtc);
    putI(o.nhchainlength);
    putI(o.ngfrz);
    putI(o.ngener);
    putFA(o.nrdf, o.ngtc);
    putFA(o.ref_t, o.ngtc);
    putFA(o.tau_t, o.ngtc);
    putIA(reinterpret_cast<const int*>(o.nFreeze), 3 * static_cast<std::size_t>(o.ngfrz));
    putRvecs(o.acceleration);
    putIA(o.egp_flags, static_cast<std::size_t>(o.ngener) * o.ngener);
    for (int i = 0; i < o.ngtc; i++)
    {
        putI(static_cast<int>(o.annealing[i]));
        putI(o.anneal_npoints[i]);
        putFA(o.anneal_time[i], o.anneal_npoints[i]);
        putFA(o.anneal_temp[i], o.anneal_npoints[i]);
    }
    putI(o.ngQM);
    putI(ir.useConstantAcceleration ? 1 : 0);
    label("ir-walls");
    putI(ir.nwall);
    putI(static_cast<int>(ir.wall_type));
    putF(ir.wall_r_linpot);
    putI(ir.wall_atomtype[0]);
    putI(ir.wall_atomtype[1]);
    putF(ir.wall_density[0]);
    putF(ir.wall_density[1]);
    putF(ir.wall_ewald_zfac);
    putI(static_cast<int>(ir.eSwapCoords));
    putI(ir.bQMMM ? 1 : 0);
    label("ir-params");
    putKvtObject(*ir.params);
    label("ir-internal");
    putKvtObject(*ir.internalParameters);
    label("ir-pbc");
    putI(static_cast<int>(ir.pbcType));
    putI(ir.bPeriodicMols ? 1 : 0);
}

} // namespace

extern "C" {

//! Copies the last dump into \p buf of \p cap bytes; returns its size.
std::int64_t gmxo_out_copy(char* buf, std::size_t cap)
{
    if (buf != nullptr && cap >= g_out.size())
    {
        std::memcpy(buf, g_out.data(), g_out.size());
    }
    return static_cast<std::int64_t>(g_out.size());
}

//! The table interaction_function as a dump. Returns its size.
std::int64_t gmxo_ifunc_dump()
{
    g_out.clear();
    putI(static_cast<int>(InteractionFunction::Count));
    for (const auto ftype : gmx::EnumerationWrapper<InteractionFunction>{})
    {
        const t_interaction_function& f = interaction_function[ftype];
        putS(f.name);
        putS(f.longname);
        putI(f.nratoms);
        putI(f.nrfpA);
        putI(f.nrfpB);
        putI(static_cast<int>(f.categories));
        putI(IS_RESTRAINT_TYPE(ftype) ? 1 : 0);
    }
    return static_cast<std::int64_t>(g_out.size());
}

/*! read_tpx_state as a dump; with \p withIr 0 the parameters are not read.
 * Returns the size of the dump, or a negative number if GROMACS threw.
 * The file must be one GROMACS reads without a fatal error. */
int gmxo_tpr_rewrite(const char* in, const char* out)
{
    try
    {
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(in, &ir, &state, &mtop);
        write_tpx_state(out, &ir, &state, mtop);
        return 0;
    }
    catch (...)
    {
        return 1;
    }
}

std::int64_t gmxo_tpr_dump(const char* path, int withIr)
{
    g_out.clear();
    try
    {
        const TpxFileHeader h = readTpxHeader(path, true);
        label("header");
        putI(h.natoms);
        putI(h.ngtc);
        putI(h.fep_state);
        putF(h.lambda);
        putI(h.bIr ? 1 : 0);
        putI(h.bTop ? 1 : 0);
        putI(h.bX ? 1 : 0);
        putI(h.bV ? 1 : 0);
        putI(h.bF ? 1 : 0);
        putI(h.bBox ? 1 : 0);
        putI(h.fileVersion);
        putI(h.fileGeneration);
        putI(h.isDouble ? 1 : 0);
        putL(h.sizeOfTprBody);
        t_inputrec ir;
        t_state    state;
        gmx_mtop_t mtop;
        read_tpx_state(path, withIr != 0 ? &ir : nullptr, &state, &mtop);
        label("state");
        putMatrix(state.box);
        putMatrix(state.box_rel);
        putMatrix(state.boxv);
        putI(state.hasEntry(StateEntry::X) ? 1 : 0);
        putI(state.hasEntry(StateEntry::V) ? 1 : 0);
        if (state.hasEntry(StateEntry::X))
        {
            putRvecs(state.x);
        }
        if (state.hasEntry(StateEntry::V))
        {
            putRvecs(state.v);
        }
        putMtop(mtop);
        if (withIr != 0)
        {
            putInputrec(ir);
        }
        label("end");
        return static_cast<std::int64_t>(g_out.size());
    }
    catch (...)
    {
        return -2;
    }
}

} // extern "C"

// ---------------------------------------------------------------------------------
// Listed forces
// ---------------------------------------------------------------------------------

extern "C" {

/*! calculateSimpleBond for one function type and one interaction list.
 *
 *  iparamCells holds ntypes images of t_iparams (twelve 4-byte cells each). pbcType < 0
 *  passes a null t_pbc. flavor: 1 ForcesNoSimd, 2 ForcesAndVirialAndEnergy,
 *  3 ForcesAndEnergy. f (3 * natoms) and fshift (3 * c_numShiftVectors) are added to.
 *  The caller guarantees that indices are in range and that the function type has a
 *  kernel that needs no restraint data. Returns 0; -3 for a FENE bond beyond its maximum
 *  (gmx_fatal upstream); -1 / -2 on an exception.
 */
int gmxo_bonded(int ftype, int nbonds, const int* iatoms, const uint32_t* iparamCells, int ntypes, const float* x, const float* charge, float* f, int natoms, float* fshift, int pbcType, const float* box9, float lambda, float* dvdl, int flavor, float* energy)
{
    try
    {
        static_assert(sizeof(t_iparams) == 48, "the union image is twelve 4-byte cells");
        static_assert(sizeof(real) == sizeof(float), "the oracle is a mixed-precision build");
        std::vector<t_iparams> ip(static_cast<std::size_t>(ntypes) + 1);
        if (ntypes > 0)
        {
            std::memcpy(ip.data(), iparamCells, sizeof(t_iparams) * ntypes);
        }
        t_pbc pbc;
        if (pbcType >= 0)
        {
            set_pbc(&pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        }
        const t_pbc* pbcPtr = pbcType >= 0 ? &pbc : nullptr;
        const rvec*  xr     = reinterpret_cast<const rvec*>(x);
        const auto   type   = static_cast<InteractionFunction>(ftype);
        if (type == InteractionFunction::FENEBonds)
        {
            for (int i = 0; i < nbonds; i += 3)
            {
                rvec dx;
                if (pbcPtr)
                {
                    pbc_dx_aiuc(pbcPtr, xr[iatoms[i + 1]], xr[iatoms[i + 2]], dx);
                }
                else
                {
                    rvec_sub(xr[iatoms[i + 1]], xr[iatoms[i + 2]], dx);
                }
                const real bm  = ip[iatoms[i]].fene.bm;
                const real dr2 = iprod(dx, dx);
                // The kernel skips coincident atoms before it tests the length.
                if (dr2 == 0.0)
                {
                    continue;
                }
                if (dr2 >= bm * bm)
                {
                    return -3;
                }
            }
        }
        std::vector<real> f4(4 * static_cast<std::size_t>(natoms) + 4, 0);
        for (int i = 0; i < natoms; i++)
        {
            for (int d = 0; d < 3; d++)
            {
                f4[4 * i + d] = f[3 * i + d];
            }
        }
        // Shift forces with guard vectors on both sides: in a triclinic box the kernel can
        // index outside the 45 shift vectors (components up to +-3, +-2, +-2 give indices
        // -21 to 65). A written guard is reported instead of corrupting memory.
        const int         guard = 64, numShifts = 45;
        std::vector<real> fs(3 * (numShifts + 2 * guard), 0);
        std::memcpy(fs.data() + 3 * guard, fshift, 3 * numShifts * sizeof(real));
        *energy = calculateSimpleBond(type, nbonds, iatoms, ip.data(), xr, reinterpret_cast<rvec4*>(f4.data()), reinterpret_cast<rvec*>(fs.data() + 3 * guard), pbcPtr, lambda, dvdl,
                                      gmx::constArrayRefFromArray(charge, natoms), nullptr, nullptr, nullptr, nullptr, static_cast<BondedKernelFlavor>(flavor));
        for (int i = 0; i < natoms; i++)
        {
            for (int d = 0; d < 3; d++)
            {
                f[3 * i + d] = f4[4 * i + d];
            }
        }
        std::memcpy(fshift, fs.data() + 3 * guard, 3 * numShifts * sizeof(real));
        for (int i = 0; i < 3 * guard; i++)
        {
            uint32_t lo, hi;
            std::memcpy(&lo, &fs[i], 4);
            std::memcpy(&hi, &fs[3 * (guard + numShifts) + i], 4);
            if (lo != 0 || hi != 0)
            {
                return -4;
            }
        }
        return 0;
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

} // extern "C"

// ---------------------------------------------------------------------------------
// SETTLE
// ---------------------------------------------------------------------------------

namespace
{

//! A topology with one water molecule type, which is all SettleData reads.
void fillWaterTopology(gmx_mtop_t* mtop, float mO, float mH, float dOH, float dHH)
{
    mtop->moltype.resize(1);
    gmx_moltype_t& molt = mtop->moltype[0];
    molt.atoms.nr       = 3;
    snew(molt.atoms.atom, 3);
    for (int i = 0; i < 3; i++)
    {
        molt.atoms.atom[i].m  = i == 0 ? mO : mH;
        molt.atoms.atom[i].mB = molt.atoms.atom[i].m;
    }
    molt.ilist[InteractionFunction::SETTLE].iatoms = { 0, 0, 1, 2 };
    mtop->ffparams.iparams.resize(1);
    mtop->ffparams.iparams[0].settle.doh = dOH;
    mtop->ffparams.iparams[0].settle.dhh = dHH;
}

void putSettleParameters(const gmx::SettleParameters& p, float* out)
{
    const float v[13] = { p.mO, p.mH, p.wh, p.dOH, p.dHH, p.ra, p.rb, p.rc, p.irc2, p.imO, p.imH, p.invdOH, p.invdHH };
    std::memcpy(out, v, sizeof(v));
    std::memcpy(out + 13, p.invmat, 9 * sizeof(float));
}

} // namespace

extern "C" {

/*! csettle on the scalar path (GMX_DISABLE_SIMD_KERNELS is set while SettleData is made).
 *
 *  iatoms: nsettle entries `type, O, H, H`. masses / invmasses: natoms each. pbcType < 0:
 *  null t_pbc. v may be null. vir9 is added to when calcVirial. params22x2 receives the
 *  mass-weighted and the unit-mass parameters (13 scalars and the 3x3 matrix each).
 *  Returns 0, 1 when bErrorHasOccurred, negative on an exception.
 */
int gmxo_settle(float dOH, float dHH, int nsettle, const int* iatoms, int natoms, const float* masses, const float* invmasses, int numHomeAtoms, int pbcType, const float* box9, const float* x, float* xprime, float invdt, float* v, int calcVirial, float* vir9, float* params22x2)
{
    try
    {
        gmx_mtop_t mtop;
        fillWaterTopology(&mtop, masses[iatoms[1]], masses[iatoms[2]], dOH, dHH);
        setenv("GMX_DISABLE_SIMD_KERNELS", "1", 1);
        gmx::SettleData settled(mtop);
        unsetenv("GMX_DISABLE_SIMD_KERNELS");
        InteractionList il;
        il.iatoms.assign(iatoms, iatoms + 4 * nsettle);
        settled.setConstraints(il, numHomeAtoms, gmx::constArrayRefFromArray(masses, natoms), gmx::constArrayRefFromArray(invmasses, natoms));
        putSettleParameters(settled.parametersMassWeighted(), params22x2);
        putSettleParameters(settled.parametersAllMasses1(), params22x2 + 22);

        gmx::PaddedVector<gmx::RVec> xp(natoms), xpp(natoms), vp(v ? natoms : 0);
        std::memcpy(xp.data(), x, 3 * sizeof(float) * natoms);
        std::memcpy(xpp.data(), xprime, 3 * sizeof(float) * natoms);
        if (v)
        {
            std::memcpy(vp.data(), v, 3 * sizeof(float) * natoms);
        }
        t_pbc pbc;
        if (pbcType >= 0)
        {
            set_pbc(&pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        }
        tensor vir;
        std::memcpy(vir, vir9, sizeof(vir));
        bool error = false;
        gmx::csettle(settled, 1, 0, pbcType >= 0 ? &pbc : nullptr, xp.constArrayRefWithPadding(), xpp.arrayRefWithPadding(), invdt,
                     v ? vp.arrayRefWithPadding() : gmx::ArrayRefWithPadding<gmx::RVec>(), calcVirial != 0, vir, &error);
        std::memcpy(xprime, xpp.data(), 3 * sizeof(float) * natoms);
        if (v)
        {
            std::memcpy(v, vp.data(), 3 * sizeof(float) * natoms);
        }
        std::memcpy(vir9, vir, sizeof(vir));
        return error ? 1 : 0;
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

/*! settle_proj. forForce selects ConstraintVariable::Force, otherwise Velocities.
 *  derp (3 * natoms) is corrected in place; vir9 is added to.
 */
int gmxo_settle_proj(float dOH, float dHH, int nsettle, const int* iatoms, int natoms, const float* masses, const float* invmasses, int forForce, int pbcType, const float* box9, const float* x, const float* der, float* derp, int calcvirAtomEnd, float* vir9)
{
    try
    {
        gmx_mtop_t mtop;
        fillWaterTopology(&mtop, masses[iatoms[1]], masses[iatoms[2]], dOH, dHH);
        gmx::SettleData settled(mtop);
        InteractionList il;
        il.iatoms.assign(iatoms, iatoms + 4 * nsettle);
        settled.setConstraints(il, natoms, gmx::constArrayRefFromArray(masses, natoms), gmx::constArrayRefFromArray(invmasses, natoms));
        t_pbc pbc;
        if (pbcType >= 0)
        {
            set_pbc(&pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        }
        tensor vir;
        std::memcpy(vir, vir9, sizeof(vir));
        std::vector<gmx::RVec> derCopy(natoms);
        std::memcpy(derCopy.data(), der, 3 * sizeof(float) * natoms);
        gmx::settle_proj(settled, forForce ? gmx::ConstraintVariable::Force : gmx::ConstraintVariable::Velocities, nsettle, iatoms, pbcType >= 0 ? &pbc : nullptr,
                         gmx::arrayRefFromArray(reinterpret_cast<const gmx::RVec*>(x), natoms), derCopy,
                         gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(derp), natoms), calcvirAtomEnd, vir);
        std::memcpy(vir9, vir, sizeof(vir));
        return 0;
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

} // extern "C"

// ---------------------------------------------------------------------------------
// Leap-frog update
// ---------------------------------------------------------------------------------

extern "C" {

//! What the update's SIMD kernel does in this build: 0 no SIMD, 1 fused, 2 unfused fma.
int gmxo_simd_update_kind()
{
#if GMX_SIMD && GMX_SIMD_HAVE_REAL
    return GMX_SIMD_HAVE_FMA ? 1 : 2;
#else
    return 0;
#endif
}

/*! Update::update_coords for integrator md, one thread, no constraints.
 *
 *  lambda: ngtc velocity scaling factors (tcstat[].lambda); nhVxi: ngtc Nose-Hoover
 *  velocities; cTC, cAcc: natoms group indices or null for "all in group 0".
 *  accelKind: 0 none, 1 groups (ngacc x 3 accelerations), 2 cosine (cosAccel != 0).
 *  partiallyFrozen: declares a freeze group frozen in y only, which selects the kernel
 *  with per-dimension inverse masses. v is updated in place; xprime receives xp.
 */
int gmxo_update_md(int natoms, float dt, int64_t step, int etc, int epc, int nsttcouple, int nstpcouple, int ngtc, const float* lambda, const double* nhVxi, const unsigned short* cTC, int accelKind, int ngacc, const float* acceleration, const unsigned short* cAcc, float cosAccel, float vcos, int partiallyFrozen, const float* box9, const float* prM9, const float* invMass, const float* invMassPerDim, const float* x, float* v, const float* f, float* xprime)
{
    try
    {
        gmx_omp_nthreads_set(ModuleMultiThread::Update, 1);
        t_inputrec ir;
        ir.eI                             = IntegrationAlgorithm::MD;
        ir.delta_t                        = dt;
        ir.etc                            = static_cast<TemperatureCoupling>(etc);
        ir.pressureCouplingOptions.epc    = static_cast<PressureCoupling>(epc);
        ir.nsttcouple                     = nsttcouple;
        ir.pressureCouplingOptions.nstpcouple = nstpcouple;
        ir.opts.ngtc                      = ngtc;
        ir.opts.ngfrz                     = 1;
        // The destructor walks these per temperature coupling group.
        snew(ir.opts.anneal_time, ngtc);
        snew(ir.opts.anneal_temp, ngtc);
        // Read by the constructor with Andersen coupling.
        snew(ir.opts.tau_t, ngtc);
        snew(ir.opts.ref_t, ngtc);
        snew(ir.opts.nFreeze, 1);
        ir.opts.nFreeze[0][YY] = partiallyFrozen ? 1 : 0;
        ir.cos_accel               = accelKind == 2 ? cosAccel : 0;
        ir.useConstantAcceleration = accelKind == 1;
        if (accelKind == 1)
        {
            ir.opts.acceleration.resize(ngacc);
            std::memcpy(ir.opts.acceleration.data(), acceleration, 3 * sizeof(float) * ngacc);
        }
        clear_mat(ir.deform);

        std::vector<real> refT(ngtc, 300);
        gmx_ekindata_t    ekind(refT, EnsembleTemperatureSetting::NotAvailable, 0, false, ir.cos_accel, 1);
        for (int i = 0; i < ngtc; i++)
        {
            ekind.tcstat[i].lambda = lambda[i];
        }
        ekind.cosacc.cos_accel = ir.cos_accel;
        ekind.cosacc.vcos      = vcos;

        gmx::Update update(ir, ekind, nullptr);
        update.updateAfterPartition(natoms, {},
                                    cTC ? gmx::constArrayRefFromArray(cTC, natoms) : gmx::ArrayRef<const unsigned short>(),
                                    cAcc ? gmx::constArrayRefFromArray(cAcc, natoms) : gmx::ArrayRef<const unsigned short>());

        t_state state;
        state.x.resizeWithPadding(natoms);
        state.v.resizeWithPadding(natoms);
        std::memcpy(state.x.data(), x, 3 * sizeof(float) * natoms);
        std::memcpy(state.v.data(), v, 3 * sizeof(float) * natoms);
        std::memcpy(state.box, box9, sizeof(matrix));
        state.nosehoover_vxi.assign(nhVxi, nhVxi + ngtc);
        gmx::PaddedVector<gmx::RVec> fp(natoms);
        std::memcpy(fp.data(), f, 3 * sizeof(float) * natoms);
        // The SIMD kernel loads whole registers of inverse masses.
        std::vector<real, gmx::AlignedAllocator<real>> invMassPadded(natoms + 64, 0);
        std::memcpy(invMassPadded.data(), invMass, sizeof(float) * natoms);
        std::vector<ParticleType> ptype(natoms, ParticleType::Atom);
        gmx::Matrix3x3            M;
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                M(i, j) = prM9[3 * i + j];
            }
        }
        update.update_coords(ir, step, natoms, ptype, gmx::constArrayRefFromArray(invMassPadded.data(), natoms),
                             gmx::constArrayRefFromArray(reinterpret_cast<const gmx::RVec*>(invMassPerDim), natoms), &state,
                             fp.constArrayRefWithPadding(), nullptr, &ekind, M, etrtPOSITION, nullptr, false);
        std::memcpy(v, state.v.data(), 3 * sizeof(float) * natoms);
        std::memcpy(xprime, update.xp()->data(), 3 * sizeof(float) * natoms);
        return 0;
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

} // extern "C"

// ---------------------------------------------------------------------------------
// SHAKE
// ---------------------------------------------------------------------------------

extern "C" {

/*! constrain_shake. iatoms: ncon entries `type, i, j`; dA, dB: ntypes constraint lengths;
 *  sblock: nblocks + 1 boundaries in constraints. sor3: omega, delta, gamma (in and out).
 *  econq: 0 positions, 1 velocities. v may be null. lagr receives ncon multipliers.
 *  Returns 1 when constrained, 0 when SHAKE failed, negative on an exception.
 */
int gmxo_shake(int ncon, const int* iatoms, int ntypes, const float* dA, const float* dB, int nblocks, const int* sblock, int natoms, const float* invmass, float shakeTol, int fep, double deltaT, int sor, float* sor3, int pbcType, const float* box9, const float* x, float* prime, float lambda, float* dvdl, float invdt, float* v, int calcVir, float* vir9, int econq, float* lagr)
{
    try
    {
        gmx_ffparams_t ffparams;
        ffparams.iparams.resize(ntypes);
        ffparams.functype.resize(ntypes, InteractionFunction::Constraints);
        for (int i = 0; i < ntypes; i++)
        {
            ffparams.iparams[i].constr.dA = dA[i];
            ffparams.iparams[i].constr.dB = dB[i];
        }
        InteractionDefinitions idef(ffparams);
        idef.il[InteractionFunction::Constraints].iatoms.assign(iatoms, iatoms + 3 * ncon);

        gmx::shakedata shaked;
        shaked.omega = sor3[0];
        shaked.delta = sor3[1];
        shaked.gamma = sor3[2];
        shaked.sblock.clear();
        for (int i = 0; i <= nblocks; i++)
        {
            shaked.sblock.push_back(3 * sblock[i]);
        }
        shaked.scaled_lagrange_multiplier.assign(ncon, 0);

        t_inputrec ir;
        ir.shake_tol = shakeTol;
        ir.efep      = fep ? FreeEnergyPerturbationType::Yes : FreeEnergyPerturbationType::No;
        ir.delta_t   = deltaT;
        ir.bShakeSOR = sor != 0;

        t_pbc pbc;
        if (pbcType >= 0)
        {
            set_pbc(&pbc, static_cast<PbcType>(pbcType), asMatrix(box9));
        }
        t_nrnb nrnb;
        tensor vir;
        std::memcpy(vir, vir9, sizeof(vir));
        const auto xr     = gmx::constArrayRefFromArray(reinterpret_cast<const gmx::RVec*>(x), natoms);
        const auto primer = gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(prime), natoms);
        const auto vr = v ? gmx::arrayRefFromArray(reinterpret_cast<gmx::RVec*>(v), natoms) : gmx::ArrayRef<gmx::RVec>();
        const bool ok = gmx::constrain_shake(nullptr, &shaked, gmx::constArrayRefFromArray(invmass, natoms), idef, ir, xr, primer, primer,
                                             pbcType >= 0 ? &pbc : nullptr, &nrnb, lambda, dvdl, invdt, vr, calcVir != 0, vir, false,
                                             econq == 0 ? gmx::ConstraintVariable::Positions : gmx::ConstraintVariable::Velocities);
        std::memcpy(vir9, vir, sizeof(vir));
        std::memcpy(lagr, shaked.scaled_lagrange_multiplier.data(), sizeof(float) * ncon);
        sor3[0] = shaked.omega;
        sor3[1] = shaked.delta;
        sor3[2] = shaked.gamma;
        return ok ? 1 : 0;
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

} // extern "C"

