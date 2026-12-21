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
#include <vector>

#include "gromacs/fileio/groio.h"
#include "gromacs/fileio/trrio.h"
#include "gromacs/fileio/xdrf.h"
#include "gromacs/fileio/xtcio.h"
#include "gromacs/math/units.h"
#include "gromacs/topology/atoms.h"
#include "gromacs/topology/symtab.h"
#include "gromacs/pbcutil/ishift.h"
#include "gromacs/pbcutil/pbc.h"
#include "gromacs/random/normaldistribution.h"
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
 *  Caller must not combine screw PBC with cells (gmx_incons exits). */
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
void gmxo_pbc_dx(int pbcType, const float* box9, const float* x1, const float* x2, std::size_t n, float* dx)
{
    t_pbc pbc;
    fillPbc(&pbc, pbcType, nullptr, 0, box9);
    for (std::size_t i = 0; i < n; i++)
    {
        pbc_dx(&pbc, x1 + 3 * i, x2 + 3 * i, dx + 3 * i);
    }
}

void gmxo_pbc_dx_d(int pbcType, const float* box9, const double* x1, const double* x2, std::size_t n, double* dx)
{
    t_pbc pbc;
    fillPbc(&pbc, pbcType, nullptr, 0, box9);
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

