//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 1991- The GROMACS Authors
// and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
// Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
//
// GROMACS is free software; you can redistribute it and/or
// modify it under the terms of the GNU Lesser General Public License
// as published by the Free Software Foundation; either version 2.1
// of the License, or (at your option) any later version.
//
// GROMACS is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with GROMACS; if not, see
// https://www.gnu.org/licenses, or write to the Free Software Foundation,
// Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
//
// If you want to redistribute modifications to GROMACS, please
// consider that scientific software is very special. Version
// control is crucial - bugs must be traceable. We will be happy to
// consider code for inclusion in the official distribution, but
// derived work must not be called official GROMACS. Details are found
// in the README & COPYING files - if they are missing, get the
// official version at https://www.gromacs.org.
//
// To help us fund GROMACS development, we humbly ask that you cite
// the research papers on the package. Check out https://www.gromacs.org.
//
//
// Ported to Rust for gromacs-rs by the Gaussian R&D Team.
// Ported from: src/gromacs/fileio/libxdrf.cpp @ ee69e670
// Ported from: src/gromacs/fileio/xdrf.h @ ee69e670

//! Compressed coordinates of XTC files (`xdr3dfcoord`).
//!
//! Coordinates are multiplied by a precision (1000 per nm by default), rounded to
//! integers and packed: each atom either as a triple inside the bounding box of the
//! frame, or, when it is close to its predecessor, as a small difference. The notion of
//! "small" adapts along the frame, and the first two atoms of a close run are swapped
//! (which shortens the differences in water molecules written oxygen first).
//!
//! The compression is lossy by the rounding only. Both directions are tolerance class
//! **T0**: the bytes written equal those of GROMACS, and decoding the same bytes gives
//! the same floats.
//!
//! # Deviations from upstream, all where upstream has undefined behaviour or fails
//!
//! * A coordinate that does not fit a 32-bit integer after scaling, a NaN, or a frame
//!   whose extent overflows: upstream converts out-of-range floats to `int` (undefined),
//!   writes the frame and returns failure. Here nothing is written and
//!   [`GmxError::Range`] is returned.
//! * When all neighbouring atoms are more than 2,642,245 integer units apart, upstream
//!   reads one element past its table of sizes (`magicints[73]`). Here the table index
//!   is limited to its last entry; such frames still decode with GROMACS.
//! * Reading corrupted data: upstream can write past its buffers, index the table out
//!   of range or shift by the word width. Here every such case is
//!   [`GmxError::InvalidInput`] or [`GmxError::FileIo`].
//! * A stored atom count larger than the caller allows is an error
//!   ([`GmxError::InconsistentInput`]); upstream prints a warning and writes past the
//!   caller's buffer. A smaller count is accepted, as upstream.
//! * A 32-bit field (extents of 2^30 units and more) is read with a mask of all ones;
//!   upstream computes `1 << 32`, which is undefined.

// Index loops over the three dimensions mirror the upstream code.
#![allow(clippy::needless_range_loop)]

use gmx_core::{GmxError, GmxResult, RVec};

use crate::xdr::{XdrReader, XdrWriter};

/// Largest atom count the 1995 format can hold (`XTC_1995_MAX_NATOMS`).
pub const XTC_1995_MAX_NATOMS: usize = 298_261_617;

/// Frames of at most this many atoms are stored as plain floats.
pub const MAX_UNCOMPRESSED_ATOMS: usize = 9;

/// The two XTC format generations, named by the magic number that starts a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XtcMagic {
    /// 1995 (`XTC_MAGIC`): 32-bit length of the compressed data.
    V1995,
    /// 2023 (`XTC_NEW_MAGIC`): 64-bit length, for frames beyond 298,261,617 atoms.
    V2023,
}

impl XtcMagic {
    /// The number stored in the file.
    #[must_use]
    pub const fn number(self) -> i32 {
        match self {
            Self::V1995 => 1995,
            Self::V2023 => 2023,
        }
    }

    /// The format for a magic number read from a file.
    #[must_use]
    pub const fn from_number(n: i32) -> Option<Self> {
        match n {
            1995 => Some(Self::V1995),
            2023 => Some(Self::V2023),
            _ => None,
        }
    }

    /// The format GROMACS chooses for a frame of `natoms` atoms.
    #[must_use]
    pub const fn for_atoms(natoms: usize) -> Self {
        if natoms > XTC_1995_MAX_NATOMS { Self::V2023 } else { Self::V1995 }
    }
}

/// Sizes of the "small" difference cubes; entries below [`FIRSTIDX`] are unused.
const MAGICINTS: [i32; 73] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 101, 128, 161, 203, 256,
    322, 406, 512, 645, 812, 1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321,
    13003, 16384, 20642, 26007, 32768, 41285, 52015, 65536, 82570, 104_031, 131_072, 165_140,
    208_063, 262_144, 330_280, 416_127, 524_287, 660_561, 832_255, 1_048_576, 1_321_122, 1_664_510,
    2_097_152, 2_642_245, 3_329_021, 4_194_304, 5_284_491, 6_658_042, 8_388_607, 10_568_983,
    13_316_085, 16_777_216,
];
const FIRSTIDX: i32 = 9;
/// One past the last table index (`LASTIDX` upstream).
const LASTIDX: i32 = MAGICINTS.len() as i32;

#[inline]
fn magic(idx: i32) -> i32 {
    MAGICINTS[idx as usize]
}

/// `std::nextafterf(float(INT_MAX), 0)`: the largest float below 2^31.
const MAX_ABSOLUTE_INT: f32 = 2_147_483_520.0;

/// Bit-level output (`DataBuffer` and `sendBits`).
struct BitWriter {
    data: Vec<u8>,
    lastbits: i32,
    lastbyte: u32,
}

impl BitWriter {
    fn with_capacity(bytes: usize) -> Self {
        Self { data: Vec::with_capacity(bytes), lastbits: 0, lastbyte: 0 }
    }

    /// Append `num` as `num_of_bits` bits (`sendBits`). As upstream, `num` is not masked:
    /// it must be non-negative and below `2^num_of_bits`, which the codec guarantees.
    fn send_bits(&mut self, mut num_of_bits: i32, num: i32) {
        let mut lastbyte = self.lastbyte;
        let mut lastbits = self.lastbits;
        while num_of_bits >= 8 {
            // `send_ints` pads with up to 63 zero bits in one call; upstream then shifts
            // an `int` by 32 or more (undefined, zero in practice). Zero here.
            let top = num.checked_shr((num_of_bits - 8) as u32).unwrap_or(0);
            lastbyte = (lastbyte << 8) | top as u32;
            self.data.push((lastbyte >> lastbits) as u8);
            num_of_bits -= 8;
        }
        if num_of_bits > 0 {
            lastbyte = (lastbyte << num_of_bits) | num as u32;
            lastbits += num_of_bits;
            if lastbits >= 8 {
                lastbits -= 8;
                self.data.push((lastbyte >> lastbits) as u8);
            }
        }
        self.lastbits = lastbits;
        self.lastbyte = lastbyte;
    }

    /// Pack three small unsigned integers into `num_of_bits` bits by multiplying them
    /// into one multi-byte number (`sendInts`).
    fn send_ints(&mut self, num_of_bits: i32, sizes: [u32; 3], nums: [u32; 3]) -> GmxResult<()> {
        let mut bytes = [0u32; 32];
        let mut tmp = nums[0];
        let mut num_of_bytes = 0usize;
        loop {
            bytes[num_of_bytes] = tmp & 0xff;
            num_of_bytes += 1;
            tmp >>= 8;
            if tmp == 0 {
                break;
            }
        }
        for i in 1..3 {
            if nums[i] >= sizes[i] {
                return Err(GmxError::Internal(format!(
                    "Major breakdown in sendInts num {} doesn't match size {}",
                    nums[i], sizes[i]
                )));
            }
            // One-step multiply.
            tmp = nums[i];
            let mut bytecnt = 0usize;
            while bytecnt < num_of_bytes {
                tmp = bytes[bytecnt].wrapping_mul(sizes[i]).wrapping_add(tmp);
                bytes[bytecnt] = tmp & 0xff;
                tmp >>= 8;
                bytecnt += 1;
            }
            while tmp != 0 {
                bytes[bytecnt] = tmp & 0xff;
                bytecnt += 1;
                tmp >>= 8;
            }
            num_of_bytes = bytecnt;
        }
        let nbytes = num_of_bytes as i32;
        if num_of_bits >= nbytes * 8 {
            for b in &bytes[..num_of_bytes] {
                self.send_bits(8, *b as i32);
            }
            self.send_bits(num_of_bits - nbytes * 8, 0);
        } else {
            for b in &bytes[..num_of_bytes - 1] {
                self.send_bits(8, *b as i32);
            }
            let remaining = num_of_bits - (nbytes - 1) * 8;
            if remaining < 0 {
                return Err(GmxError::Internal(
                    "sendInts: value does not fit the requested number of bits".to_owned(),
                ));
            }
            self.send_bits(remaining, bytes[num_of_bytes - 1] as i32);
        }
        Ok(())
    }

    /// The bytes, with the last partial byte left-aligned.
    fn finish(mut self) -> Vec<u8> {
        if self.lastbits > 0 {
            self.data.push((self.lastbyte << (8 - self.lastbits)) as u8);
        }
        self.data
    }
}

/// Number of bits needed for values up to `size` (`sizeOfInt`).
///
/// Upstream shifts a signed `int` left until it passes `size`; for sizes of 2^30 and
/// more the shift wraps and the answer is 32, one more than needed. Preserved, because
/// it determines the layout of frames with a huge extent.
fn size_of_int(size: i32) -> i32 {
    let mut num = 1_i32;
    let mut num_of_bits = 0;
    while size >= num && num_of_bits < 32 {
        num_of_bits += 1;
        num = num.wrapping_shl(1);
    }
    num_of_bits
}

/// Number of bits needed for three values below `sizes` packed by multiplication
/// (`sizeOfInts`).
fn size_of_ints(sizes: [u32; 3]) -> u32 {
    let mut bytes = [0u32; 32];
    let mut num_of_bytes = 1usize;
    bytes[0] = 1;
    for size in sizes {
        let mut tmp = 0u32;
        let mut bytecnt = 0usize;
        while bytecnt < num_of_bytes {
            tmp = bytes[bytecnt].wrapping_mul(size).wrapping_add(tmp);
            bytes[bytecnt] = tmp & 0xff;
            tmp >>= 8;
            bytecnt += 1;
        }
        while tmp != 0 {
            bytes[bytecnt] = tmp & 0xff;
            bytecnt += 1;
            tmp >>= 8;
        }
        num_of_bytes = bytecnt;
    }
    let mut num = 1u32;
    let mut num_of_bits = 0u32;
    num_of_bytes -= 1;
    while bytes[num_of_bytes] >= num {
        num_of_bits += 1;
        num *= 2;
    }
    num_of_bits + num_of_bytes as u32 * 8
}

/// How the bounding-box triple of an atom is stored.
#[derive(Clone, Copy)]
struct BoxCoding {
    /// Extent of the frame per dimension, plus one.
    sizeint: [u32; 3],
    /// Bits of the packed triple, or zero when each component is stored on its own.
    bitsize: u32,
    /// Bits per component when `bitsize` is zero.
    bitsizeint: [u32; 3],
}

impl BoxCoding {
    fn new(minint: [i32; 3], maxint: [i32; 3]) -> Self {
        let sizeint = [0, 1, 2].map(|d| maxint[d].wrapping_sub(minint[d]).wrapping_add(1) as u32);
        // Check if one of the sizes is too big to be multiplied.
        if (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00ff_ffff {
            let bitsizeint = sizeint.map(|s| size_of_int(s as i32) as u32);
            Self { sizeint, bitsize: 0, bitsizeint }
        } else {
            // A corrupt file can make this zero; upstream then takes the per-component
            // path with zero bits each, and so does this.
            Self { sizeint, bitsize: size_of_ints(sizeint), bitsizeint: [0; 3] }
        }
    }
}

/// Round a coordinate to the nearest integer in precision units, as upstream: the
/// product in `float`, the half in `double`, the sum back in `float`, then truncation.
#[inline]
fn quantise(x: f32, precision: f32) -> Option<i32> {
    let scaled = f64::from(x * precision);
    let lf = if x >= 0.0 { scaled + 0.5 } else { scaled - 0.5 } as f32;
    // NaN fails this comparison too.
    if lf.abs() <= MAX_ABSOLUTE_INT { Some(lf as i32) } else { None }
}

#[inline]
fn absdiff(a: i32, b: i32) -> i32 {
    a.wrapping_sub(b).wrapping_abs()
}

fn range_error() -> GmxError {
    GmxError::Range(
        "coordinates do not fit the XTC integer range at this precision (or are not finite)"
            .to_owned(),
    )
}

/// Write one frame of coordinates (`xdr3dfcoord`, encoding).
///
/// Writes the atom count and, for more than nine atoms, the precision and the
/// compressed data; up to nine atoms are written as plain floats.
///
/// # Errors
/// * [`GmxError::Api`] if the frame has more atoms than `magic` allows.
/// * [`GmxError::Range`] if a coordinate cannot be represented (see the module docs).
///
/// On error nothing is appended to `w`.
pub fn write_compressed_coords(
    w: &mut XdrWriter,
    x: &[RVec],
    precision: f32,
    magic_number: XtcMagic,
) -> GmxResult<()> {
    let start = w.len();
    encode(w, x, precision, magic_number).inspect_err(|_| w.truncate(start))
}

fn encode(w: &mut XdrWriter, x: &[RVec], precision: f32, magic_number: XtcMagic) -> GmxResult<()> {
    let size = i32::try_from(x.len())
        .map_err(|_| GmxError::Api(format!("an XTC frame cannot hold {} atoms", x.len())))?;
    if x.len() > XTC_1995_MAX_NATOMS && magic_number != XtcMagic::V2023 {
        return Err(GmxError::Api(format!(
            "Cannot write a system with {size} atoms in a frame without using the new XTC magic \
             number (2023)."
        )));
    }
    w.write_i32(size);
    // When the number of coordinates is small, don't try to compress.
    if x.len() <= MAX_UNCOMPRESSED_ATOMS {
        w.write_f32_slice(x.as_flattened());
        return Ok(());
    }
    w.write_f32(precision);

    let mut ip: Vec<i32> = Vec::with_capacity(x.len() * 3);
    let mut minint = [i32::MAX; 3];
    let mut maxint = [i32::MIN; 3];
    let mut mindiff = i32::MAX;
    let mut old = [0_i32; 3];
    for (atom, xi) in x.iter().enumerate() {
        let mut l = [0_i32; 3];
        for d in 0..3 {
            l[d] = quantise(xi[d], precision).ok_or_else(range_error)?;
            minint[d] = minint[d].min(l[d]);
            maxint[d] = maxint[d].max(l[d]);
        }
        ip.extend_from_slice(&l);
        let diff = absdiff(old[0], l[0])
            .wrapping_add(absdiff(old[1], l[1]))
            .wrapping_add(absdiff(old[2], l[2]));
        if diff < mindiff && atom > 0 {
            mindiff = diff;
        }
        old = l;
    }
    for v in minint.iter().chain(&maxint) {
        w.write_i32(*v);
    }
    if (0..3).any(|d| maxint[d] as f32 - minint[d] as f32 >= MAX_ABSOLUTE_INT) {
        // Turning values into unsigned by subtracting minint would overflow.
        return Err(range_error());
    }
    let coding = BoxCoding::new(minint, maxint);

    // Upstream lets the index run one past the table (undefined); see the module docs.
    let mut smallidx = FIRSTIDX;
    while smallidx < LASTIDX - 1 && magic(smallidx) < mindiff {
        smallidx += 1;
    }
    w.write_i32(smallidx);

    let maxidx = (LASTIDX - 1).min(smallidx + 8);
    let minidx = maxidx - 8; // often this equals smallidx
    let mut smaller = magic(FIRSTIDX.max(smallidx - 1)) / 2;
    let mut smallnum = magic(smallidx) / 2;
    let mut sizesmall = [magic(smallidx) as u32; 3];
    let larger = magic(maxidx) / 2;

    // Upstream allocates 1.2 ints per coordinate for the bit buffer.
    let mut buffer = BitWriter::with_capacity(ip.len() * 4 + 16);
    let mut prevcoord = [0_i32; 3];
    let mut prevrun = -1_i32;
    let mut tmpcoord = [0_u32; 30];
    let n = x.len();
    let mut i = 0usize;
    while i < n {
        let mut is_small = false;
        let mut t = i * 3; // index of `thiscoord` in `ip`
        let mut is_smaller: i32 = if smallidx < maxidx
            && i >= 1
            && absdiff(ip[t], prevcoord[0]) < larger
            && absdiff(ip[t + 1], prevcoord[1]) < larger
            && absdiff(ip[t + 2], prevcoord[2]) < larger
        {
            1
        } else if smallidx > minidx {
            -1
        } else {
            0
        };
        if i + 1 < n
            && absdiff(ip[t], ip[t + 3]) < smallnum
            && absdiff(ip[t + 1], ip[t + 4]) < smallnum
            && absdiff(ip[t + 2], ip[t + 5]) < smallnum
        {
            // Interchange first with second atom for better compression of water.
            ip.swap(t, t + 3);
            ip.swap(t + 1, t + 4);
            ip.swap(t + 2, t + 5);
            is_small = true;
        }
        for d in 0..3 {
            tmpcoord[d] = ip[t + d].wrapping_sub(minint[d]) as u32;
        }
        if coding.bitsize == 0 {
            for d in 0..3 {
                buffer.send_bits(coding.bitsizeint[d] as i32, tmpcoord[d] as i32);
            }
        } else {
            buffer.send_ints(
                coding.bitsize as i32,
                coding.sizeint,
                [tmpcoord[0], tmpcoord[1], tmpcoord[2]],
            )?;
        }
        prevcoord = [ip[t], ip[t + 1], ip[t + 2]];
        t += 3;
        i += 1;

        let mut run = 0usize;
        if !is_small && is_smaller == -1 {
            is_smaller = 0;
        }
        while is_small && run < 8 * 3 {
            let d = [0, 1, 2].map(|k| ip[t + k].wrapping_sub(prevcoord[k]));
            if is_smaller == -1 {
                // Upstream squares in `int`, which overflows (undefined) once the
                // differences pass 26,754 units; exact here.
                let r2: i64 = d.iter().map(|v| i64::from(*v) * i64::from(*v)).sum();
                if r2 >= i64::from(smaller) * i64::from(smaller) {
                    is_smaller = 0;
                }
            }
            for k in 0..3 {
                tmpcoord[run] = d[k].wrapping_add(smallnum) as u32;
                run += 1;
            }
            prevcoord = [ip[t], ip[t + 1], ip[t + 2]];
            i += 1;
            t += 3;
            is_small = i < n
                && absdiff(ip[t], prevcoord[0]) < smallnum
                && absdiff(ip[t + 1], prevcoord[1]) < smallnum
                && absdiff(ip[t + 2], prevcoord[2]) < smallnum;
        }
        let run_i32 = run as i32;
        if run_i32 != prevrun || is_smaller != 0 {
            prevrun = run_i32;
            buffer.send_bits(1, 1); // flag the change in run-length
            buffer.send_bits(5, run_i32 + is_smaller + 1);
        } else {
            buffer.send_bits(1, 0); // flag the fact that the run-length did not change
        }
        for k in (0..run).step_by(3) {
            buffer.send_ints(
                smallidx,
                sizesmall,
                [tmpcoord[k], tmpcoord[k + 1], tmpcoord[k + 2]],
            )?;
        }
        if is_smaller != 0 {
            smallidx += is_smaller;
            if is_smaller < 0 {
                smallnum = smaller;
                smaller = magic(smallidx - 1) / 2;
            } else {
                smaller = smallnum;
                smallnum = magic(smallidx) / 2;
            }
            sizesmall = [magic(smallidx) as u32; 3];
        }
    }
    let data = buffer.finish();

    // The new format stores the length as 64 bits, whatever the system size.
    match magic_number {
        XtcMagic::V2023 => w.write_i64(data.len() as i64),
        XtcMagic::V1995 => w.write_i32(i32::try_from(data.len()).map_err(|_| {
            GmxError::Range(
                "compressed frame exceeds the 32-bit length of the 1995 format".to_owned(),
            )
        })?),
    }
    w.write_opaque(&data);
    Ok(())
}

/// Bit-level input (`receiveBits`, `receiveInts`).
///
/// Upstream keeps the last byte read and a count of unused bits in it. That is a
/// most-significant-bit-first reader, written here as a bit position, which allows
/// reading a machine word at a time; the results are the same.
struct BitReader<'a> {
    data: &'a [u8],
    /// Position of the next bit, counted from the start of `data`.
    bitpos: usize,
}

fn truncated() -> GmxError {
    GmxError::InvalidInput(
        "Cannot read trajectory, file possibly corrupted: compressed coordinate data ends early"
            .to_owned(),
    )
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bitpos: 0 }
    }

    /// The next 64 bits, first bit in the top position, without consuming them.
    /// `None` if fewer than eight bytes are left from the current byte.
    #[inline]
    fn peek64(&self) -> Option<u64> {
        let byte = self.bitpos >> 3;
        let chunk = self.data.get(byte..byte + 8)?;
        let mut b = [0u8; 8];
        b.copy_from_slice(chunk);
        Some(u64::from_be_bytes(b) << (self.bitpos & 7))
    }

    /// Near the end of the data: bit by bit.
    #[cold]
    fn receive_bits_slow(&mut self, num_of_bits: u32) -> GmxResult<u32> {
        let end = self.bitpos + num_of_bits as usize;
        if end > self.data.len() * 8 {
            return Err(truncated());
        }
        let mut num = 0u32;
        for pos in self.bitpos..end {
            let bit = (self.data[pos >> 3] >> (7 - (pos & 7))) & 1;
            num = (num << 1) | u32::from(bit);
        }
        self.bitpos = end;
        Ok(num)
    }

    /// Read `num_of_bits` (at most 32) bits as an unsigned number (`receiveBits`).
    ///
    /// Upstream computes the mask `(1 << 32) - 1` for a 32-bit field, which is
    /// undefined; here all 32 bits are returned.
    #[inline]
    fn receive_bits(&mut self, num_of_bits: u32) -> GmxResult<u32> {
        debug_assert!(num_of_bits <= 32);
        if num_of_bits == 0 {
            return Ok(0);
        }
        match self.peek64() {
            Some(w) => {
                self.bitpos += num_of_bits as usize;
                Ok((w >> (64 - num_of_bits)) as u32)
            }
            None => self.receive_bits_slow(num_of_bits),
        }
    }

    /// Unpack three integers packed by `send_ints` (`receiveInts`).
    ///
    /// The packed number is stored as whole bytes, least significant first, then the
    /// remaining high bits. Upstream divides it by the sizes with byte-wise long
    /// division, which is exact integer division; here that is one machine division
    /// when the number fits 56 bits, and the byte-wise form otherwise.
    #[inline]
    fn receive_ints(&mut self, num_of_bits: u32, sizes: [u32; 3]) -> GmxResult<[i32; 3]> {
        if sizes[1] == 0 || sizes[2] == 0 {
            let i = if sizes[2] == 0 { 2 } else { 1 };
            return Err(GmxError::InvalidInput(format!(
                "Cannot read trajectory, file possibly corrupted: the size of encoded integer \
                 {i} is zero."
            )));
        }
        if num_of_bits == 0 {
            return Ok([0; 3]);
        }
        if num_of_bits <= 56
            && let Some(w) = self.peek64()
        {
            let full_bytes = (num_of_bits - 1) / 8;
            let rest = num_of_bits - 8 * full_bytes; // 1..=8 bits
            let low = if full_bytes == 0 {
                0
            } else {
                w.swap_bytes() & (u64::MAX >> (64 - 8 * full_bytes))
            };
            let high = (w << (8 * full_bytes)) >> (64 - rest);
            let mut v = low | (high << (8 * full_bytes));
            self.bitpos += num_of_bits as usize;
            let mut nums = [0_i32; 3];
            if let Ok(mut v32) = u32::try_from(v) {
                nums[2] = (v32 % sizes[2]) as i32;
                v32 /= sizes[2];
                nums[1] = (v32 % sizes[1]) as i32;
                nums[0] = (v32 / sizes[1]) as i32;
            } else {
                nums[2] = (v % u64::from(sizes[2])) as i32;
                v /= u64::from(sizes[2]);
                nums[1] = (v % u64::from(sizes[1])) as i32;
                // Upstream keeps the low four bytes of the quotient.
                nums[0] = (v / u64::from(sizes[1])) as u32 as i32;
            }
            return Ok(nums);
        }
        self.receive_ints_bytewise(num_of_bits, sizes)
    }

    /// `receiveInts` as upstream writes it.
    fn receive_ints_bytewise(
        &mut self,
        mut num_of_bits: u32,
        sizes: [u32; 3],
    ) -> GmxResult<[i32; 3]> {
        // Bit counts come from `size_of_ints` (at most 72) or the table index (below 73).
        let mut bytes = [0u32; 32];
        let mut num_of_bytes = 0usize;
        while num_of_bits > 8 {
            bytes[num_of_bytes] = self.receive_bits(8)?;
            num_of_bytes += 1;
            num_of_bits -= 8;
        }
        if num_of_bits > 0 {
            bytes[num_of_bytes] = self.receive_bits(num_of_bits)?;
            num_of_bytes += 1;
        }
        let mut nums = [0_i32; 3];
        for i in (1..3).rev() {
            let mut num = 0u32;
            for j in (0..num_of_bytes).rev() {
                num = (num << 8) | bytes[j];
                let p = num / sizes[i];
                bytes[j] = p;
                num = num.wrapping_sub(p.wrapping_mul(sizes[i]));
            }
            nums[i] = num as i32;
        }
        nums[0] = (bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24)) as i32;
        Ok(nums)
    }
}

fn corrupt(what: &str) -> GmxError {
    GmxError::InvalidInput(format!("Cannot read trajectory, file possibly corrupted: {what}"))
}

/// Read one frame of coordinates (`xdr3dfcoord`, decoding).
///
/// Returns the coordinates and the precision stored with them; the precision is `-1`
/// for a frame of at most nine atoms, which is stored uncompressed. With `max_natoms`
/// (the size of the buffer a GROMACS caller passes) a frame of more atoms is refused;
/// one of fewer atoms is returned as it is, as upstream.
///
/// # Errors
/// * [`GmxError::FileIo`] if the data end early.
/// * [`GmxError::InconsistentInput`] if the atom count exceeds `max_natoms`.
/// * [`GmxError::InvalidInput`] if the data are corrupted.
///
/// On error the position of `r` is unchanged.
pub fn read_compressed_coords(
    r: &mut XdrReader<'_>,
    max_natoms: Option<usize>,
    magic_number: XtcMagic,
) -> GmxResult<(Vec<RVec>, f32)> {
    let start = r.position();
    decode(r, max_natoms, magic_number).inspect_err(|_| {
        // `start` was a valid position a moment ago.
        let _ = r.seek(start);
    })
}

fn decode(
    r: &mut XdrReader<'_>,
    max_natoms: Option<usize>,
    magic_number: XtcMagic,
) -> GmxResult<(Vec<RVec>, f32)> {
    let lsize_i32 = r.read_i32()?;
    let lsize = usize::try_from(lsize_i32)
        .map_err(|_| corrupt(&format!("negative number of atoms ({lsize_i32})")))?;
    if let Some(max) = max_natoms
        && lsize > max
    {
        return Err(GmxError::InconsistentInput(format!(
            "wrong number of coordinates in xdr3dfcoord; {max} arg vs {lsize} in file"
        )));
    }
    if lsize > XTC_1995_MAX_NATOMS && magic_number != XtcMagic::V2023 {
        return Err(GmxError::InvalidInput(format!(
            "Inconsistent input or file format. Cannot read a system with {lsize} atoms in a \
             frame without using the new XTC magic number (2023)."
        )));
    }
    if lsize <= MAX_UNCOMPRESSED_ATOMS {
        let mut x = vec![[0.0_f32; 3]; lsize];
        r.read_f32_into(x.as_flattened_mut())?;
        return Ok((x, -1.0));
    }
    let precision = r.read_f32()?;
    let mut minint = [0_i32; 3];
    let mut maxint = [0_i32; 3];
    for v in minint.iter_mut().chain(&mut maxint) {
        *v = r.read_i32()?;
    }
    let coding = BoxCoding::new(minint, maxint);

    let mut smallidx = r.read_i32()?;
    if !(0..LASTIDX).contains(&smallidx) {
        return Err(corrupt(&format!("invalid size index {smallidx}")));
    }
    let mut smaller = magic(FIRSTIDX.max(smallidx - 1)) / 2;
    let mut smallnum = magic(smallidx) / 2;
    let mut sizesmall = [magic(smallidx) as u32; 3];

    let length = match magic_number {
        XtcMagic::V2023 => usize::try_from(r.read_i64()?).ok(),
        XtcMagic::V1995 => usize::try_from(r.read_i32()?).ok(),
    }
    .ok_or_else(|| corrupt("negative length of the compressed data"))?;
    let data = r.read_opaque(length)?;
    // Every atom takes at least one bit, so this bounds the allocation below.
    if lsize as u128 > 8 * data.len() as u128 {
        return Err(truncated());
    }

    let mut buffer = BitReader::new(data);
    let inv_precision = (1.0 / f64::from(precision)) as f32;
    let to_float = |c: [i32; 3]| c.map(|v| v as f32 * inv_precision);
    // Normal frames take more than eight bits per atom; damaged ones may claim more
    // atoms than that, and then the vector grows only as far as decoding gets.
    let mut x: Vec<RVec> = Vec::with_capacity(lsize.min(data.len()));
    // Upstream writes past its output for a corrupt run length; here that is an error.
    let push = |x: &mut Vec<RVec>, c: [i32; 3]| -> GmxResult<()> {
        if x.len() >= lsize {
            return Err(corrupt("more coordinates than atoms"));
        }
        x.push(to_float(c));
        Ok(())
    };
    let mut run = 0_i32;
    while x.len() < lsize {
        let mut thiscoord = if coding.bitsize == 0 {
            [
                buffer.receive_bits(coding.bitsizeint[0])? as i32,
                buffer.receive_bits(coding.bitsizeint[1])? as i32,
                buffer.receive_bits(coding.bitsizeint[2])? as i32,
            ]
        } else {
            buffer.receive_ints(coding.bitsize, coding.sizeint)?
        };
        for d in 0..3 {
            thiscoord[d] = thiscoord[d].wrapping_add(minint[d]);
        }
        let mut prevcoord = thiscoord;

        let flag = buffer.receive_bits(1)?;
        let mut is_smaller = 0;
        if flag == 1 {
            run = buffer.receive_bits(5)? as i32;
            is_smaller = run % 3;
            run -= is_smaller;
            is_smaller -= 1;
        }
        if run > 0 {
            for k in (0..run).step_by(3) {
                thiscoord = buffer.receive_ints(smallidx as u32, sizesmall)?;
                for d in 0..3 {
                    thiscoord[d] = thiscoord[d].wrapping_add(prevcoord[d].wrapping_sub(smallnum));
                }
                if k == 0 {
                    // Interchange first with second atom, undoing the swap of the writer.
                    std::mem::swap(&mut thiscoord, &mut prevcoord);
                    push(&mut x, prevcoord)?;
                } else {
                    prevcoord = thiscoord;
                }
                push(&mut x, thiscoord)?;
            }
        } else {
            push(&mut x, thiscoord)?;
        }
        smallidx += is_smaller;
        if !(0..LASTIDX).contains(&smallidx) {
            return Err(corrupt(&format!("invalid size index {smallidx}")));
        }
        if is_smaller < 0 {
            smallnum = smaller;
            smaller = if smallidx > FIRSTIDX { magic(smallidx - 1) / 2 } else { 0 };
        } else if is_smaller > 0 {
            smaller = smallnum;
            smallnum = magic(smallidx) / 2;
        }
        sizesmall = [magic(smallidx) as u32; 3];
    }
    Ok((x, precision))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (SplitMix64); the test kit depends on this crate's
    /// layer only through dev-dependencies, so unit tests keep to `std`.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn word_reader_equals_the_bytewise_reader() {
        let mut st = 7u64;
        let data: Vec<u8> = (0..4096).map(|_| next(&mut st) as u8).collect();
        for _ in 0..200_000 {
            let bits = (next(&mut st) % 73) as u32;
            let start = (next(&mut st) % (8 * 4096)) as usize;
            let mut sizes = [0u32; 3];
            for s in &mut sizes {
                *s = 1 + (next(&mut st) % (1 << (1 + next(&mut st) % 24))) as u32;
            }
            let mut fast = BitReader { data: &data, bitpos: start };
            let mut slow = BitReader { data: &data, bitpos: start };
            // Starts in the last eight bytes use the bit-by-bit fallback, and reads
            // past the end must fail in both.
            let a = fast.receive_ints(bits, sizes);
            let b = slow.receive_ints_bytewise(bits, sizes);
            assert_eq!(a.is_ok(), start + bits as usize <= 8 * data.len());
            assert_eq!(a.is_ok(), b.is_ok(), "{bits} bits at {start}");
            if let (Ok(a), Ok(b)) = (a, b) {
                assert_eq!(a, b, "{bits} bits at {start}, sizes {sizes:?}");
                assert_eq!(fast.bitpos, slow.bitpos);
                assert_eq!(fast.bitpos, start + bits as usize);
            }
        }
    }

    #[test]
    fn bit_reader_reads_most_significant_bit_first_up_to_the_last_bit() {
        let data = [0b1010_0000, 0xff, 0x00, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde];
        let mut r = BitReader::new(&data);
        assert_eq!(r.receive_bits(1).unwrap(), 1);
        assert_eq!(r.receive_bits(3).unwrap(), 0b010);
        assert_eq!(r.receive_bits(0).unwrap(), 0);
        assert_eq!(r.receive_bits(12).unwrap(), 0x0ff);
        assert_eq!(r.receive_bits(32).unwrap(), 0x0012_3456);
        assert_eq!(r.receive_bits(32).unwrap(), 0x789a_bcde);
        assert!(r.receive_bits(1).is_err());
        assert_eq!(r.bitpos, 80);
        // A zero size is refused before anything is read.
        let mut r = BitReader::new(&data);
        assert!(r.receive_ints(20, [5, 0, 5]).is_err());
        assert!(r.receive_ints(20, [5, 5, 0]).is_err());
        assert_eq!(r.receive_ints(0, [0, 5, 5]).unwrap(), [0, 0, 0]);
        assert_eq!(r.bitpos, 0);
    }

    #[test]
    fn bit_writer_and_reader_are_inverse() {
        let mut st = 99u64;
        let mut w = BitWriter::with_capacity(0);
        let mut items = Vec::new();
        for _ in 0..5000 {
            let sizes = [0, 1, 2].map(|_| 1 + (next(&mut st) % 0x00ff_ffff) as u32);
            let nums = sizes.map(|s| (next(&mut st) % u64::from(s)) as u32);
            let bits = size_of_ints(sizes);
            w.send_ints(bits as i32, sizes, nums).unwrap();
            let single = (next(&mut st) % 33) as i32;
            // Values are below 2^31 and below 2^bits, as in the codec: like upstream,
            // `send_bits` does not mask its argument.
            let value = (next(&mut st) as u32) & (((1u64 << single.min(31)) - 1) as u32);
            w.send_bits(single, value as i32);
            items.push((sizes, nums, bits, single, value));
        }
        let data = w.finish();
        let mut r = BitReader::new(&data);
        for (sizes, nums, bits, single, value) in items {
            assert_eq!(r.receive_ints(bits, sizes).unwrap().map(|v| v as u32), nums);
            assert_eq!(r.receive_bits(single as u32).unwrap(), value);
        }
        assert!(data.len() * 8 - r.bitpos < 8);
    }

    #[test]
    fn size_functions_match_upstream_values() {
        assert_eq!(size_of_int(0), 0);
        assert_eq!(size_of_int(1), 1);
        assert_eq!(size_of_int(255), 8);
        assert_eq!(size_of_int(256), 9);
        assert_eq!(size_of_int(0x0100_0000), 25);
        // The signed shift wraps: one bit more than needed from 2^30 on.
        assert_eq!(size_of_int((1 << 30) - 1), 30);
        assert_eq!(size_of_int(1 << 30), 32);
        assert_eq!(size_of_int(i32::MAX), 32);
        assert_eq!(size_of_ints([1, 1, 1]), 1);
        assert_eq!(size_of_ints([2, 2, 2]), 4);
        assert_eq!(size_of_ints([256, 256, 256]), 25);
        assert_eq!(size_of_ints([0x00ff_ffff; 3]), 72);
        assert_eq!(size_of_ints([0, 7, 9]), 0);
    }

    #[test]
    fn quantisation_rounds_half_away_from_zero_in_float() {
        assert_eq!(quantise(0.0, 1000.0), Some(0));
        assert_eq!(quantise(-0.0, 1000.0), Some(0));
        assert_eq!(quantise(0.0005, 1000.0), Some(1));
        assert_eq!(quantise(-0.0005, 1000.0), Some(-1));
        assert_eq!(quantise(1.2344, 1000.0), Some(1234));
        assert_eq!(quantise(2_147_483.5, 1000.0), Some(2_147_483_520));
        assert_eq!(quantise(2_147_483.7, 1000.0), None);
        assert_eq!(quantise(-2_147_483.7, 1000.0), None);
        assert_eq!(quantise(f32::NAN, 1000.0), None);
        assert_eq!(quantise(1.0, f32::INFINITY), None);
        assert_eq!(MAX_ABSOLUTE_INT.to_bits(), (2_147_483_648.0_f32).to_bits() - 1);
    }
}
