// SPDX-License-Identifier: LGPL-2.1-or-later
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
// Ported from: src/gromacs/serialization/inmemoryserializer.cpp @ ee69e670

//! The two encodings of a run input file: XDR (`XdrSerializer`; the header, and all of files
//! older than GROMACS 2020) and the in-memory big-endian encoding (`InMemorySerializer`,
//! `InMemoryDeserializer`) of the body that newer files embed as one opaque block.

use gmx_core::{GmxError, GmxResult, RVec};

/// A reader of one of the two encodings.
pub(crate) struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    /// XDR encoding; otherwise the in-memory encoding.
    xdr: bool,
    /// Reals are stored as `double`.
    double: bool,
}

fn eof() -> GmxError {
    GmxError::FileIo("unexpected end of the data".into())
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(data: &'a [u8], xdr: bool, double: bool) -> Self {
        Self { data, pos: 0, xdr, double }
    }

    pub(crate) fn set_double(&mut self, double: bool) {
        self.double = double;
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    pub(crate) fn take(&mut self, n: usize) -> GmxResult<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or_else(eof)?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> GmxResult<[u8; N]> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    pub(crate) fn int(&mut self) -> GmxResult<i32> {
        Ok(i32::from_be_bytes(self.array()?))
    }

    pub(crate) fn int64(&mut self) -> GmxResult<i64> {
        Ok(i64::from_be_bytes(self.array()?))
    }

    /// `doBool`: an `int` in XDR, one byte in memory.
    pub(crate) fn bool(&mut self) -> GmxResult<bool> {
        if self.xdr { Ok(self.int()? != 0) } else { Ok(self.take(1)?[0] != 0) }
    }

    /// `doUChar`: `xdr_u_char` stores an `unsigned int` and keeps its low byte.
    pub(crate) fn uchar(&mut self) -> GmxResult<u8> {
        if self.xdr { Ok(self.int()? as u8) } else { Ok(self.take(1)?[0]) }
    }

    /// `doUShort`: `xdr_u_short` stores an `unsigned int` and keeps its low 16 bits.
    pub(crate) fn ushort(&mut self) -> GmxResult<u16> {
        if self.xdr { Ok(self.int()? as u16) } else { Ok(u16::from_be_bytes(self.array()?)) }
    }

    pub(crate) fn float(&mut self) -> GmxResult<f32> {
        Ok(f32::from_be_bytes(self.array()?))
    }

    pub(crate) fn double(&mut self) -> GmxResult<f64> {
        Ok(f64::from_be_bytes(self.array()?))
    }

    /// `doReal` of a single-precision build: a `double` in the file is narrowed.
    pub(crate) fn real(&mut self) -> GmxResult<f32> {
        if self.double { Ok(self.double()? as f32) } else { self.float() }
    }

    pub(crate) fn rvec(&mut self) -> GmxResult<RVec> {
        Ok([self.real()?, self.real()?, self.real()?])
    }

    /// Bytes one stored real takes.
    fn real_size(&self) -> usize {
        if self.double { 8 } else { 4 }
    }

    /// Checks that `n` items of at least `item_bytes` each can still follow, so that a
    /// damaged count cannot ask for an absurd allocation.
    pub(crate) fn check_count(&self, n: i64, item_bytes: usize, what: &str) -> GmxResult<usize> {
        let n = usize::try_from(n).map_err(|_| {
            GmxError::InvalidInput(format!("negative number of {what} ({n}) in the file"))
        })?;
        match n.checked_mul(item_bytes) {
            Some(bytes) if bytes <= self.remaining() => Ok(n),
            _ => Err(GmxError::InvalidInput(format!(
                "the file claims {n} {what}, more than it has data for"
            ))),
        }
    }

    /// Reads an `int` count of items of at least `item_bytes` each.
    pub(crate) fn count(&mut self, item_bytes: usize, what: &str) -> GmxResult<usize> {
        let n = self.int()?;
        self.check_count(i64::from(n), item_bytes, what)
    }

    /// Reads an `int` count where upstream treats a negative value as zero (its loops and
    /// `if (n > 0)` guards simply do not run).
    pub(crate) fn count_or_zero(&mut self, item_bytes: usize, what: &str) -> GmxResult<usize> {
        let n = self.int()?;
        self.check_count(i64::from(n.max(0)), item_bytes, what)
    }

    pub(crate) fn int_array(&mut self, n: usize) -> GmxResult<Vec<i32>> {
        self.check_count(n as i64, 4, "integers")?;
        (0..n).map(|_| self.int()).collect()
    }

    pub(crate) fn real_array(&mut self, n: usize) -> GmxResult<Vec<f32>> {
        self.check_count(n as i64, self.real_size(), "reals")?;
        (0..n).map(|_| self.real()).collect()
    }

    pub(crate) fn double_array(&mut self, n: usize) -> GmxResult<Vec<f64>> {
        self.check_count(n as i64, 8, "doubles")?;
        (0..n).map(|_| self.double()).collect()
    }

    pub(crate) fn rvec_array(&mut self, n: usize) -> GmxResult<Vec<RVec>> {
        self.check_count(n as i64, 3 * self.real_size(), "vectors")?;
        (0..n).map(|_| self.rvec()).collect()
    }

    pub(crate) fn uchar_array(&mut self, n: usize) -> GmxResult<Vec<u8>> {
        self.check_count(n as i64, if self.xdr { 4 } else { 1 }, "bytes")?;
        (0..n).map(|_| self.uchar()).collect()
    }

    /// Bytes one stored `unsigned char` takes.
    pub(crate) fn uchar_size(&self) -> usize {
        if self.xdr { 4 } else { 1 }
    }

    /// `doString`. XDR: an `int` holding the length plus one, then an XDR string; in
    /// memory: a 64-bit length and the bytes. Bytes that are not UTF-8 are replaced.
    pub(crate) fn string(&mut self) -> GmxResult<String> {
        let bytes = if self.xdr {
            let with_nul = self.int()?;
            if with_nul < 1 {
                return Err(GmxError::InvalidInput(format!(
                    "string length {with_nul} in the file"
                )));
            }
            let len = u32::from_be_bytes(self.array()?) as usize;
            if len > with_nul as usize {
                return Err(GmxError::FileIo(
                    "a string in the file is longer than announced".into(),
                ));
            }
            let s = self.take(len)?;
            self.take((4 - len % 4) % 4)?;
            // What `c_str()` shows of the upstream std::string.
            &s[..s.iter().position(|&b| b == 0).unwrap_or(len).min((with_nul - 1) as usize)]
        } else {
            let len = u64::from_be_bytes(self.array()?);
            let len =
                usize::try_from(len).ok().filter(|&l| l <= self.remaining()).ok_or_else(eof)?;
            self.take(len)?
        };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// `doOpaque` of the XDR encoding: the bytes, padded to a multiple of four.
    pub(crate) fn xdr_opaque(&mut self, n: usize) -> GmxResult<&'a [u8]> {
        let s = self.take(n)?;
        self.take((4 - n % 4) % 4)?;
        Ok(s)
    }
}

/// A writer of one of the two encodings, in single precision.
pub(crate) struct Encoder {
    data: Vec<u8>,
    /// XDR encoding; otherwise the in-memory encoding.
    xdr: bool,
}

/// A number of items as the `int` that the files have.
fn stored_count(n: usize) -> GmxResult<i32> {
    i32::try_from(n).map_err(|_| GmxError::InvalidInput(format!("{n} items are too many")))
}

impl Encoder {
    pub(crate) fn new(xdr: bool) -> Self {
        Self { data: Vec::new(), xdr }
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    fn put(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    pub(crate) fn int(&mut self, v: i32) {
        self.put(&v.to_be_bytes());
    }

    pub(crate) fn int64(&mut self, v: i64) {
        self.put(&v.to_be_bytes());
    }

    pub(crate) fn count(&mut self, n: usize) -> GmxResult<()> {
        self.int(stored_count(n)?);
        Ok(())
    }

    pub(crate) fn uchar(&mut self, v: u8) {
        if self.xdr { self.int(i32::from(v)) } else { self.put(&[v]) }
    }

    /// `doChar`: `xdr_char` stores an `int`.
    pub(crate) fn char(&mut self, v: i8) {
        if self.xdr { self.int(i32::from(v)) } else { self.put(&v.to_be_bytes()) }
    }

    pub(crate) fn bool(&mut self, v: bool) {
        self.uchar(u8::from(v));
    }

    pub(crate) fn ushort(&mut self, v: u16) {
        if self.xdr { self.int(i32::from(v)) } else { self.put(&v.to_be_bytes()) }
    }

    pub(crate) fn real(&mut self, v: f32) {
        self.put(&v.to_be_bytes());
    }

    pub(crate) fn double(&mut self, v: f64) {
        self.put(&v.to_be_bytes());
    }

    pub(crate) fn ints(&mut self, v: &[i32]) {
        v.iter().for_each(|&v| self.int(v));
    }

    pub(crate) fn reals(&mut self, v: &[f32]) {
        v.iter().for_each(|&v| self.real(v));
    }

    pub(crate) fn doubles(&mut self, v: &[f64]) {
        v.iter().for_each(|&v| self.double(v));
    }

    pub(crate) fn rvecs(&mut self, v: &[RVec]) {
        self.reals(v.as_flattened());
    }

    /// `doOpaque`.
    pub(crate) fn opaque(&mut self, v: &[u8]) {
        self.put(v);
        if self.xdr {
            self.put(&[0; 3][..(4 - v.len() % 4) % 4]);
        }
    }

    /// `doString`. A string with a NUL could not be read again.
    pub(crate) fn string(&mut self, v: &str) -> GmxResult<()> {
        if v.contains('\0') {
            return Err(GmxError::InvalidInput(format!("NUL in a string: {v:?}")));
        }
        if self.xdr {
            self.count(v.len() + 1)?;
            self.count(v.len())?;
        } else {
            self.put(&(v.len() as u64).to_be_bytes());
        }
        self.opaque(v.as_bytes());
        Ok(())
    }
}

/// Items that are read or written by the same code (`ISerializer`).
pub(crate) trait Codec {
    fn do_int(&mut self, v: &mut i32) -> GmxResult<()>;
    fn do_int64(&mut self, v: &mut i64) -> GmxResult<()>;
    fn do_bool(&mut self, v: &mut bool) -> GmxResult<()>;
    fn do_real(&mut self, v: &mut f32) -> GmxResult<()>;
    fn do_double(&mut self, v: &mut f64) -> GmxResult<()>;
    fn do_string(&mut self, v: &mut String) -> GmxResult<()>;
    /// The length of a list with items of at least `item_bytes`: `n` when writing.
    fn do_count(&mut self, n: usize, item_bytes: usize, what: &str) -> GmxResult<usize>;
    /// Fails if fewer than `n` items of at least `item_bytes` can follow.
    fn expect(&self, n: usize, item_bytes: usize, what: &str) -> GmxResult<()>;

    fn do_rvec(&mut self, v: &mut RVec) -> GmxResult<()> {
        v.iter_mut().try_for_each(|v| self.do_real(v))
    }

    /// A list after its length.
    fn do_list<T: Default + Clone>(
        &mut self,
        list: &mut Vec<T>,
        item_bytes: usize,
        what: &str,
        mut item: impl FnMut(&mut Self, &mut T) -> GmxResult<()>,
    ) -> GmxResult<()>
    where
        Self: Sized,
    {
        let n = self.do_count(list.len(), item_bytes, what)?;
        list.resize(n, T::default());
        list.iter_mut().try_for_each(|v| item(self, v))
    }
}

impl Codec for Decoder<'_> {
    fn do_int(&mut self, v: &mut i32) -> GmxResult<()> {
        *v = self.int()?;
        Ok(())
    }
    fn do_int64(&mut self, v: &mut i64) -> GmxResult<()> {
        *v = self.int64()?;
        Ok(())
    }
    fn do_bool(&mut self, v: &mut bool) -> GmxResult<()> {
        *v = self.bool()?;
        Ok(())
    }
    fn do_real(&mut self, v: &mut f32) -> GmxResult<()> {
        *v = self.real()?;
        Ok(())
    }
    fn do_double(&mut self, v: &mut f64) -> GmxResult<()> {
        *v = self.double()?;
        Ok(())
    }
    fn do_string(&mut self, v: &mut String) -> GmxResult<()> {
        *v = self.string()?;
        Ok(())
    }
    fn do_count(&mut self, _: usize, item_bytes: usize, what: &str) -> GmxResult<usize> {
        self.count(item_bytes, what)
    }
    fn expect(&self, n: usize, item_bytes: usize, what: &str) -> GmxResult<()> {
        self.check_count(n as i64, item_bytes, what).map(|_| ())
    }
}

impl Codec for Encoder {
    fn do_int(&mut self, v: &mut i32) -> GmxResult<()> {
        self.int(*v);
        Ok(())
    }
    fn do_int64(&mut self, v: &mut i64) -> GmxResult<()> {
        self.int64(*v);
        Ok(())
    }
    fn do_bool(&mut self, v: &mut bool) -> GmxResult<()> {
        self.bool(*v);
        Ok(())
    }
    fn do_real(&mut self, v: &mut f32) -> GmxResult<()> {
        self.real(*v);
        Ok(())
    }
    fn do_double(&mut self, v: &mut f64) -> GmxResult<()> {
        self.double(*v);
        Ok(())
    }
    fn do_string(&mut self, v: &mut String) -> GmxResult<()> {
        self.string(v)
    }
    fn do_count(&mut self, n: usize, _: usize, _: &str) -> GmxResult<usize> {
        self.count(n)?;
        Ok(n)
    }
    fn expect(&self, _: usize, _: usize, _: &str) -> GmxResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_encodings_differ_in_small_items() {
        let bytes = [0, 0, 1, 7, 0, 0, 0, 2, 0x12, 0x34];
        let mut x = Decoder::new(&bytes, true, false);
        assert!(x.bool().unwrap());
        assert_eq!(x.uchar().unwrap(), 2);
        assert!(x.int().is_err());
        let mut m = Decoder::new(&bytes, false, false);
        assert!(!m.bool().unwrap());
        assert!(!m.bool().unwrap());
        assert_eq!(m.uchar().unwrap(), 1);
        assert_eq!(m.uchar().unwrap(), 7);
        assert_eq!(m.int().unwrap(), 2);
        assert_eq!(m.ushort().unwrap(), 0x1234);
        assert_eq!(m.remaining(), 0);
    }

    #[test]
    fn what_is_written_is_read_again() {
        for xdr in [true, false] {
            let mut e = Encoder::new(xdr);
            e.uchar(200);
            e.bool(true);
            e.ushort(65_000);
            e.string("five!").unwrap();
            e.rvecs(&[[1.0, -2.0, 0.5]]);
            e.string("").unwrap();
            e.int64(-3);
            assert!(e.string("a\0b").is_err());
            let bytes = e.into_bytes();
            assert!(!xdr || bytes.len().is_multiple_of(4));
            let mut d = Decoder::new(&bytes, xdr, false);
            assert_eq!((d.uchar().unwrap(), d.bool().unwrap()), (200, true));
            assert_eq!(d.ushort().unwrap(), 65_000);
            assert_eq!(d.string().unwrap(), "five!");
            assert_eq!(d.rvec().unwrap(), [1.0, -2.0, 0.5]);
            assert_eq!((d.string().unwrap(), d.int64().unwrap()), (String::new(), -3));
            assert_eq!(d.remaining(), 0);
        }
    }

    #[test]
    fn strings_and_reals() {
        let mut b = vec![0, 0, 0, 3, 0, 0, 0, 2, b'h', b'i', 0, 0];
        b.extend_from_slice(&1.5f64.to_be_bytes());
        let mut x = Decoder::new(&b, true, true);
        assert_eq!(x.string().unwrap(), "hi");
        assert_eq!(x.real().unwrap(), 1.5);
        let mut b = 2u64.to_be_bytes().to_vec();
        b.extend_from_slice(b"ok");
        let mut m = Decoder::new(&b, false, false);
        assert_eq!(m.string().unwrap(), "ok");
        let b = u64::MAX.to_be_bytes();
        assert!(Decoder::new(&b, false, false).string().is_err());
        let b = [0xff, 0xff, 0xff, 0xff];
        let mut d = Decoder::new(&b, false, false);
        assert!(d.count(4, "things").is_err());
        let b = [0, 0, 0, 9];
        assert!(Decoder::new(&b, false, false).count(1, "things").is_err());
    }
}
