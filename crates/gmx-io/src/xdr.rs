// SPDX-License-Identifier: LGPL-2.1-or-later
//! XDR primitives (RFC 4506) on byte buffers.
//!
//! GROMACS stores XTC, TRR, EDR, TPR and checkpoint files as XDR streams: every item
//! is big-endian and occupies a multiple of four bytes. This module writes and reads
//! the item types GROMACS uses. It is written from the format definition, not
//! translated from the Sun RPC sources GROMACS bundles, and is compared byte for byte
//! with them through the oracle (tolerance class T0).
//!
//! | GROMACS call | Here | Bytes |
//! |---|---|---|
//! | `xdr_int`, `xdr_int32` | `write_i32` / `read_i32` | 4 |
//! | `xdr_u_int` | `write_u32` / `read_u32` | 4 |
//! | `xdr_int64` | `write_i64` / `read_i64` | 8 (high word first) |
//! | `xdr_float` | `write_f32` / `read_f32` | 4 (IEEE 754) |
//! | `xdr_double` | `write_f64` / `read_f64` | 8 (IEEE 754) |
//! | `xdr_opaque` | `write_opaque` / `read_opaque` | n, zero-padded to 4 |
//! | `xdr_string` | `write_string` / `read_string` | 4 (length) + opaque |
//! | `xdr_vector` of floats | `write_f32_slice` / `read_f32_into` | 4 each |

use gmx_core::{GmxError, GmxResult};

/// Size of one XDR unit in bytes.
pub const XDR_UNIT: usize = 4;

/// Bytes of zero padding that follow `len` opaque bytes.
#[must_use]
pub const fn padding(len: usize) -> usize {
    (XDR_UNIT - len % XDR_UNIT) % XDR_UNIT
}

/// Appends XDR items to a growing byte buffer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct XdrWriter {
    buf: Vec<u8>,
}

impl XdrWriter {
    /// An empty writer.
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// An empty writer with room for `bytes` bytes.
    #[must_use]
    pub fn with_capacity(bytes: usize) -> Self {
        Self { buf: Vec::with_capacity(bytes) }
    }

    /// The bytes written so far.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// The bytes written, consuming the writer.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Number of bytes written so far (always a multiple of four).
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// True if nothing has been written.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Drop everything written after the first `len` bytes (to undo a failed item).
    pub fn truncate(&mut self, len: usize) {
        self.buf.truncate(len);
    }

    /// `xdr_int`.
    pub fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    /// `xdr_u_int`.
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    /// `xdr_int64`: the high 32 bits, then the low 32 bits.
    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    /// `xdr_float`.
    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_bits().to_be_bytes());
    }

    /// `xdr_double`.
    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_bits().to_be_bytes());
    }

    /// `xdr_vector` of floats: each element as `xdr_float`, no length prefix.
    pub fn write_f32_slice(&mut self, v: &[f32]) {
        self.buf.reserve(v.len() * XDR_UNIT);
        for x in v {
            self.write_f32(*x);
        }
    }

    /// `xdr_opaque`: the bytes, then zero padding to a multiple of four. No length.
    pub fn write_opaque(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
        self.buf.resize(self.buf.len() + padding(bytes.len()), 0);
    }

    /// `xdr_string`: the length as `u32`, then the bytes as opaque data.
    ///
    /// # Errors
    /// [`GmxError::Range`] if the string is longer than `u32::MAX` bytes.
    pub fn write_string(&mut self, bytes: &[u8]) -> GmxResult<()> {
        let len = u32::try_from(bytes.len())
            .map_err(|_| GmxError::Range("XDR string longer than 2^32 - 1 bytes".to_owned()))?;
        self.write_u32(len);
        self.write_opaque(bytes);
        Ok(())
    }
}

/// Reads XDR items from a byte slice.
#[derive(Debug, Clone)]
pub struct XdrReader<'a> {
    data: &'a [u8],
    pos: usize,
}

fn eof(what: &str) -> GmxError {
    GmxError::FileIo(format!("unexpected end of XDR data while reading {what}"))
}

impl<'a> XdrReader<'a> {
    /// A reader at the start of `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Offset of the next item, in bytes from the start.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Move to byte offset `pos`.
    ///
    /// # Errors
    /// [`GmxError::Range`] if `pos` is beyond the end of the data.
    pub fn seek(&mut self, pos: usize) -> GmxResult<()> {
        if pos > self.data.len() {
            return Err(GmxError::Range(format!(
                "XDR seek to {pos} beyond the end at {}",
                self.data.len()
            )));
        }
        self.pos = pos;
        Ok(())
    }

    /// Bytes left after the current position.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// True if no bytes are left.
    #[must_use]
    pub const fn is_at_end(&self) -> bool {
        self.remaining() == 0
    }

    fn take(&mut self, n: usize, what: &str) -> GmxResult<&'a [u8]> {
        let end =
            self.pos.checked_add(n).filter(|e| *e <= self.data.len()).ok_or_else(|| eof(what))?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn take4(&mut self, what: &str) -> GmxResult<[u8; 4]> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.take(4, what)?);
        Ok(b)
    }

    fn take8(&mut self, what: &str) -> GmxResult<[u8; 8]> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8, what)?);
        Ok(b)
    }

    /// `xdr_int`.
    ///
    /// # Errors
    /// [`GmxError::FileIo`] at the end of the data (also for every other `read_*`).
    pub fn read_i32(&mut self) -> GmxResult<i32> {
        Ok(i32::from_be_bytes(self.take4("an int")?))
    }

    /// `xdr_u_int`.
    ///
    /// # Errors
    /// See [`Self::read_i32`].
    pub fn read_u32(&mut self) -> GmxResult<u32> {
        Ok(u32::from_be_bytes(self.take4("an unsigned int")?))
    }

    /// `xdr_int64`.
    ///
    /// # Errors
    /// See [`Self::read_i32`].
    pub fn read_i64(&mut self) -> GmxResult<i64> {
        Ok(i64::from_be_bytes(self.take8("a 64-bit int")?))
    }

    /// `xdr_float`.
    ///
    /// # Errors
    /// See [`Self::read_i32`].
    pub fn read_f32(&mut self) -> GmxResult<f32> {
        Ok(f32::from_bits(u32::from_be_bytes(self.take4("a float")?)))
    }

    /// `xdr_double`.
    ///
    /// # Errors
    /// See [`Self::read_i32`].
    pub fn read_f64(&mut self) -> GmxResult<f64> {
        Ok(f64::from_bits(u64::from_be_bytes(self.take8("a double")?)))
    }

    /// `xdr_vector` of floats into `out`.
    ///
    /// # Errors
    /// See [`Self::read_i32`]; nothing is consumed on error.
    pub fn read_f32_into(&mut self, out: &mut [f32]) -> GmxResult<()> {
        let n = out.len().checked_mul(XDR_UNIT).ok_or_else(|| eof("a float vector"))?;
        let bytes = self.take(n, "a float vector")?;
        for (o, c) in out.iter_mut().zip(bytes.as_chunks::<XDR_UNIT>().0) {
            *o = f32::from_bits(u32::from_be_bytes(*c));
        }
        Ok(())
    }

    /// `xdr_opaque`: `len` bytes; the padding after them is skipped.
    ///
    /// # Errors
    /// See [`Self::read_i32`]; nothing is consumed on error.
    pub fn read_opaque(&mut self, len: usize) -> GmxResult<&'a [u8]> {
        let total = len.checked_add(padding(len)).ok_or_else(|| eof("opaque data"))?;
        Ok(&self.take(total, "opaque data")?[..len])
    }

    /// `xdr_string` with the upper bound `max_len` on the stored length.
    ///
    /// # Errors
    /// [`GmxError::FileIo`] at the end of the data or if the stored length exceeds
    /// `max_len` (the Sun implementation fails in the same case).
    pub fn read_string(&mut self, max_len: usize) -> GmxResult<&'a [u8]> {
        let start = self.pos;
        let len = self.read_u32()? as usize;
        if len > max_len {
            self.pos = start;
            return Err(GmxError::FileIo(format!(
                "XDR string of {len} bytes exceeds the limit of {max_len}"
            )));
        }
        self.read_opaque(len).inspect_err(|_| self.pos = start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_are_big_endian_and_padded() {
        let mut w = XdrWriter::new();
        w.write_i32(-2);
        w.write_u32(0x0102_0304);
        w.write_i64(0x0102_0304_0506_0708);
        w.write_f32(1.0);
        w.write_f64(-2.0);
        w.write_opaque(&[9, 8, 7, 6, 5]);
        w.write_string(b"abc").unwrap();
        let expected: &[u8] = &[
            0xff, 0xff, 0xff, 0xfe, 1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 0x3f, 0x80, 0, 0, 0xc0, 0,
            0, 0, 0, 0, 0, 0, 9, 8, 7, 6, 5, 0, 0, 0, 0, 0, 0, 3, b'a', b'b', b'c', 0,
        ];
        assert_eq!(w.as_bytes(), expected);
        assert_eq!(w.len() % XDR_UNIT, 0);

        let mut r = XdrReader::new(w.as_bytes());
        assert_eq!(r.read_i32().unwrap(), -2);
        assert_eq!(r.read_u32().unwrap(), 0x0102_0304);
        assert_eq!(r.read_i64().unwrap(), 0x0102_0304_0506_0708);
        assert_eq!(r.read_f32().unwrap(), 1.0);
        assert_eq!(r.read_f64().unwrap(), -2.0);
        assert_eq!(r.read_opaque(5).unwrap(), &[9, 8, 7, 6, 5]);
        assert_eq!(r.read_string(16).unwrap(), b"abc");
        assert!(r.is_at_end());
        assert!(r.read_i32().is_err());
    }

    #[test]
    fn failed_reads_consume_nothing() {
        let bytes = [0, 0, 0, 9, b'x', b'y'];
        let mut r = XdrReader::new(&bytes);
        assert!(r.read_string(4).is_err());
        assert_eq!(r.position(), 0);
        assert!(r.read_string(100).is_err());
        assert_eq!(r.position(), 0);
        assert!(r.read_i64().is_err());
        assert!(r.read_opaque(usize::MAX).is_err());
        let mut out = [0.0f32; 2];
        assert!(r.read_f32_into(&mut out).is_err());
        assert_eq!(r.position(), 0);
        assert!(r.seek(7).is_err());
        r.seek(4).unwrap();
        assert_eq!(r.remaining(), 2);
    }

    #[test]
    fn nan_payloads_survive() {
        let bits = 0x7fc1_2345_u32;
        let mut w = XdrWriter::new();
        w.write_f32(f32::from_bits(bits));
        assert_eq!(XdrReader::new(w.as_bytes()).read_f32().unwrap().to_bits(), bits);
    }
}
