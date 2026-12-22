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
// Ported from: src/gromacs/serialization/keyvaluetreeserializer.cpp @ ee69e670

//! Key-value trees as run input files and checkpoints store them.

use crate::XdrWriter;
use crate::serializer::Decoder;
use gmx_core::{GmxError, GmxResult};
use std::collections::HashSet;

/// A value of a key-value tree (`KeyValueTreeValue`).
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs)]
pub enum KvtValue {
    Object(KvtObject),
    Array(Vec<KvtValue>),
    String(String),
    Bool(bool),
    Char(i8),
    UChar(u8),
    Int(i32),
    Int64(i64),
    Float(f32),
    Double(f64),
}

/// An object of a key-value tree: properties in the order they were stored
/// (`KeyValueTreeObject`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KvtObject {
    /// Key and value of each property.
    pub properties: Vec<(String, KvtValue)>,
}

impl KvtObject {
    /// The value of `key`, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&KvtValue> {
        self.properties.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The value at a path of nested objects.
    #[must_use]
    pub fn get_path(&self, path: &[&str]) -> Option<&KvtValue> {
        let (first, rest) = path.split_first()?;
        let v = self.get(first)?;
        if rest.is_empty() {
            return Some(v);
        }
        match v {
            KvtValue::Object(o) => o.get_path(rest),
            _ => None,
        }
    }
}

const KVT_MAX_DEPTH: usize = 64;

fn check_depth(depth: usize) -> GmxResult<()> {
    if depth > KVT_MAX_DEPTH {
        return Err(GmxError::InvalidInput("a key-value tree is nested too deeply".into()));
    }
    Ok(())
}

fn read_value(d: &mut Decoder<'_>, depth: usize) -> GmxResult<KvtValue> {
    check_depth(depth)?;
    Ok(match d.uchar()? {
        b'O' => KvtValue::Object(read_object(d, depth + 1)?),
        b'A' => {
            let n = d.count_or_zero(d.uchar_size(), "key-value tree array items")?;
            let mut items = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                items.push(read_value(d, depth + 1)?);
            }
            KvtValue::Array(items)
        }
        b's' => KvtValue::String(d.string()?),
        b'b' => KvtValue::Bool(d.bool()?),
        b'c' => KvtValue::Char(d.uchar()? as i8),
        b'u' => KvtValue::UChar(d.uchar()?),
        b'i' => KvtValue::Int(d.int()?),
        b'l' => KvtValue::Int64(d.int64()?),
        b'f' => KvtValue::Float(d.float()?),
        b'd' => KvtValue::Double(d.double()?),
        tag => {
            return Err(GmxError::InvalidInput(format!(
                "unknown type tag {tag} in a key-value tree"
            )));
        }
    })
}

/// `deserializeKeyValueTree`.
pub(crate) fn read_object(d: &mut Decoder<'_>, depth: usize) -> GmxResult<KvtObject> {
    let n = d.count_or_zero(d.uchar_size(), "key-value tree properties")?;
    let mut properties = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let key = d.string()?;
        properties.push((key, read_value(d, depth)?));
    }
    let object = KvtObject { properties };
    check_keys(&object)?;
    Ok(object)
}

/// `KeyValueTreeObjectBuilder::addProperty` stops on a key that exists.
fn check_keys(object: &KvtObject) -> GmxResult<()> {
    let mut seen = HashSet::with_capacity(object.properties.len());
    match object.properties.iter().find(|(key, _)| !seen.insert(key.as_str())) {
        Some((key, _)) => {
            Err(GmxError::InvalidInput(format!("duplicate key {key:?} in a key-value tree")))
        }
        None => Ok(()),
    }
}

/// `XdrSerializer::doString`: the length plus one, then an XDR string.
fn write_string(w: &mut XdrWriter, s: &str) -> GmxResult<()> {
    if s.contains('\0') {
        return Err(GmxError::InvalidInput(format!("NUL in a string of a key-value tree: {s:?}")));
    }
    w.write_i32(count(s.len() + 1)?);
    w.write_string(s.as_bytes())
}

fn count(n: usize) -> GmxResult<i32> {
    i32::try_from(n).map_err(|_| GmxError::InvalidInput(format!("{n} items in a key-value tree")))
}

fn write_value(w: &mut XdrWriter, value: &KvtValue, depth: usize) -> GmxResult<()> {
    check_depth(depth)?;
    let mut tag = |t: u8| w.write_u32(u32::from(t));
    match value {
        KvtValue::Object(o) => {
            tag(b'O');
            write_object(w, o, depth + 1)?;
        }
        KvtValue::Array(items) => {
            tag(b'A');
            w.write_i32(count(items.len())?);
            for item in items {
                write_value(w, item, depth + 1)?;
            }
        }
        KvtValue::String(s) => {
            tag(b's');
            write_string(w, s)?;
        }
        KvtValue::Bool(v) => {
            tag(b'b');
            w.write_i32(i32::from(*v));
        }
        KvtValue::Char(v) => {
            tag(b'c');
            w.write_i32(i32::from(*v));
        }
        KvtValue::UChar(v) => {
            tag(b'u');
            w.write_u32(u32::from(*v));
        }
        KvtValue::Int(v) => {
            tag(b'i');
            w.write_i32(*v);
        }
        KvtValue::Int64(v) => {
            tag(b'l');
            w.write_i64(*v);
        }
        KvtValue::Float(v) => {
            tag(b'f');
            w.write_f32(*v);
        }
        KvtValue::Double(v) => {
            tag(b'd');
            w.write_f64(*v);
        }
    }
    Ok(())
}

/// `serializeKeyValueTree` in XDR. Trees that cannot be read again are errors.
pub(crate) fn write_object(w: &mut XdrWriter, object: &KvtObject, depth: usize) -> GmxResult<()> {
    check_keys(object)?;
    w.write_i32(count(object.properties.len())?);
    for (key, value) in &object.properties {
        write_string(w, key)?;
        write_value(w, value, depth)?;
    }
    Ok(())
}
