// SPDX-License-Identifier: LGPL-2.1-or-later
//! A random order, the one that `std::shuffle` gives with GNU's C++ library.
//!
//! The C++ standard does not say how the random numbers are used, and other libraries give
//! other orders. The reference builds of GROMACS use the GNU library, so its order is the one
//! to reproduce: the element at each place is swapped with one at a random place up to there,
//! and one random number serves two elements. Finding F-104.

use super::RandomEngine;
use crate::error::{GmxError, GmxResult};

/// A number below `range`, all with the same probability (Lemire's method).
fn below<G: RandomEngine + ?Sized>(range: u64, rng: &mut G) -> GmxResult<u64> {
    let mut draw = || Ok(u128::from(rng.next_u64()?) * u128::from(range));
    let mut product: u128 = draw()?;
    let low = |product: u128| product as u64;
    if low(product) < range {
        let threshold = range.wrapping_neg() % range;
        while low(product) < threshold {
            product = draw()?;
        }
    }
    Ok((product >> 64) as u64)
}

/// Puts the elements in a random order.
///
/// # Errors
/// The engine is exhausted, or there are more than 2³² - 1 elements, for which the GNU
/// library does something else.
pub fn shuffle<T, G: RandomEngine + ?Sized>(list: &mut [T], rng: &mut G) -> GmxResult<()> {
    if u32::try_from(list.len()).is_err() {
        return Err(GmxError::Range("too many elements to shuffle".into()));
    }
    let mut i = 1;
    if list.len().is_multiple_of(2) && !list.is_empty() {
        list.swap(1, below(2, rng)? as usize);
        i = 2;
    }
    while i < list.len() {
        let next = i as u64 + 2;
        let both = below((i as u64 + 1) * next, rng)?;
        list.swap(i, (both / next) as usize);
        list.swap(i + 1, (both % next) as usize);
        i += 2;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::random::{DefaultRandomEngine, RandomDomain};

    #[test]
    fn all_orders_are_equally_likely() {
        let mut rng = DefaultRandomEngine::new(2027, RandomDomain::Other);
        let mut counts = std::collections::BTreeMap::new();
        for _ in 0..24_000 {
            let mut list = [0, 1, 2, 3];
            shuffle(&mut list, &mut rng).unwrap();
            *counts.entry(list).or_insert(0i32) += 1;
        }
        assert_eq!(counts.len(), 24);
        assert!(counts.values().all(|n| (n - 1000).abs() < 160), "{counts:?}");
    }

    #[test]
    fn short_lists_stay() {
        let mut rng = DefaultRandomEngine::new(1, RandomDomain::Other);
        shuffle::<u8, _>(&mut [], &mut rng).unwrap();
        let mut one = [7];
        shuffle(&mut one, &mut rng).unwrap();
        assert_eq!(one, [7]);
    }
}
