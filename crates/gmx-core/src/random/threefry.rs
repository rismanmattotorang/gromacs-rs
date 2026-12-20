//
// This file is part of the GROMACS molecular simulation package.
//
// Copyright 2015- The GROMACS Authors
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
// Ported from: src/gromacs/random/threefry.h @ ee69e670

use super::{RandomDomain, RandomEngine};
use crate::error::{GmxError, GmxResult};

/// Number of 64-bit words in the counter and the key.
const WORDS: usize = 2;
/// Bits per word.
const BITS_PER_WORD: u32 = u64::BITS;
/// Total bits in the counter.
const BITS_TOTAL: u32 = BITS_PER_WORD * WORDS as u32;

const EXHAUSTED: &str = "Random engine stream ran out of internal counter space.";
const RESERVED: &str = "High bits of counter are reserved for the internal stream counter.";

/// Position of an internal counter of `high_bits` bits inside a two-word array.
///
/// The internal counter occupies the highest `high_bits` bits. Its words are stored in
/// reverse order: word 1 is the least significant part (`internal::highBitCounter`).
struct HighBits {
    /// Index of the word that holds the most significant part; `WORDS` if `high_bits == 0`.
    last_word_idx: usize,
    /// The bit that represents one for the part stored in `last_word_idx`.
    last_word_one: u64,
    /// Largest value the part stored in `last_word_idx` can hold.
    last_word_max: u64,
}

impl HighBits {
    const fn new(high_bits: u32) -> Self {
        assert!(high_bits <= BITS_TOTAL, "High bits do not fit in counter.");
        let last_word_idx = ((BITS_TOTAL - high_bits) / BITS_PER_WORD) as usize;
        let low_bit_idx = (BITS_TOTAL - high_bits) % BITS_PER_WORD;
        Self {
            last_word_idx,
            last_word_one: 1u64 << low_bit_idx,
            last_word_max: u64::MAX >> low_bit_idx,
        }
    }

    /// Clear the internal counter bits; return true if they were all zero already.
    fn check_and_clear(&self, ctr: &mut [u64; WORDS]) -> bool {
        let mut is_clear = true;
        for word in ctr.iter_mut().skip(self.last_word_idx + 1) {
            if *word != 0 {
                is_clear = false;
                *word = 0;
            }
        }
        if let Some(word) = ctr.get_mut(self.last_word_idx)
            && *word >= self.last_word_one
        {
            is_clear = false;
            *word &= self.last_word_one - 1;
        }
        is_clear
    }

    /// Add `addend` to the internal counter.
    ///
    /// Upstream has two overloads (increment by one, increment by a value). They agree
    /// for every input, so one function serves both; a counter of zero bits, for which
    /// upstream reads out of bounds, is reported as exhausted.
    fn increment(&self, ctr: &mut [u64; WORDS], mut addend: u64) -> GmxResult<()> {
        if addend == 0 {
            return Ok(());
        }
        for word in ctr.iter_mut().skip(self.last_word_idx + 1).rev() {
            let (sum, carry) = word.overflowing_add(addend);
            *word = sum;
            if !carry {
                return Ok(());
            }
            addend = 1;
        }
        let Some(word) = ctr.get_mut(self.last_word_idx) else {
            return Err(GmxError::Internal(EXHAUSTED.to_owned()));
        };
        if addend > self.last_word_max {
            return Err(GmxError::Internal(EXHAUSTED.to_owned()));
        }
        // Cannot overflow: addend <= last_word_max = u64::MAX >> low_bit_idx.
        let scaled = addend * self.last_word_one;
        let (sum, carry) = word.overflowing_add(scaled);
        *word = sum;
        if carry { Err(GmxError::Internal(EXHAUSTED.to_owned())) } else { Ok(()) }
    }
}

/// Threefry2x64 counter-based random engine with `ROUNDS` encryption rounds and
/// `BITS` bits of the 128-bit counter reserved for the internal stream counter
/// (`gmx::ThreeFry2x64General<rounds, internalCounterBits>`).
///
/// The user owns the low `128 - BITS` counter bits and sets them with
/// [`restart`](Self::restart). Each counter value yields two 64-bit results; when both
/// are used the internal counter is incremented, so one user counter value provides
/// `2^(BITS + 1)` results before the stream reports exhaustion.
///
/// When `BITS > 0`, the highest `floor(log2(BITS)) + 1` bits of the second key word are
/// overwritten with `BITS - 1`, so that engines with different counter widths never
/// produce the same stream from the same key.
///
/// The engine is neither `Clone` nor `Copy`, as upstream: two engines with the same key
/// and counter would silently produce correlated numbers.
#[derive(Debug)]
pub struct ThreeFry2x64General<const ROUNDS: u32, const BITS: u32> {
    key: [u64; WORDS],
    counter: [u64; WORDS],
    block: [u64; WORDS],
    index: u32,
}

/// 20-round Threefry2x64 (`gmx::ThreeFry2x64<BITS>`), the conservative choice.
pub type ThreeFry2x64<const BITS: u32 = 64> = ThreeFry2x64General<20, BITS>;
/// 13-round Threefry2x64 (`gmx::ThreeFry2x64Fast<BITS>`).
pub type ThreeFry2x64Fast<const BITS: u32 = 64> = ThreeFry2x64General<13, BITS>;
/// The default engine (`gmx::DefaultRandomEngine`): 13 rounds, 64 internal counter bits.
pub type DefaultRandomEngine = ThreeFry2x64Fast<64>;

/// Results per counter value.
const RESULTS_PER_COUNTER: u32 = WORDS as u32;

impl<const ROUNDS: u32, const BITS: u32> ThreeFry2x64General<ROUNDS, BITS> {
    const COUNTER_BITS: HighBits = {
        // Upstream: "You should not use less than 13 encryption rounds for ThreeFry2x64."
        assert!(ROUNDS >= 13, "ThreeFry2x64 needs at least 13 rounds");
        HighBits::new(BITS)
    };
    /// Bits of the key used to encode `BITS`.
    const KEY_BITS: HighBits = HighBits::new(if BITS > 0 { BITS.ilog2() + 1 } else { 0 });

    /// Smallest value the engine returns.
    pub const MIN: u64 = 0;
    /// Largest value the engine returns.
    pub const MAX: u64 = u64::MAX;

    /// Create an engine from a seed and a [`RandomDomain`], with the counter at zero.
    #[must_use]
    pub fn new(seed: u64, domain: RandomDomain) -> Self {
        Self::from_key(seed, domain.key())
    }

    /// Create an engine from two raw key words, with the counter at zero.
    ///
    /// The bits of `key1` that encode the counter width are ignored and overwritten.
    #[must_use]
    pub fn from_key(key0: u64, key1: u64) -> Self {
        let mut rng = Self { key: [0; WORDS], counter: [0; WORDS], block: [0; WORDS], index: 0 };
        rng.seed_key(key0, key1);
        rng
    }

    /// Re-seed from a seed and a [`RandomDomain`] and restart at counter zero.
    pub fn seed(&mut self, seed: u64, domain: RandomDomain) {
        self.seed_key(seed, domain.key());
    }

    /// Re-seed from two raw key words and restart at counter zero.
    pub fn seed_key(&mut self, key0: u64, key1: u64) {
        self.key = [key0, key1];
        if BITS > 0 {
            Self::KEY_BITS.check_and_clear(&mut self.key);
            // Cannot fail: the field was just cleared and holds floor(log2(BITS)) + 1
            // bits, whose maximum 2^(floor(log2(BITS)) + 1) - 1 is at least BITS - 1.
            // If it did, the key would be left without its width tag, which only
            // weakens stream separation; upstream has the same structure.
            let _ = Self::KEY_BITS.increment(&mut self.key, u64::from(BITS - 1));
        }
        self.counter = [0; WORDS];
        self.block = Self::generate_block(&self.key, &self.counter);
        self.index = 0;
    }

    /// Set the user part of the counter and restart the stream.
    ///
    /// # Errors
    /// [`GmxError::Internal`] if any of the high `BITS` bits of `(ctr0, ctr1)` is set;
    /// those bits belong to the internal counter. The engine is then restarted with the
    /// reserved bits cleared (upstream throws and leaves a stale block behind).
    pub fn restart(&mut self, ctr0: u64, ctr1: u64) -> GmxResult<()> {
        self.counter = [ctr0, ctr1];
        let clear = Self::COUNTER_BITS.check_and_clear(&mut self.counter);
        self.block = Self::generate_block(&self.key, &self.counter);
        self.index = 0;
        if clear { Ok(()) } else { Err(GmxError::Internal(RESERVED.to_owned())) }
    }

    /// Draw the next 64 random bits.
    ///
    /// # Errors
    /// [`GmxError::Internal`] when the internal counter is exhausted.
    #[inline]
    pub fn next_u64(&mut self) -> GmxResult<u64> {
        if self.index >= RESULTS_PER_COUNTER {
            Self::COUNTER_BITS.increment(&mut self.counter, 1)?;
            self.block = Self::generate_block(&self.key, &self.counter);
            self.index = 0;
        }
        let value = self.block[self.index as usize];
        self.index += 1;
        Ok(value)
    }

    /// Skip `n` results, leaving the engine in the state `n` draws would have produced.
    ///
    /// # Errors
    /// [`GmxError::Internal`] when the internal counter is exhausted.
    pub fn discard(&mut self, n: u64) -> GmxResult<()> {
        let per = u64::from(RESULTS_PER_COUNTER);
        let mut index = u64::from(self.index) + n % per;
        let mut blocks = n / per;
        if index > per {
            index -= per;
            blocks += 1;
        }
        // Same state as if this counter and index were reached by drawing.
        if index == 0 && blocks > 0 {
            index = per;
            blocks -= 1;
        }
        self.index = index as u32;
        Self::COUNTER_BITS.increment(&mut self.counter, blocks)?;
        self.block = Self::generate_block(&self.key, &self.counter);
        Ok(())
    }

    /// The Threefish-based block function: encrypt `ctr` under `key`.
    ///
    /// Upstream unrolls the first 20 rounds by hand and loops beyond; here the rounds
    /// are grouped in fours (one key injection per group) with straight-line code inside
    /// a group, which the compiler unrolls fully for a constant `ROUNDS`. The arithmetic
    /// is the same.
    #[inline(always)]
    fn generate_block(key: &[u64; WORDS], ctr: &[u64; WORDS]) -> [u64; WORDS] {
        const ROTATIONS: [[u32; 4]; 2] = [[16, 42, 12, 31], [16, 32, 24, 21]];
        const PARITY: u64 = 0x1bd1_1bda_a9fc_1a22;
        #[inline(always)]
        fn round(x0: &mut u64, x1: &mut u64, rotation: u32) {
            *x0 = x0.wrapping_add(*x1);
            *x1 = x1.rotate_left(rotation) ^ *x0;
        }
        // Key schedule words, rotated after each injection: group g adds
        // ks[g % 3] to x0 and ks[(g + 1) % 3] + g to x1.
        let (mut ka, mut kb, mut kc) = (key[1], PARITY ^ key[0] ^ key[1], key[0]);
        let mut x0 = ctr[0].wrapping_add(key[0]);
        let mut x1 = ctr[1].wrapping_add(key[1]);
        let mut group = 0u32;
        while group < ROUNDS / 4 {
            let rot = &ROTATIONS[(group & 1) as usize];
            round(&mut x0, &mut x1, rot[0]);
            round(&mut x0, &mut x1, rot[1]);
            round(&mut x0, &mut x1, rot[2]);
            round(&mut x0, &mut x1, rot[3]);
            group += 1;
            x0 = x0.wrapping_add(ka);
            x1 = x1.wrapping_add(kb).wrapping_add(u64::from(group));
            (ka, kb, kc) = (kb, kc, ka);
        }
        // Rounds after the last full group (13 rounds: one).
        let rot = &ROTATIONS[(group & 1) as usize];
        let mut r = 0;
        while r < ROUNDS % 4 {
            round(&mut x0, &mut x1, rot[r as usize]);
            r += 1;
        }
        [x0, x1]
    }
}

impl<const ROUNDS: u32, const BITS: u32> Default for ThreeFry2x64General<ROUNDS, BITS> {
    /// Key `(0, RandomDomain::Other)`, as the upstream default constructor.
    fn default() -> Self {
        Self::new(0, RandomDomain::Other)
    }
}

impl<const ROUNDS: u32, const BITS: u32> PartialEq for ThreeFry2x64General<ROUNDS, BITS> {
    /// Engines are equal if they will produce the same sequence from here on.
    fn eq(&self, other: &Self) -> bool {
        // `block` is determined by `key` and `counter`.
        self.key == other.key && self.counter == other.counter && self.index == other.index
    }
}

impl<const ROUNDS: u32, const BITS: u32> Eq for ThreeFry2x64General<ROUNDS, BITS> {}

impl<const ROUNDS: u32, const BITS: u32> RandomEngine for ThreeFry2x64General<ROUNDS, BITS> {
    #[inline]
    fn next_u64(&mut self) -> GmxResult<u64> {
        Self::next_u64(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Kat<const R: u32> = ThreeFry2x64General<R, 0>;

    fn first_block<const R: u32>(ctr: [u64; 2], key: [u64; 2]) -> [u64; 2] {
        let mut rng = Kat::<R>::from_key(key[0], key[1]);
        rng.restart(ctr[0], ctr[1]).unwrap();
        [rng.next_u64().unwrap(), rng.next_u64().unwrap()]
    }

    // Known answers for the Random123 test inputs (all zero, all one, digits of pi);
    // the same inputs as upstream ThreeFryKnownAnswersTest, whose reference data is
    // checked separately in tests/refdata.rs.
    #[test]
    fn random123_known_answers_20_rounds() {
        assert_eq!(first_block::<20>([0, 0], [0, 0]), [0xc2b6e3a8c2c69865, 0x6f81ed42f350084d]);
        assert_eq!(
            first_block::<20>([u64::MAX; 2], [u64::MAX; 2]),
            [0xe02cb7c4d95d277a, 0xd06633d0893b8b68]
        );
        assert_eq!(
            first_block::<20>(
                [0x243f6a8885a308d3, 0x13198a2e03707344],
                [0xa4093822299f31d0, 0x082efa98ec4e6c89]
            ),
            [0x263c7d30bb0f0af1, 0x56be8361d3311526]
        );
    }

    #[test]
    fn random123_known_answers_13_rounds() {
        assert_eq!(first_block::<13>([0, 0], [0, 0]), [0xf167b032c3b480bd, 0xe91f9fee4b7a6fb5]);
        assert_eq!(
            first_block::<13>([u64::MAX; 2], [u64::MAX; 2]),
            [0xccdec5c917a874b1, 0x4df53abca26ceb01]
        );
        assert_eq!(
            first_block::<13>(
                [0x243f6a8885a308d3, 0x13198a2e03707344],
                [0xa4093822299f31d0, 0x082efa98ec4e6c89]
            ),
            [0xc3aac71561042993, 0x3fe7ae8801aff316]
        );
    }

    #[test]
    fn zero_counter_bits_allow_exactly_one_block() {
        let mut rng = Kat::<20>::from_key(1, 2);
        rng.next_u64().unwrap();
        rng.next_u64().unwrap();
        assert!(matches!(rng.next_u64(), Err(GmxError::Internal(_))));
    }

    // Upstream test ThreeFry2x64Test.ExhaustInternalCounter.
    #[test]
    fn two_counter_bits_give_eight_results() {
        let mut rng = ThreeFry2x64::<2>::new(123456, RandomDomain::Other);
        for _ in 0..8 {
            rng.next_u64().unwrap();
        }
        let err = rng.next_u64().unwrap_err();
        assert_eq!(err, GmxError::Internal(EXHAUSTED.to_owned()));
    }

    // Upstream test ThreeFry2x64Test.Logical.
    #[test]
    fn equality_tracks_position_in_the_stream() {
        let mut a = ThreeFry2x64::<10>::new(123456, RandomDomain::Other);
        let mut b = ThreeFry2x64::<10>::new(123456, RandomDomain::Other);
        let mut c = ThreeFry2x64::<10>::new(123456, RandomDomain::Other);
        assert_eq!(a, b);
        b.next_u64().unwrap();
        assert_ne!(a, b);
        c.next_u64().unwrap();
        c.next_u64().unwrap();
        assert_ne!(a, c);
        a.next_u64().unwrap();
        assert_eq!(a, b);
        a.next_u64().unwrap();
        assert_eq!(a, c);
    }

    // Upstream tests ThreeFry2x64Test.Reseed and .Restart.
    #[test]
    fn reseed_and_restart_reproduce_the_stream() {
        let mut a = ThreeFry2x64::<10>::new(123456, RandomDomain::Other);
        let mut b = ThreeFry2x64::<10>::default();
        assert_ne!(a, b);
        b.seed(123456, RandomDomain::Other);
        assert_eq!(a, b);
        a.next_u64().unwrap();
        b.seed(123456, RandomDomain::Other);
        assert_ne!(a, b);
        b.next_u64().unwrap();
        assert_eq!(a, b);

        let first = {
            a.restart(5, 7).unwrap();
            a.next_u64().unwrap()
        };
        a.next_u64().unwrap();
        a.next_u64().unwrap();
        a.restart(5, 7).unwrap();
        assert_eq!(a.next_u64().unwrap(), first);
    }

    // Upstream test ThreeFry2x64Test.Discard, extended to every offset.
    #[test]
    fn discard_equals_drawing() {
        for skip in 0..40u64 {
            for pre in 0..5 {
                let mut a = ThreeFry2x64::<64>::new(123456, RandomDomain::Other);
                let mut b = ThreeFry2x64::<64>::new(123456, RandomDomain::Other);
                for _ in 0..pre {
                    a.next_u64().unwrap();
                    b.next_u64().unwrap();
                }
                for _ in 0..skip {
                    a.next_u64().unwrap();
                }
                b.discard(skip).unwrap();
                assert_eq!(a, b, "skip {skip} after {pre}");
                assert_eq!(a.next_u64().unwrap(), b.next_u64().unwrap());
            }
        }
    }

    #[test]
    fn restart_rejects_reserved_counter_bits() {
        let mut rng = ThreeFry2x64::<64>::new(1, RandomDomain::Other);
        assert!(rng.restart(u64::MAX, 0).is_ok());
        assert_eq!(rng.restart(0, 1), Err(GmxError::Internal(RESERVED.to_owned())));
        let mut wide = ThreeFry2x64::<8>::new(1, RandomDomain::Other);
        assert!(wide.restart(0, (1 << 56) - 1).is_ok());
        assert!(wide.restart(0, 1 << 56).is_err());
    }

    #[test]
    fn counter_width_is_encoded_in_the_key() {
        // Same seed, different widths: different streams from the first value on.
        let mut a = ThreeFry2x64::<8>::new(42, RandomDomain::Thermostat);
        let mut b = ThreeFry2x64::<16>::new(42, RandomDomain::Thermostat);
        assert_ne!(a.next_u64().unwrap(), b.next_u64().unwrap());
        // The reserved key bits are ignored on input.
        let c = ThreeFry2x64::<64>::from_key(42, 0x7);
        let d = ThreeFry2x64::<64>::from_key(42, 0x7 | (0x55 << 57));
        assert_eq!(c, d);
    }

    #[test]
    fn domains_separate_streams() {
        let mut seen = Vec::new();
        for d in RandomDomain::ALL {
            let v = DefaultRandomEngine::new(2027, d).next_u64().unwrap();
            assert!(!seen.contains(&v));
            seen.push(v);
        }
    }

    #[test]
    fn carry_crosses_the_word_boundary() {
        // 66 bits: word 1 is entirely internal, plus two bits of word 0.
        let hb = HighBits::new(66);
        let mut ctr = [5u64, u64::MAX];
        hb.increment(&mut ctr, 1).unwrap();
        assert_eq!(ctr, [5 + (1 << 62), 0]);
        let mut ctr = [0u64, u64::MAX - 1];
        hb.increment(&mut ctr, 3).unwrap();
        assert_eq!(ctr, [1 << 62, 1]);
        let mut full = [3u64 << 62, u64::MAX];
        assert!(hb.increment(&mut full, 1).is_err());
    }
}
