// SPDX-License-Identifier: LGPL-2.1-or-later
//! The pieces of the C library that GROMACS text formats are defined by: `strtod`,
//! `strtol`, `sscanf("%d")`, `fgets2` and `printf("%w.pf")`, in the "C" locale.
//!
//! GROMACS reads fixed-format text with these functions, so what counts as a number,
//! where it ends and what happens to the rest of the field is whatever they do. This
//! module reproduces that for the inputs the formats use, on byte slices.

/// C `isspace` in the "C" locale.
#[must_use]
pub const fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// Number of leading white-space bytes.
#[must_use]
pub fn skip_space(s: &[u8]) -> usize {
    s.iter().take_while(|b| is_space(**b)).count()
}

fn eq_ignore_case(s: &[u8], word: &[u8]) -> bool {
    s.len() >= word.len() && s[..word.len()].eq_ignore_ascii_case(word)
}

/// `strtod`: the value of the longest prefix of `s` (after white space) that is a
/// number, and the number of bytes consumed. `None` if there is no number (`strtod`
/// then returns 0 and sets `endptr` to the start).
///
/// Decimal and hexadecimal floats, `inf`, `infinity` and `nan` with an optional
/// `(n-char-sequence)` are accepted, as in C99. The result is correctly rounded, as
/// with glibc and the macOS C library.
#[must_use]
pub fn strtod(s: &[u8]) -> Option<(f64, usize)> {
    let start = skip_space(s);
    let mut i = start;
    let negative = match s.get(i) {
        Some(b'-') => {
            i += 1;
            true
        }
        Some(b'+') => {
            i += 1;
            false
        }
        _ => false,
    };
    let sign = |v: f64| if negative { -v } else { v };
    let rest = &s[i..];
    if eq_ignore_case(rest, b"infinity") {
        return Some((sign(f64::INFINITY), i + 8));
    }
    if eq_ignore_case(rest, b"inf") {
        return Some((sign(f64::INFINITY), i + 3));
    }
    if eq_ignore_case(rest, b"nan") {
        let mut end = i + 3;
        if s.get(end) == Some(&b'(') {
            let inner = s[end + 1..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
                .count();
            if s.get(end + 1 + inner) == Some(&b')') {
                end += inner + 2;
            }
        }
        return Some((sign(f64::NAN), end));
    }
    if eq_ignore_case(rest, b"0x") {
        if let Some((v, n)) = hex_float(&rest[2..]) {
            return Some((sign(v), i + 2 + n));
        }
        // "0x" without hex digits: the number is the "0".
        return Some((sign(0.0), i + 1));
    }
    let digits = |from: usize| s[from..].iter().take_while(|b| b.is_ascii_digit()).count();
    let int_digits = digits(i);
    let mut end = i + int_digits;
    let mut frac_digits = 0;
    if s.get(end) == Some(&b'.') {
        frac_digits = digits(end + 1);
        if int_digits + frac_digits > 0 {
            end += 1 + frac_digits;
        }
    }
    if int_digits + frac_digits == 0 {
        return None;
    }
    if matches!(s.get(end), Some(b'e' | b'E')) {
        let mut j = end + 1;
        if matches!(s.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        let exp_digits = digits(j);
        if exp_digits > 0 {
            end = j + exp_digits;
        }
    }
    // The slice holds only ASCII digits, '.', 'e', signs: valid UTF-8 and a valid
    // Rust float literal.
    let text = std::str::from_utf8(&s[i..end]).ok()?;
    let v: f64 = text.parse().ok()?;
    Some((sign(v), end))
}

/// Hexadecimal significand and optional binary exponent after `0x`.
fn hex_float(s: &[u8]) -> Option<(f64, usize)> {
    let hex = |b: u8| (b as char).to_digit(16);
    let mut i = 0;
    let mut mantissa: u64 = 0;
    let mut exponent: i64 = 0;
    let mut any = false;
    let mut sticky = false;
    let mut seen_point = false;
    loop {
        match s.get(i) {
            Some(b'.') if !seen_point => seen_point = true,
            Some(b) => {
                let Some(d) = hex(*b) else { break };
                any = true;
                if mantissa >> 59 == 0 {
                    mantissa = (mantissa << 4) | u64::from(d);
                    if seen_point {
                        exponent -= 4;
                    }
                } else {
                    sticky |= d != 0;
                    if !seen_point {
                        exponent += 4;
                    }
                }
            }
            None => break,
        }
        i += 1;
    }
    if !any {
        return None;
    }
    // A trailing '.' without digits after it still belongs to the number in C.
    if matches!(s.get(i), Some(b'p' | b'P')) {
        let mut j = i + 1;
        let neg = match s.get(j) {
            Some(b'-') => {
                j += 1;
                true
            }
            Some(b'+') => {
                j += 1;
                false
            }
            _ => false,
        };
        let n = s[j..].iter().take_while(|b| b.is_ascii_digit()).count();
        if n > 0 {
            let mut e: i64 = 0;
            for b in &s[j..j + n] {
                e = (e * 10 + i64::from(b - b'0')).min(1_000_000);
            }
            exponent += if neg { -e } else { e };
            i = j + n;
        }
    }
    // Sixty significant bits plus a sticky bit round correctly to 53.
    let m = (mantissa << 1) | u64::from(sticky);
    // In two factors: the power alone can be too small for an `f64` when the value is not.
    let power = (exponent - 1).clamp(-2200, 2200) as i32;
    let v = (m as f64) * 2f64.powi(power / 2) * 2f64.powi(power - power / 2);
    Some((v, i))
}

/// `strtol(s, &end, 10)`: value (saturating at the limits of `long`) and bytes
/// consumed; `(0, 0)` if there is no number.
#[must_use]
pub fn strtol(s: &[u8]) -> (i64, usize) {
    let mut i = skip_space(s);
    let negative = match s.get(i) {
        Some(b'-') => {
            i += 1;
            true
        }
        Some(b'+') => {
            i += 1;
            false
        }
        _ => false,
    };
    let n = s[i..].iter().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 {
        return (0, 0);
    }
    let mut v: i64 = 0;
    for b in &s[i..i + n] {
        let d = i64::from(b - b'0');
        v = if negative {
            v.saturating_mul(10).saturating_sub(d)
        } else {
            v.saturating_mul(10).saturating_add(d)
        };
    }
    (v, i + n)
}

/// `sscanf(s, "%d", &v)`: the integer and bytes consumed, or `None` if the
/// conversion fails. Values outside `int` wrap (the C result is undefined there).
#[must_use]
pub fn scan_int(s: &[u8]) -> Option<(i32, usize)> {
    match strtol(s) {
        (_, 0) => None,
        (v, n) => Some((v as i32, n)),
    }
}

/// `sscanf(s, "%Ns", buf)`: the next run of at most `max` non-space bytes after white
/// space, and the bytes consumed. `None` at the end of the string.
#[must_use]
pub fn scan_word(s: &[u8], max: usize) -> Option<(&[u8], usize)> {
    let start = skip_space(s);
    let len = s[start..].iter().take(max).take_while(|b| !is_space(**b)).count();
    (len > 0).then(|| (&s[start..start + len], start + len))
}

/// The lines of a text file as `fgets2` returns them with a buffer of `size` bytes: split
/// at `\n` and cut at the first `\r`. A last line without a newline is returned too, cut at
/// its first NUL. `None` stands for a line `fgets2` ends the program on: longer than
/// `size - 2` characters, or with a NUL before its newline.
pub fn lines(text: &[u8], size: usize) -> impl Iterator<Item = Option<&[u8]>> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let end = rest.iter().position(|b| *b == b'\n');
        let line = &rest[..end.unwrap_or(rest.len())];
        rest = end.map_or(&[], |n| &rest[n + 1..]);
        if line.len() + 2 > size || (end.is_some() && line.contains(&0)) {
            return Some(None);
        }
        let cut = line.iter().position(|b| *b == b'\r' || *b == 0).unwrap_or(line.len());
        Some(Some(&line[..cut]))
    })
}

/// `sscanf(s, "%lf", &v)`: the value and the bytes consumed. `None` when the conversion
/// fails. For a field width, pass that many bytes from the first that is no white space.
///
/// Where [`strtod`] finds the longest number, this takes characters as long as they can
/// begin one, as glibc does: `1e` and `1e+` are read completely with the value 1, and `0x`
/// and `infi` are no numbers. `nan(…)` ends after `nan`. Other C libraries differ (F-46).
#[must_use]
pub fn scan_float(s: &[u8]) -> Option<(f64, usize)> {
    let start = skip_space(s);
    let first = start + usize::from(matches!(s.get(start), Some(b'+' | b'-')));
    let body = &s[first..];
    if eq_ignore_case(body, b"nan") {
        return strtod(&s[..first + 3]);
    }
    if eq_ignore_case(body, b"inf") {
        let more = matches!(body.get(3), Some(b'i' | b'I'));
        return if !more || eq_ignore_case(body, b"infinity") { strtod(s) } else { None };
    }
    let hex = eq_ignore_case(body, b"0x");
    let exponent_letter = if hex { b'p' } else { b'e' };
    let mut n = if hex { 2 } else { 0 };
    let (mut digit, mut point, mut exponent) = (false, false, false);
    while let Some(c) = body.get(n) {
        if c.is_ascii_digit() || (hex && !exponent && c.is_ascii_hexdigit()) {
            digit = true;
        } else if exponent && matches!(c, b'+' | b'-') {
            if !body[n - 1].eq_ignore_ascii_case(&exponent_letter) {
                break;
            }
        } else if digit && !exponent && c.eq_ignore_ascii_case(&exponent_letter) {
            exponent = true;
            point = true;
        } else if *c == b'.' && !point {
            point = true;
        } else {
            break;
        }
        n += 1;
    }
    if hex && n == 2 {
        return None;
    }
    strtod(&s[..first + n]).map(|(v, _)| (v, first + n))
}

/// `printf("%W.Pf", v)`: fixed notation, right-aligned in `width`. Infinite values
/// print as `inf`/`-inf`; NaN prints as `nan` (the sign of a NaN is printed by glibc
/// and not by macOS; it is dropped here).
#[must_use]
pub fn fmt_f(v: f64, width: usize, precision: usize) -> String {
    if v.is_nan() {
        format!("{:>width$}", "nan")
    } else if v.is_infinite() {
        format!("{:>width$}", if v > 0.0 { "inf" } else { "-inf" })
    } else {
        format!("{v:width$.precision$}")
    }
}

fn non_finite(v: f64) -> Option<String> {
    if v.is_nan() {
        // The C libraries differ in whether they show the sign.
        return Some("nan".into());
    }
    v.is_infinite().then(|| if v > 0.0 { "inf".into() } else { "-inf".into() })
}

/// `printf("%.*e")`: at least two digits in the exponent, which has a sign.
#[must_use]
pub fn format_exp(v: f64, precision: usize) -> String {
    if let Some(s) = non_finite(v) {
        return s;
    }
    let s = format!("{v:.precision$e}");
    let (mantissa, exponent) = s.split_once('e').unwrap_or((&s, "0"));
    let (sign, digits) = exponent.strip_prefix('-').map_or(('+', exponent), |d| ('-', d));
    format!("{mantissa}e{sign}{digits:0>2}")
}

/// `printf("%.*g")`, with `alternate` `printf("%#.*g")`: `precision` significant digits,
/// with an exponent when that is below -4 or not below the precision. Zeros at the end are
/// kept only in the alternate form, which always has a decimal point.
#[must_use]
pub fn format_general(v: f64, precision: usize, alternate: bool) -> String {
    if let Some(s) = non_finite(v) {
        return s;
    }
    let precision = precision.max(1);
    let exp = format_exp(v, precision - 1);
    let (mantissa, exponent) = exp.split_once('e').unwrap_or((&exp, "+00"));
    let x: i32 = exponent.parse().unwrap_or(0);
    let tidy = |s: &str| {
        if alternate {
            if s.contains('.') { s.to_owned() } else { format!("{s}.") }
        } else if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    match usize::try_from(i64::try_from(precision).unwrap_or(i64::MAX) - 1 - i64::from(x)) {
        Ok(decimals) if x >= -4 => tidy(&format!("{v:.decimals$}")),
        _ => format!("{}e{exponent}", tidy(mantissa)),
    }
}

/// `printf("%*s")`: right-aligned in a field of `width` bytes.
#[must_use]
pub fn pad_left(s: &str, width: usize) -> String {
    format!("{}{s}", " ".repeat(width.saturating_sub(s.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strtod_takes_the_longest_number() {
        let cases: [(&str, Option<(f64, usize)>); 22] = [
            ("1.5", Some((1.5, 3))),
            ("  -2.25x", Some((-2.25, 7))),
            ("+.5", Some((0.5, 3))),
            ("5.", Some((5.0, 2))),
            (".", None),
            ("", None),
            ("abc", None),
            ("-", None),
            ("1e3", Some((1000.0, 3))),
            ("1e", Some((1.0, 1))),
            ("1e+", Some((1.0, 1))),
            ("1E-2z", Some((0.01, 4))),
            ("1.2.3", Some((1.2, 3))),
            ("0x10", Some((16.0, 4))),
            ("0x1.8p1", Some((3.0, 7))),
            ("0x", Some((0.0, 1))),
            ("0xg", Some((0.0, 1))),
            ("inf", Some((f64::INFINITY, 3))),
            ("-Infinity!", Some((f64::NEG_INFINITY, 9))),
            ("infin", Some((f64::INFINITY, 3))),
            ("\t 7 8", Some((7.0, 3))),
            ("1e400", Some((f64::INFINITY, 5))),
        ];
        for (text, expected) in cases {
            assert_eq!(strtod(text.as_bytes()), expected, "{text:?}");
        }
        let (v, n) = strtod(b"nan(abc)1").unwrap();
        assert!(v.is_nan() && n == 8);
        let (v, n) = strtod(b"NaN(").unwrap();
        assert!(v.is_nan() && n == 3);
        // Correct rounding of a long decimal and of a hex float beyond 53 bits.
        assert_eq!(strtod(b"0.1").unwrap().0.to_bits(), 0.1_f64.to_bits());
        assert_eq!(strtod(b"0x1p-1060").unwrap().0, f64::from_bits(1 << 14));
        assert_eq!(strtod(b"0x1.00000000000008p0").unwrap().0, 1.0);
        assert_eq!(strtod(b"0x1.00000000000018p0").unwrap().0, 1.0 + 2.0 * f64::EPSILON);
        assert_eq!(strtod(b"0x1.00000000000008001p0").unwrap().0, 1.0 + f64::EPSILON);
    }

    #[test]
    fn integers_and_words() {
        assert_eq!(strtol(b"  42abc"), (42, 4));
        assert_eq!(strtol(b"-7"), (-7, 2));
        assert_eq!(strtol(b"x"), (0, 0));
        assert_eq!(strtol(b"+"), (0, 0));
        assert_eq!(strtol(b"99999999999999999999").0, i64::MAX);
        assert_eq!(scan_int(b" 12 3"), Some((12, 3)));
        assert_eq!(scan_int(b""), None);
        assert_eq!(scan_word(b"  SOLxx  OW", 5), Some((&b"SOLxx"[..], 7)));
        assert_eq!(scan_word(b"ABCDEFG", 5), Some((&b"ABCDE"[..], 5)));
        assert_eq!(scan_word(b"   ", 5), None);
    }

    #[test]
    fn lines_follow_fgets2() {
        let text = b"one\r\ntwo\n\nthr\0ee\nlast\0x";
        let got: Vec<Option<&[u8]>> = lines(text, 100).collect();
        assert_eq!(got, [Some(&b"one"[..]), Some(b"two"), Some(b""), None, Some(b"last")]);
        assert_eq!(lines(b"", 100).count(), 0);
        assert_eq!(lines(b"\n", 100).count(), 1);
        // The carriage return and what follows count.
        assert_eq!(lines(b"abcd\n", 6).next(), Some(Some(&b"abcd"[..])));
        assert_eq!(lines(b"a\rbcd\n", 6).next(), Some(None));
    }

    #[test]
    fn scan_float_takes_what_can_begin_a_number() {
        for (text, want) in [
            ("1.5 2", Some((1.5, 3))),
            (" -2e", Some((-2.0, 4))),
            ("1e+ 2", Some((1.0, 3))),
            ("1e5+2", Some((1e5, 3))),
            ("0x", None),
            ("0xg", None),
            ("0x1p", Some((1.0, 4))),
            ("0x1.8p1", Some((3.0, 7))),
            ("infi", None),
            ("inf x", Some((f64::INFINITY, 3))),
            ("infinity", Some((f64::INFINITY, 8))),
            (".", None),
            ("e5", None),
            ("1..2", Some((1.0, 2))),
            ("", None),
        ] {
            assert_eq!(scan_float(text.as_bytes()), want, "{text:?}");
        }
        assert_eq!(scan_float(b"nan(1)").unwrap().1, 3);
    }

    #[test]
    fn fixed_formatting_matches_printf() {
        assert_eq!(fmt_f(1.0005, 8, 3), "   1.000"); // 1.0005 is below the tie in binary
        assert_eq!(fmt_f(0.5, 8, 0), "       0"); // ties to even
        assert_eq!(fmt_f(1.5, 8, 0), "       2");
        assert_eq!(fmt_f(-0.0004, 8, 3), "  -0.000");
        assert_eq!(fmt_f(123456.789, 8, 3), "123456.789");
        assert_eq!(fmt_f(f64::INFINITY, 8, 3), "     inf");
        assert_eq!(fmt_f(f64::NEG_INFINITY, 8, 3), "    -inf");
        assert_eq!(fmt_f(f64::NAN, 8, 3), "     nan");
    }
}
