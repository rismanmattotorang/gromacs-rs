// SPDX-License-Identifier: LGPL-2.1-or-later
//! Numbers as `printf` writes them, and the codes of graph files.
#![allow(clippy::unwrap_used)]

use gmx_io::ctext::{format_exp, format_general, pad_left};
use gmx_io::xvg::{self, XvgFormat};

/// Expected values are those of the C standard and of `printf` in glibc.
#[test]
fn numbers_as_printf_writes_them() {
    for (v, precision, expected) in [
        (0.0, 5, "0.00000e+00"),
        (-1234.5, 5, "-1.23450e+03"),
        (1e-300, 2, "1.00e-300"),
        (9.999_999, 2, "1.00e+01"),
        (2.5, 0, "2e+00"),
        (f64::NEG_INFINITY, 3, "-inf"),
        (f64::NAN, 3, "nan"),
    ] {
        assert_eq!(format_exp(v, precision), expected);
    }
    for (v, precision, plain, alternate) in [
        (0.0, 6, "0", "0.00000"),
        (100.0, 6, "100", "100.000"),
        (0.0001, 6, "0.0001", "0.000100000"),
        (0.00001, 6, "1e-05", "1.00000e-05"),
        (123_456.0, 6, "123456", "123456."),
        (1_234_567.0, 6, "1.23457e+06", "1.23457e+06"),
        (999_999.5, 6, "1e+06", "1.00000e+06"),
        (-0.25, 8, "-0.25", "-0.25000000"),
        (3.0, 1, "3", "3."),
        (30.0, 1, "3e+01", "3.e+01"),
        (30.0, 0, "3e+01", "3.e+01"),
        (f64::INFINITY, 6, "inf", "inf"),
    ] {
        assert_eq!(format_general(v, precision, false), plain);
        assert_eq!(format_general(v, precision, true), alternate);
    }
    assert_eq!((pad_left("ab", 4), pad_left("abc", 2)), ("  ab".into(), "abc".into()));
}

#[test]
fn codes_of_graph_files() {
    let text = r"a\sb\S2\N \Lambda\xi \8l\4 é\";
    assert_eq!(xvg::escape(text, XvgFormat::Xmgrace).unwrap(), r"a\sb\S2\N \xL\f{}\xi \xl\f{} é\");
    assert_eq!(xvg::escape(text, XvgFormat::Xmgr).unwrap(), r"a\sb\S2\N \8L\4\xi \8l\4 é\");
    let plain = xvg::escape(r"a\sb\S2\N \Lambda\xi \8l\4\Nz\mu m", XvgFormat::None).unwrap();
    assert_eq!(plain, r"a_b^2 Lambda \xi l zmu m");
    xvg::escape(&"x".repeat(4089), XvgFormat::Xmgrace).unwrap();
    xvg::escape(&"x".repeat(4090), XvgFormat::Xmgrace).unwrap_err();
    let head = xvg::header("made by\nhand", "t", "x", "y", XvgFormat::Xmgrace).unwrap();
    assert!(head.starts_with("# made by\n# hand\n@    title \"t\"\n"), "{head}");
    let names = [String::new(), "b".into()];
    let legend = xvg::legend(&names, XvgFormat::Xmgr).unwrap();
    assert!(legend.ends_with("length 2\n@ legend string 1 \"b\"\n"), "{legend}");
    for s in [
        xvg::header("c", "t", "x", "y", XvgFormat::None),
        xvg::subtitle("s", XvgFormat::None),
        xvg::legend(&names, XvgFormat::None),
    ] {
        assert_eq!(s.unwrap(), "");
    }
}
