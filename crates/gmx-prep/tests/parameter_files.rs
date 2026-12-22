// SPDX-License-Identifier: LGPL-2.1-or-later
//! The parameter files of the upstream tests of `get_ir`, written as in their reference data.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use gmx_core::GmxResult;
use gmx_prep::run_parameters::{self, RunParameters};
use gmx_prep::warnings::{Severity, Warnings};
use gmx_testkit::refdata;

fn read(text: &str) -> (GmxResult<RunParameters>, Warnings) {
    let mut w = Warnings::new(false);
    let run = run_parameters::read(text.as_bytes(), Path::new("a.mdp"), || 256, &mut w);
    (run, w)
}

fn reference(test: &str) -> String {
    let xml =
        std::fs::read_to_string(refdata::path(&format!("gmxpreprocess/GetIrTest_{test}.xml")))
            .unwrap();
    let start = "<String Name=\"OutputMdpFile\">";
    let text = &xml[xml.find(start).unwrap() + start.len()..xml.find("</String>").unwrap()];
    text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

#[test]
fn upstream_files_are_written_as_the_reference() {
    let fmm = "fmm-backend = exafmm\nfmm-exafmm-order = 6\nfmm-exafmm-direct-range = 2\n\
               fmm-exafmm-direct-provider = GROMACS\nfmm-exafmm-tree-type = uniform\n\
               fmm-exafmm-tree-depth = 0\nfmm-exafmm-max-particles-per-cell = 0\n\
               fmm-fmsolvr-order= 8\nfmm-fmsolvr-direct-range = 2\n\
               fmm-fmsolvr-direct-provider = FMM\nfmm-fmsolvr-dipole-compensation = yes\n\
               fmm-fmsolvr-tree-depth = 3\nfmm-fmsolvr-sparse = no";
    let kinds = "; File to run my simulation\ntitle = simulation\ndefine = -DBOOLVAR -DVAR=VALUE\n\
                 ;\nxtc_grps = System ; was Protein\ninclude = -I/home/me/stuff\n\ntau-t = 0.1 0.3\n\
                 ref-t = ;290 290\ntinit = 0.3\ninit_step = 0\nnstcomm = 100\nintegrator = steep";
    for (test, text) in [
        ("HandlesDifferentKindsOfMdpLines", kinds),
        ("AcceptsKeyWithoutValue", "xtc_grps = "),
        ("AcceptsDefineParametersWithValuesIncludingAssignment", "define = -DBOOL -DVAR=VALUE"),
        ("AcceptsEmptyLines", ""),
        ("AcceptsElectricField", "electric-field-x = 1.2 0 0 0"),
        ("AcceptsElectricFieldPulsed", "electric-field-y = 3.7 2.0 6.5 1.0"),
        ("AcceptsElectricFieldOscillating", "electric-field-z = 3.7 7.5 0 0"),
        ("AcceptsImplicitSolventNo", "implicit-solvent = no"),
        ("AcceptsMimic", "integrator = mimic\nQMMM-grps = QMatoms"),
        ("AcceptsFmmOptions", fmm),
    ] {
        let (run, w) = read(text);
        let run = run.unwrap();
        assert_eq!(w.count(Severity::Error), 0, "{test}: {:?}", w.messages());
        let expected = reference(test);
        for (n, (a, b)) in run.text.lines().zip(expected.lines()).enumerate() {
            assert_eq!(a, b, "{test}, line {n}");
        }
        assert_eq!(run.text, expected, "{test}");
        assert!(run.options.made_seed && run.options.seed == 256);
    }
}

#[test]
fn upstream_mistakes_are_errors() {
    for (text, message) in [
        ("title simulation", "No '=' to separate"),
        ("= -I/home/me/stuff", "No .mdp parameter name was found"),
        (" = ", "No .mdp parameter name or value was found"),
        ("implicit-solvent = yes", "Invalid enum"),
    ] {
        let (run, w) = read(text);
        assert!(run.is_err() && w.messages()[0].text.starts_with(message), "{text}");
    }
    let (run, _) = read("verlet-buffer-drift = 1.3\nverlet-buffer-tolerance = 2.7");
    assert!(run.unwrap_err().message().starts_with("A parameter is present with both"));
}

#[test]
fn what_gromacs_has_no_result_for_is_an_error() {
    for text in [
        "swapcoords = X\niontypes = -4",
        "swapcoords = X\niontypes = 1000000",
        "nwall = 3\nwall-atomtype = a b c",
        "define = \0",
        "pull = yes",
        "awh = yes",
        "rotation = yes",
    ] {
        assert!(read(text).0.is_err(), "{text}");
    }
    // Words that are no numbers are errors, and the values are 0.
    let (run, w) = read("free-energy = yes\nfep-lambdas = 0 a 1\ninit-lambda-weights = b 2 3");
    let run = run.unwrap();
    assert_eq!(run.input.fepvals.all_lambda[0], [0.0, 1.0, 0.0]);
    assert_eq!(w.count(Severity::Error), 2);
}
