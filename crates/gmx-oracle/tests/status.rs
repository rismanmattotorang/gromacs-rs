// SPDX-License-Identifier: LGPL-2.1-or-later
//! Reports whether the oracle is present, so a skipped differential run is visible.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[test]
fn oracle_status() {
    if gmx_oracle::AVAILABLE {
        #[cfg(gmx_oracle)]
        {
            let v = gmx_oracle::oracle::version();
            println!(
                "oracle: GROMACS {v} (pinned {} @ {})",
                gmx_oracle::PINNED_BRANCH,
                gmx_oracle::PINNED_COMMIT
            );
            assert!(v.contains("2027"), "oracle is not the pinned release line: {v}");
            assert!(!gmx_oracle::oracle::is_double(), "the oracle must be a mixed-precision build");
        }
    } else {
        println!(
            "oracle: NOT BUILT - differential tests are skipped. Run `cargo xtask oracle build`."
        );
        assert!(
            std::env::var("GMX_ORACLE_REQUIRED").map_or(true, |v| v != "1"),
            "GMX_ORACLE_REQUIRED=1 but the oracle is not available"
        );
    }
}
