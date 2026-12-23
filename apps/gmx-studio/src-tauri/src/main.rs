// SPDX-License-Identifier: LGPL-2.1-or-later
// The desktop shell. Everything it does is in the library beside this file, so that it
// can be tested without a window.
#![forbid(unsafe_code)]
// A console window behind the application on Windows helps nobody.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    gmx_studio::run();
}
