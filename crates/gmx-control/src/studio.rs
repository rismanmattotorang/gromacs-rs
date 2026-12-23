// SPDX-License-Identifier: LGPL-2.1-or-later
//! The Studio front end, served by the server it talks to.
//!
//! Built with the feature `studio`, the files of `apps/gmx-studio/ui/dist` are part of
//! the program: a server is one file, the page comes from the same origin as the API, and
//! a browser fetches nothing from anywhere else. Without the feature the table is empty
//! and the routes answer 404, so a server builds without Node.

use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

/// One file of the built front end.
pub(crate) struct Asset {
    /// Where it is served, without a leading slash.
    pub(crate) path: &'static str,
    /// Its content.
    pub(crate) bytes: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/studio_assets.rs"));

/// Whether this program carries the front end.
#[must_use]
pub fn built_in() -> bool {
    !ASSETS.is_empty()
}

/// What to send for a file name.
fn content_type(path: &str) -> &'static str {
    match path.rsplit_once('.').map(|(_, e)| e) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("ico") => "image/vnd.microsoft.icon",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    }
}

/// The file served at `path`, if there is one.
fn asset(path: &str) -> Option<&'static Asset> {
    let wanted = path.trim_start_matches('/');
    let wanted = if wanted.is_empty() { "index.html" } else { wanted };
    ASSETS.iter().find(|asset| asset.path == wanted)
}

/// Answers a request for the front end.
///
/// A name with a hash in it never changes, so it may be kept for a year; `index.html`
/// must not be kept at all, or a new version of the server would serve an old page. An
/// address that is not a file is the page itself, because the front end routes inside it.
pub(crate) fn serve(path: &str) -> Response {
    let Some(asset) = asset(path).or_else(|| asset("index.html")) else {
        return (StatusCode::NOT_FOUND, "this server was built without the Studio front end")
            .into_response();
    };
    let cache =
        if asset.path == "index.html" { "no-store" } else { "public, max-age=31536000, immutable" };
    (
        [
            (header::CONTENT_TYPE, content_type(asset.path)),
            (header::CACHE_CONTROL, cache),
            // The page is the only one allowed to frame itself.
            (header::X_FRAME_OPTIONS, "SAMEORIGIN"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        asset.bytes,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_server_without_the_front_end_says_so() {
        if built_in() {
            return;
        }
        let answer = serve("/");
        assert_eq!(answer.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn names_say_what_they_are() {
        assert_eq!(content_type("index.html"), "text/html; charset=utf-8");
        assert_eq!(content_type("assets/index-ab12.js"), "text/javascript; charset=utf-8");
        assert_eq!(content_type("assets/style.css"), "text/css; charset=utf-8");
        assert_eq!(content_type("noext"), "application/octet-stream");
    }
}
