//! Public-API surface snapshots for the PARENT workspace (docs/public-api/).
//! Shared implementation + format docs: the `zenutils-apidoc` crate.
//!
//! Only `zenrav1e` is snapshotted (`ivf` is `publish = false`), with default
//! features (`threading`) plus pinned feature surface (`stop,serialize`):
//! - `channel-api` requires `unstable`, which is not part of the supported
//!   semver surface;
//! - `decode_test` / `decode_test_dav1d` (aom-sys / dav1d-sys) link system
//!   libaom/libdav1d, which CI runners and contributor machines don't
//!   reliably have;
//! - `capi` documents `src/capi.rs`, which the include-list excludes from the
//!   published package (`!/src/capi.rs`) — its surface would be a lie for
//!   crates.io consumers (it ships via cargo-c builds instead);
//! - `bench` exposes ~800 internal benchmark helpers that are not user API.
//!
//! The default feature set is pure Rust (`threading` only), so regeneration
//! needs no NASM toolchain on PATH.
#[test]
fn public_api_surface_docs_are_current() {
  zenutils_apidoc::ApiDoc::new()
    .workspace_dir("..")
    .crates(["zenrav1e"])
    .pinned_features("zenrav1e", "stop,serialize")
    .run();
}
