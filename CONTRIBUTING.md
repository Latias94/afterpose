# Contributing to afterpose

## Clean-room development

Write original implementations from public specifications, papers and observable
behavior. Cite the source of algorithms and test data in your pull request.
Keep proprietary engine code, reverse-engineered source, restricted assets and
confidential material out of the repository. Use synthetic fixtures where
possible. For third-party assets, document their provenance, redistribution
terms and attribution. Submit only work you can license under MIT or Apache-2.0.

## Determinism and portability

- Route sensitive floating-point operations through `afterpose::math`. Preserve
  evaluation order, explicit division and stable tie-breaking. Avoid `mul_add`,
  `recip`, approximate reciprocal square roots and direct axis rotation constructors.
- Keep core code free of `unsafe`, `HashMap` and `HashSet`. Use dense slices or
  an explicitly ordered traversal. Reuse frame buffers and test rollback from
  a cloned state.
- Keep `glam/scalar-math`, `glam/core-simd` and `glam/libm` disabled in the core
  crates. The deterministic backend uses `glam/nostd-libm` and preserves SIMD
  alignment for host renderers.
- Keep the two core libraries compatible with Rust 1.85 and `no_std` + `alloc`.
  The Rapier adapter and `afterpose-tests` require Rust 1.89. The sandbox
  requires Rust 1.95 or newer.
- Investigate a change to the deterministic pipeline hash `0x8403F747CD63461F` (or 60-tick rolling hash `0x39F2D3D1FE47B3B6`)
  at the first divergent frame. Explain intentional changes and include Linux,
  Windows and Apple Silicon results before changing the reference.

## Local verification

Use the stable Rust pin in `.github/actions/install-rust/action.yml` with
`rustfmt`, `clippy` and the `wasm32-unknown-unknown` target. Install `cargo-nextest`,
`cargo-deny` and `actionlint`. The determinism checker needs Python 3.11 or newer.
Run these commands at the workspace root.

```sh
cargo fmt --all -- --check
python3 -B scripts/check_determinism_hygiene.py
python3 -B scripts/check_determinism_hygiene.py --self-test
python3 -B scripts/check_release_version.py check
python3 -B scripts/check_release_version.py --self-test
cargo deny check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo nextest run --locked --profile ci --workspace --all-features
cargo nextest run --locked --profile ci -p afterpose-tests --no-default-features
cargo test --locked --doc --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
cargo check --locked -p afterpose -p afterpose-motion-matching --no-default-features --features deterministic,serde
cargo check --locked -p afterpose-sandbox --lib --target wasm32-unknown-unknown
cargo package --locked --registry crates-io -p afterpose -p afterpose-motion-matching -p afterpose-rapier3d
actionlint
```

For a quick core check, run `cargo nextest run --locked --profile ci -p afterpose --lib`.
Describe the behavior change, tests and any remaining platform gaps in your pull
request. Keep generated WebAssembly binaries out of Git.

## Release checklist

1. Update `[workspace.package].version` and the `afterpose` dependency version
   together. Refresh `Cargo.lock`, move the relevant notes from `[Unreleased]`
   to a `## [X.Y.Z]` section and run the local checks. Confirm the package
   metadata and tag with `python3 -B scripts/check_release_version.py check --tag vX.Y.Z`.
2. Run **Release crates** manually with `dry_run` enabled on the release commit.
   An empty tag rehearses the selected ref. The read-only `verify` job packages
   and builds all three archives together before any upload. Cargo 1.100 uses a
   temporary registry so both dependents can build against the packaged core.
   Rehearsals end here, without entering `crates-io` or requesting an OIDC token.
3. Protect the `crates-io` environment and release tags. For each existing crate,
   configure a crates.io Trusted Publisher for `Latias94/afterpose`, workflow
   `release-crates.yml`, environment `crates-io`. Only `publish-crates` has
   `id-token: write` and exchanges the GitHub OIDC identity for a short-lived
   token on a tag push or an explicit live dispatch. Keep long-lived registry
   tokens out of CI.
4. For a new crate name, bootstrap it once with an authorized crates.io account
   from a clean checkout of the exact release commit. Run
   `cargo publish --locked -p NAME --registry crates-io` for each new name in
   order, waiting for index visibility between packages. Start with `afterpose`, then
   `afterpose-motion-matching`, then `afterpose-rapier3d`. Configure the Trusted
   Publisher for each new crate before pushing the tag.
5. Push the `vX.Y.Z` tag at the verified commit and approve the environment.
   The workflow checks the checksum, clean commit and `crates/NAME` source path
   of existing packages. It publishes missing versions in order and uses the
   changelog section for the GitHub release, publishing an existing draft if present.
6. Check all three crates.io versions, docs.rs builds and GitHub release notes.
   To resume a partial release, rerun the same tag with `dry_run` disabled.
   Never move a released tag. A dirty or mismatched archive requires investigation
   and a new version if the published contents need correction.
