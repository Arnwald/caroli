#!/usr/bin/env bash
# Builds the documentation into docs/public: the maths and physics site (Zola 0.23) and, in
# docs/public/api, the API reference (rustdoc) of the published crates.
#
#   docs/build.sh                               the API pages of this machine's platform
#   DOC_TARGET=aarch64-apple-darwin docs/build.sh   those of macOS, from another system
#
# The published pages are those of macOS with the `cuda` feature, so that they show every
# backend (Accelerate and Metal exist only on macOS). From Linux, the macOS target needs
# `rustup target add aarch64-apple-darwin` (no C compiler: no dependency compiles C for it).
set -euo pipefail
cd "$(dirname "$0")/.."

command -v zola > /dev/null || { echo "zola not found: install Zola 0.23 (https://www.getzola.org)"; exit 1; }
zola --root docs build
# /api/ is rustdoc's: a page of the site there would be overwritten below.
[ ! -e docs/public/api ] || { echo "a page of the site is published at /api/, where the API reference goes"; exit 1; }

# Every crate but the validation and the benchmarks; a broken intra-doc link is an error.
RUSTDOCFLAGS="${RUSTDOCFLAGS:-} -D warnings" cargo doc --workspace --no-deps --features caroli-gpu/cuda \
    --exclude caroli-validation --exclude caroli-bench ${DOC_TARGET:+--target "$DOC_TARGET"}
doc="target/${DOC_TARGET:+$DOC_TARGET/}doc"
rm -rf docs/public/api
cp -R "$doc" docs/public/api
# /doc/caroli/api/ opens the facade crate.
cat > docs/public/api/index.html <<'HTML'
<!doctype html>
<meta charset="utf-8">
<title>caroli API reference</title>
<meta http-equiv="refresh" content="0; url=caroli/index.html">
<link rel="canonical" href="caroli/index.html">
<p><a href="caroli/index.html">The caroli API reference</a></p>
HTML
echo "Documentation built in docs/public (site) and docs/public/api (API reference)."
