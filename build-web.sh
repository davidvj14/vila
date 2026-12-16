#!/bin/sh

set -eu
cd "$(dirname "$0")"

# Paths of the build machine (home folder, registry) end up in panic
# messages; keep them out of a file that will be public.
#
# The interpreter recurses as deeply as the programs it runs; give the wasm
# stack (in the module's memory) 16 MiB rather than the default 1.
export RUSTFLAGS="--remap-path-prefix=$HOME=~ -C link-arg=-zstack-size=16777216 ${RUSTFLAGS:-}"
if [ "$(uname)" = Darwin ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$(rustc --print sysroot)/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
fi
cargo build --profile web --target wasm32-unknown-unknown

PATH="$PATH:${CARGO_HOME:-$HOME/.cargo}/bin"

rm -rf web/dist
mkdir -p web/dist
wasm-bindgen --target web --no-typescript --out-dir web/dist --out-name vila \
  target/wasm32-unknown-unknown/web/vila.wasm
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int \
    -o web/dist/vila_bg.wasm web/dist/vila_bg.wasm
fi
cp web/index.html web/cad-worker.js web/dist/

echo "built web/dist ($(du -sh web/dist | cut -f1)); try it with:"
echo "  python3 -m http.server 8080 --directory web/dist"
