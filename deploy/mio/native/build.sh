#!/usr/bin/env bash
# Build into a new private directory. The three local git stores supply pinned sources.
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
    echo 'usage: bash build.sh LLAMA_REPO MUGEN_REPO FLEX_REPO NEW_BUILD_DIR' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -m 700 -- "$4"
lab=$(cd "$4" && pwd)
snapshot() {
    mkdir "$lab/$3"
    git -C "$1" archive --format=tar "$2" | tar -xf - -C "$lab/$3"
}
snapshot "$1" 88405c1afe4557e6e90e078650d94d61a3a568aa llama
snapshot "$2" e88ec70d8a5c5989d103c4a04e2af66298f8d432 mugen
snapshot "$3" 4628c4a17221b8a72228964c7ee50954901a493e flex
cd "$lab"
export GIT_CEILING_DIRECTORIES="$lab"
python3 -I -B "$here/port_flex.py" llama flex/patches/llama.cpp/norm-wss-batched-flex.patch
cmake -S llama -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_CUDA=OFF \
    -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF
cmake --build build --parallel "${JOBS:-4}" --target llama-server
CARGO_TARGET_DIR="$lab/mugen/target" cargo build --release --offline --manifest-path mugen/Cargo.toml -p mugen-ffi
"${CXX:-c++}" -O2 -std=c++17 -I llama/include -I llama/ggml/include -I mugen/include \
    "$here/kv_roundtrip.cpp" -L build/bin -lllama -lggml -lggml-base -L mugen/target/release -lmugen_ffi \
    -Wl,-rpath,"$lab/build/bin" -Wl,-rpath,"$lab/mugen/target/release" -o kv-roundtrip
