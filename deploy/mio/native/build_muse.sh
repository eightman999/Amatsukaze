#!/usr/bin/env bash
# Pinned Linux x64 variant. No model load, deployment or system installation.
set -euo pipefail
umask 077
if [[ $# != 6 || "$(uname -sm)" != "Linux x86_64" ]]; then
    echo 'usage: bash build_muse.sh LLAMA_REPO MUGEN_REPO FLEX_REPO ENGRAMER_REPO CUDA_PLUGIN NEW_DIR' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
plugin=$(readlink -e "$5")
echo "ad52200485399d2a8f8bc293a865cd94dc20c141458d395835a34c300514d8b2  $plugin" | sha256sum --check --quiet
mkdir -m 700 -- "$6"
lab=$(cd "$6" && pwd)
snapshot() {
    mkdir "$lab/$3"
    git -C "$1" archive --format=tar "$2" | tar -xf - -C "$lab/$3"
}
snapshot "$1" 88405c1afe4557e6e90e078650d94d61a3a568aa llama
snapshot "$2" e88ec70d8a5c5989d103c4a04e2af66298f8d432 mugen
snapshot "$3" 4628c4a17221b8a72228964c7ee50954901a493e flex
snapshot "$4" d8abca278d4263a4613312208d8837a2a0e20b1f engr
cd "$lab"
export GIT_CEILING_DIRECTORIES="$lab"
python3 -I -B "$here/port_flex.py" llama flex/patches/llama.cpp/norm-wss-batched-flex.patch
(cd llama && git apply --check "$here/muse-server.patch" && git apply "$here/muse-server.patch")
export CARGO_TARGET_DIR="$lab/target"
cargo build --release --offline --manifest-path mugen/Cargo.toml -p mugen-core
mkdir -p build/bin
opts=(--edition=2021 -O --extern "mugen_core=$lab/target/release/libmugen_core.rlib" "$here/mugen_pages.rs")
rustc "${opts[@]}" --test -o verify-pages
./verify-pages
rustc "${opts[@]}" --crate-type staticlib -o build/libmio_pages.a
cmake -G Ninja -S llama -B build -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON \
    -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX=ON -DGGML_OPENMP=ON \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG"
cmake --build build -j "${JOBS:-4}" --target llama-server
bash "$here/package_muse.sh" "$lab" "$plugin"
