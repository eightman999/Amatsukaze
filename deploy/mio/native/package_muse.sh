#!/usr/bin/env bash
# Relocate the private build without embedding a dependency on the staging path.
set -euo pipefail
umask 077
plugin=$(readlink -e "$2")
echo "ad52200485399d2a8f8bc293a865cd94dc20c141458d395835a34c300514d8b2  $plugin" | sha256sum --check --quiet
cd "$1"
mkdir release
cp -a build/bin release/bin
for path in release/bin/*; do
    [[ -L "$path" || "$path" == */libggml-cuda.so ]] && continue
    patchelf --set-rpath '$ORIGIN' "$path"
done
install -m 700 "$plugin" release/bin/libggml-cuda.so
cp -r engr/src/engramer release/
for name in llama mugen flex engr; do
    install -m 600 "$name/LICENSE" "release/$name.LICENSE"
done
