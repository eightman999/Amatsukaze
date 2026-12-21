#!/usr/bin/env bash
# The model and runtime are provisioned separately. Never download during startup.
set -euo pipefail
server=$(readlink -e bin/llama-server)
libdir=${MIO_CUDA_LIB:-"$(dirname "$(dirname "$server")")/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64"}
test -f "$libdir/libcudart.so.12"
extra=()
if [[ -n ${MIO_NATIVE_MUSE:-} ]]; then
    server=$(readlink -e "$MIO_NATIVE_MUSE/llama-server")
    test -x "$server"
    test -d "$MIO_MUGEN_DIR" && test "$(stat -c '%a:%u' "$MIO_MUGEN_DIR")" = "700:$(id -u)" || exit 1
    libdir="$(dirname "$server"):$libdir"
    # WSS must only touch private, writable weights.
    extra+=(--load-mode none)
fi
export LD_LIBRARY_PATH="$libdir"
echo '638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa  muse/muse.gguf' | sha256sum --check --quiet
exec "$server" "${extra[@]}" -m muse/muse.gguf --host "$RUNTIME_DIRECTORY/inference.sock" \
  --offline --no-webui --no-slots --no-warmup --jinja --log-disable \
  -c 65536 -np 1 -ngl "${MIO_GPU_LAYERS:-30}" -t 5 -tb 6 -ub 256 \
  -fa on -ctk q8_0 -ctv q8_0 --swa-full --cache-ram "${MIO_CACHE_MIB:-4096}" --no-context-shift
