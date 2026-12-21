#!/usr/bin/env bash
# The model and runtime are provisioned separately. Never download during startup.
set -euo pipefail
server=$(readlink -e bin/llama-server)
libdir=${MIO_CUDA_LIB:-"$(dirname "$(dirname "$server")")/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64"}
test -f "$libdir/libcudart.so.12"
extra=()
if [[ -n ${MIO_NATIVE_MUSE:-} && ${MIO_QWEN4:-0} != 1 ]]; then
    server=$(readlink -e "$MIO_NATIVE_MUSE/llama-server")
    test -x "$server"
    test -d "$MIO_MUGEN_DIR" && test "$(stat -c '%a:%u' "$MIO_MUGEN_DIR")" = "700:$(id -u)" || exit 1
    libdir="$(dirname "$server"):$libdir"
    # WSS must only touch private, writable weights.
    extra+=(--load-mode none)
fi
if [[ -n ${MIO_CONTROL_VECTOR:-} ]]; then
    test -f "$MIO_CONTROL_VECTOR"
    extra+=(--control-vector "$MIO_CONTROL_VECTOR")
fi
if [[ -n ${MIO_SPEC_TYPE:-} ]]; then
    extra+=(--spec-type "$MIO_SPEC_TYPE")
fi
export LD_LIBRARY_PATH="$libdir"

if [[ ${MIO_QWEN4:-0} == 1 ]]; then
    model=${MIO_MODEL:?MIO_MODEL must be set when MIO_QWEN4=1}
    test -f "$model"
    # Strata-inspired 3-tier MoE execution:
    #   VRAM (RTX 3060 12GB): Attention/DeltaNet + dynamic GPU MoE expert cache (--moe-cache-mib) + 2-slot unified KV
    #   RAM  (31 GiB):        Full MoE experts (-cmoe)
    #   NVMe (mmap lazy):     20B n-gram PLE table (-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on)
    exec "$server" "${extra[@]}" -m "$model" --host "$RUNTIME_DIRECTORY/inference.sock" \
      --offline --no-webui --no-slots --no-warmup --jinja --log-disable \
      --load-mode mmap --lazy-mode on \
      -ot per_layer_token_embd=CPU \
      -cmoe --moe-cache-mib "${MIO_MOE_CACHE_MIB:-5500}" --moe-cache-cpu-share "${MIO_MOE_CPU_SHARE:-0.2}" \
      -c "${MIO_CTX:-65536}" -np "${MIO_SLOTS:-2}" -ngl 99 \
      -t "${MIO_THREADS:-6}" -tb "${MIO_THREADS_BATCH:-6}" \
      -b "${MIO_BATCH:-2048}" -ub "${MIO_UBATCH:-1024}" \
      -fa on -ctk q8_0 -ctv q8_0 --cache-ram "${MIO_CACHE_MIB:-4096}" --no-context-shift
fi

echo '638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa  muse/muse.gguf' | sha256sum --check --quiet
exec "$server" "${extra[@]}" -m muse/muse.gguf --host "$RUNTIME_DIRECTORY/inference.sock" \
  --offline --no-webui --no-slots --no-warmup --jinja --log-disable \
  -c "${MIO_CTX:-65536}" -np "${MIO_SLOTS:-1}" -ngl "${MIO_GPU_LAYERS:-30}" \
  -t "${MIO_THREADS:-5}" -tb "${MIO_THREADS_BATCH:-6}" \
  -b "${MIO_BATCH:-2048}" -ub "${MIO_UBATCH:-256}" \
  -fa on -ctk q8_0 -ctv q8_0 --swa-full --cache-ram "${MIO_CACHE_MIB:-4096}" --no-context-shift
