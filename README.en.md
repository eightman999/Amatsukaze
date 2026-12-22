# Amatsukaze

For a persistent local conversation server, see the [individual API](docs/individual.md) and [Linux CUDA setup](deploy/amatsukaze/README.md). Run `scripts/amatsukaze --resident-api` on a prepared Mac. The portable client and Mac viewer retain their own launch modes.

A local AI assistant with Mio's 3D interface. Kamimusuhi keeps the conversation and its evidence. Minidora Swarm, Miidu and Babelea help select relevant statements, including corrections and withdrawals. The base models stay frozen.

[日本語](README.md) · [Setup](docs/amatsukaze.md) · [Measurements and limitations](evaluation/fusion/README.md) · [3D assets](scripts/mio_humanoit/LICENSES.md)

## Terminal preview for Windows x64, Linux x64 and macOS

Use `amatsukaze` for local chat, `--serve` for an authenticated loopback server or `--connect` for a terminal without Python or weights. The server stores conversation history in memory. The client can also use an existing Kamimusuhi resident. See the [terminal guide](docs/portable.md) for SSH forwarding, CPU and CUDA options, and validation limits.

## Getting started

Use Rust 1.92 and Bash. Run `scripts/demo-local` to check continuity against a temporary fixture without model weights. Run `bash scripts/ci-local.sh` for the local checks.

On Apple Silicon, install Xcode Command Line Tools. Download the [pinned Minidora GLA checkpoint](https://huggingface.co/summerAIO/minidora/blob/53404e26476550a0504575477e7c71235573183c/model.safetensors) (16.4 MB) to `.local/minidora.safetensors` in the repository. The [weights guide](docs/weights.md) includes a download command and checksum. `--prepare` checks this file first, then fetches the remaining required models and tools. Qwen and AXIOM are optional.

```bash
scripts/amatsukaze --prepare --checkpoint .local/minidora.safetensors
scripts/amatsukaze --check --checkpoint .local/minidora.safetensors
scripts/amatsukaze --temporary --open --checkpoint .local/minidora.safetensors --no-writer
```

Omit `--temporary` for persistent conversations. Keep passing the same `--checkpoint` path on each run. Keep both loopback ports private. Remote inference requires an explicit SSH alias and the `/deep` prefix. See [AXIOM](scripts/fusion/axiom/README.md).

This is an independent source snapshot derived from [Kamimusuhi](https://github.com/eightman999/kamimusuhi). Private model weights, local state and the custom sculpt are excluded. Without the sculpt, Mio uses the included 3D wardrobe. See [licensing](LICENSING.md) for third-party terms.
