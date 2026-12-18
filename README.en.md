# Amatsukaze

A local AI assistant with Mio's 3D interface. Kamimusuhi keeps the conversation and its evidence. Minidora Swarm, Miidu and Babelea help select relevant statements, including corrections and withdrawals. The base models stay frozen.

[日本語](README.md) · [Setup](docs/amatsukaze.md) · [Measurements and limitations](evaluation/fusion/README.md) · [3D assets](scripts/mio_humanoit/LICENSES.md)

## Getting started

Use Rust 1.92 and Bash. Run `scripts/demo-local` to check continuity against a temporary fixture without model weights. Run `bash scripts/ci-local.sh` for the local checks.

On Apple Silicon, install Xcode Command Line Tools and supply the required [Minidora checkpoint](scripts/fusion/sources.lock.json). Pass `--checkpoint PATH` to each command if it is outside the default location. The first command downloads missing public dependencies.

```bash
scripts/amatsukaze --prepare
scripts/amatsukaze --check
scripts/amatsukaze --temporary --open
```

Use `scripts/amatsukaze --open` for persistent conversations. Keep both loopback ports private. Remote inference requires an explicit SSH alias and the `/deep` prefix. See [AXIOM](scripts/fusion/axiom/README.md).

This is an independent source snapshot derived from [Kamimusuhi](https://github.com/eightman999/kamimusuhi). Private model weights, local state and the custom sculpt are excluded. Without the sculpt, Mio uses the included 3D wardrobe. See [licensing](LICENSING.md) for third-party terms.
