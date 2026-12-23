# Amatsukaze

**Resident dialogue service, community small-model integration, and inference gateway built on [Kamimusuhi](https://github.com/eightman999/kamimusuhi).**

[日本語](README.md) · [Setup](docs/amatsukaze.md) · [Weights](docs/weights.md) · [Measurements and limitations](evaluation/fusion/README.md) · [Individual API](docs/individual.md) · [OpenCode Gateway](deploy/mio/README.md)

## Three-Repository Split

| Layer | Repository | Responsibility |
|---|---|---|
| **Core** | [Kamimusuhi](https://github.com/eightman999/kamimusuhi) | Continuity kernel, SQLite persistence, authority boundaries, minimal runtime & resident API (Rust) |
| **Experiment** | [Takamimusuhi](https://github.com/eightman999/Takamimusuhi) | Cognitive-organ experiments, negative/invalidated results, research surveys, disposition ledger |
| **Service** | **Amatsukaze** (this repo) | Resident dialogue service, community small-model integration, and inference gateway built on Kamimusuhi |

## Getting Started

Use Rust 1.92 and Bash. Run `bash scripts/ci-local.sh` for model-free local checks (`cargo fmt`, `cargo clippy`, `amatsukaze` / `amatsukaze-api` / `mio-recall` tests, and Python protocol checks).

For the cross-OS terminal preview (`amatsukaze`, `--serve`, `--connect`), see [docs/portable.md](docs/portable.md). For the embedded individual API (`scripts/amatsukaze --resident-api`), see [docs/individual.md](docs/individual.md) and [deploy/amatsukaze/README.md](deploy/amatsukaze/README.md).

## License

[MIT License](LICENSE) · [Licensing scope](LICENSING.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
