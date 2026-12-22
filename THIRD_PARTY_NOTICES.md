# Third-party notices

Kamimusuhi builds on published research, open-source software, public datasets, and external services. Those resources are not automatically covered by Kamimusuhi's MIT license.

## FlyWire / Drosophila connectome

Kamimusuhi research notes may discuss or experimentally use FlyWire connectome data.

As of 2026-09-11, FlyWire states that its **public release data is available under CC BY-NC 4.0**. Use of FlyWire data must follow FlyWire's current licensing and citation guidance, including attribution to the applicable FlyWire publications and contributors.

- License identifier: `CC-BY-NC-4.0`
- FlyWire citation and public-release guidance: https://home.flywire.ai/guidelines
- FlyWire terms: https://flywire.ai/tos
- FlyWire / Codex resource: https://codex.flywire.ai/

The Kamimusuhi MIT license does not convert FlyWire data to MIT. Unless a future research artifact explicitly documents redistribution rights, this repository should contain **code, identifiers, provenance, metadata, and derived measurements where permitted**, rather than a bundled copy of the upstream connectome dataset.

Do not commit FlyWire pre-publication/restricted data unless its applicable access and redistribution terms explicitly permit doing so.

## Software dependencies

Rust/Python/system dependencies retain their respective upstream licenses. `Cargo.lock`, package manifests, adapters, or references to a dependency do not relicense that dependency.

## sakiyomi

Amatsukaze optionally builds the [sakiyomi CLI](https://github.com/RNA4219/sakiyomi) from the [pinned fork](https://github.com/eightman999/sakiyomi/tree/aee2018efbe4983597717ba772f35d824cc07729). Its license is installed beside the executable as `sakiyomi.LICENSE`. Retain this notice when distributing the executable.

```text
MIT License

Copyright (c) 2026 RNA4219

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Models and hosted APIs

Model weights, tokenizer files, hosted model outputs, and API-provided content remain subject to the corresponding provider/model licenses and terms. A Kamimusuhi adapter being MIT-licensed does not imply that the connected model or service is MIT-licensed.

When a new third-party dataset or substantial redistributed artifact is added, add its provenance and license here or in a colocated notice before merging it.
