# Jai WebGPU Examples

This project ports WebGPU examples and APIs to Jai. It includes `T_WGPU`, a Jai implementation of the TypeGPU-style API, `OGPU`, a Jai port of oframe/ogpu's scene and rendering engine, and `WGPU_Matrix`, a Jai port of wgpu-matrix's `mat4` API. Runnable examples are under `examples/` and are based on upstream WebGPU and TypeGPU examples.

## Build examples

Install Jai with `jaic` available on `PATH`, then run from the repository root:

```powershell
jaic build_all.jai
```

The compile-time build script creates one executable per example in `.build/` and stages assets under `.build/assets/`.
Each example directory also has a `README.md` with build instructions for that example.

## Tests

```powershell
powershell -NoProfile -File tools/run_tests.ps1
```

## Licenses and acknowledgements

This project is licensed under the MIT License. See [LICENSE](LICENSE).

The project includes ports, adaptations, reference code, or other material based on these projects. Their upstream license terms apply to the corresponding material:

- [TypeGPU](https://github.com/software-mansion/TypeGPU) — MIT License, copyright Software Mansion.
- [ogpu](https://github.com/oframe/ogpu) — Unlicense, dedicated to the public domain.
- [WebGPU Fundamentals](https://github.com/webgpu/webgpufundamentals) — BSD 3-Clause License, copyright GfxFundamentals Contributors.
- [webgpu-utils](https://github.com/greggman/webgpu-utils) — MIT License, copyright Gregg Tavares.
- [wgpu-matrix](https://github.com/greggman/wgpu-matrix) — MIT License, copyright Gregg Tavares.

Consult the linked upstream license files for the complete terms: [TypeGPU](https://github.com/software-mansion/TypeGPU/blob/main/LICENSE), [ogpu](https://github.com/oframe/ogpu/blob/main/LICENSE), [WebGPU Fundamentals](https://github.com/webgpu/webgpufundamentals/blob/main/LICENSE), [webgpu-utils](https://github.com/greggman/webgpu-utils/blob/dev/LICENSE.md), and [wgpu-matrix](https://github.com/greggman/wgpu-matrix/blob/main/LICENSE.md).

## Screenshots

![Examples app](screenshot/image-1.png)

![More examples](screenshot/image-2.png)
