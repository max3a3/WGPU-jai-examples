# Stencil example

Port of the TypeGPU `stencil` example. A stationary triangle writes reference value 1 into an
8-bit stencil attachment; a triangle rotating at 90 degrees per second draws its UV gradient only
where its coverage overlaps that mask.

## Build and run

```powershell
jaic -import_dir modules examples/stencil/main.jai -exe .build/stencil.exe
& .build/stencil.exe --frames 30
```

The headless checks use the same scene and render to a readable `RGBA8Unorm` texture:

```powershell
jaic -import_dir modules examples/stencil/smoke.jai -exe .build/stencil_smoke.exe
& .build/stencil_smoke.exe
```

The WGSL stages are inline `#string WGSL` constants in `stencil.jai`, so there are no assets to
stage and the executables can run from any working directory.

## What it shows

- A stencil-only pipeline with no fragment stage and no colour target writes the mask once per
  stencil texture. Front face `.Always` / `.Replace` writes reference 1; the clear value is 0.
- A colour pipeline with front face `.Equal` and all operations `.Keep` draws the second triangle
  only where the mask compares equal. Both draws use one shared vertex stage with a `vec2f`
  constant array indexed by `@builtin(vertex_index)` and no vertex buffer.
- The writer and the first tested frame are recorded as one `drawMany` batch, one submit. Later
  frames use only the tested pass and load the stored mask. The colour pass clears the full
  drawable to opaque black, so a rectangular window keeps bars outside the square.
- A resize replaces the stencil texture, invalidating the old mask and scheduling one writer pass
  before the next test. The elapsed clock keeps running across the resize.

## Differences from the TypeScript reference

- TypeScript resizes the canvas itself to a 1:1 square. This native example keeps the window size
  and uses `withCenteredViewport` for a square of side `min(width, height)` on both draws.
- The animation clock is `Example_Support.Frame_Clock` and starts at the first sample; the angle is
  `elapsed_seconds * PI / 2`.
- The two rotation columns occupy one 16-byte `vec4f` uniform; the vertex stage rebuilds
  `mat2x2f` from `.xy` and `.zw`.
- The surface requests premultiplied alpha when the adapter advertises it, falling back to the
  context's automatic choice otherwise.
