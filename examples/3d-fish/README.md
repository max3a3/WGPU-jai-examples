# 3D Fish example

Port of the TypeGPU `3d-fish` example. A GPU school of 8,192 fish is simulated in a pair of storage
buffers and drawn with instancing over a textured ocean floor.

## Build and run

Stage the models and textures next to the executable, then build:

```powershell
New-Item -ItemType Directory -Force .build | Out-Null
Copy-Item -LiteralPath examples/assets -Destination .build -Recurse -Force
jaic -import_dir modules examples/3d-fish/main.jai -exe .build/3d_fish.exe
& .build/3d_fish.exe --frames 30
```

The headless checks use the same scene, shaders and frame recorder with an offscreen target:

```powershell
jaic -import_dir modules examples/3d-fish/smoke.jai -exe .build/3d_fish_smoke.exe
& .build/3d_fish_smoke.exe
```

`--png PATH` writes the controlled render frame. `3d_fish.exe --frames N --timings` reports CPU
recording and GPU-complete times per frame for the regular frame, a compute-only pass and a
render-only pass; each mode submits and waits for the queue. The example loads `assets/3d-fish/fish.obj`,
`fish.jpg`, `ocean_floor.obj` and `ocean_floor.png` relative to the executable.

## Controls

- Primary drag moves the camera target around the fixed eye; the eye itself does not move.
- Hovering, pressing or dragging repels nearby fish along the eye-to-cursor ray.
- `R` randomizes the school and restarts the 300 ms init-preset transition.
- Escape or closing the window quits. `--frames N` stops after N presented frames.

## What it shows

- Two ping-pong `Mutable(ModelData)` storage arrays feed one explicit compute pipeline. The
  all-pairs simulation reads the current buffer and writes the other; rendering draws the source
  buffer. The parity flag toggles before the dispatch, keeping upstream's one-step lag.
- A single compute pass and a single render pass share one encoder and one submit inside the canvas
  frame callback. The floor clears colour and depth; the fish load both. The floor and both fish
  arrays share one read-only runtime-array layout with a one-record minimum.
- The vertex stage fetches the per-fish record through `@builtin(instance_index)`; the reflected
  model vertex layout carries only position, normal and UV. The sine-wave swim deformation, Phong
  lighting, HSV desaturation, per-fish hue shift and sea fog follow `render.ts`.
- The simulation writes only `position` and `direction`, using squared distance thresholds; scale,
  variant and flags stay where reset placed them. The pointer ray is uploaded once per input batch,
  and the camera uniform only when the view or projection changes.
- The reset dispatch writes one complete randomized record to both buffers from the same seed.
  A fixed seed is used by the smoke.

## Differences from the TypeScript example

- The WGSL bodies are inline `#string WGSL` constants in the corresponding Jai files; shader
  constants are generated from `params.jai` so CPU and GPU values cannot drift.
- `@typegpu/noise` is not checked in, so the reset uses a local xoroshiro64** generator with a
  splitmix-style seed hash. It is deterministic and range-compatible with `randf.sample`, but not
  bit-identical to the upstream generator.
- The pointer line is inactive (zero direction) until the first valid sample; the shader skips ray
  repulsion while inactive instead of repelling from the origin. Drag replay tracks its own source
  and pointer ID, so a second touch cannot take over a drag and capture loss releases only that
  pointer. Invalid or zero extents skip the ray sample and keep it pending for the restored extent.
- The DOM spinner, help overlay and frame timer are native controls, a README and `Frame_Clock`.
- A resize recreates the depth target and updates the projection; the next frame renders it. There
  is no extra resize redraw after a present.
- The HSV conversion is a straight normalized-hue sector conversion: red, green, blue, wrapped hue
  and negative hue are covered by a fixed-input probe through the production WGSL helper.

## Assets and credits

Copied from the repository reference at `ts-reference/assets/3d-fish/`.

- `fish.obj`, `fish.jpg`: "Animated Low Poly Fish" by Sketchfab user Atlas, used under CC BY 4.0,
  modified from the original. <https://sketchfab.com/3d-models/animated-low-poly-fish-64adc2e5a4be471e8279532b9610c878>
- `ocean_floor.obj`: "Rainy Ocean" asset referenced in upstream `scene.ts` (CGTrader).
- `ocean_floor.png`: white sand texture from rawpixel, public domain / CC0.
  <https://www.rawpixel.com/image/6032317/white-sand-texture-free-public-domain-cc0-photo>

Redistribution follows the terms of those sources; the files remain unchanged from the reference
copy.
