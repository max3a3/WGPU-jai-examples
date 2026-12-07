# OGPU Compute Frustum Culling

Native port of the local ogpu [ComputeFrustumCulling](../../ts-reference/ogpu/examples/computefrustumculling/)
sample. A static 20×20 forest is tested on the GPU against a small moving demo camera's six frustum
planes. Survivors are atomic-appended to an index buffer, and the same atomic count drives one
indirect instanced draw. A user camera orbits the scene while an indexed marker rides the demo
camera.

## Build and run

```powershell
jaic -import_dir modules examples/ogpu-culling/main.jai -exe .build/ogpu_culling.exe
jaic -import_dir modules examples/ogpu-culling/smoke.jai -exe .build/ogpu_culling_smoke.exe
./.build/ogpu_culling.exe --frames 30
./.build/ogpu_culling_smoke.exe
```

- `--frames N` ends after `N` rendered frames. Escape or window close exits.
- Primary drag orbits the viewer, Shift + primary or middle drag pans, the wheel dollies. Focus or
  capture loss clears the gesture.

## Source mapping

| Upstream | Jai |
| --- | --- |
| `ComputeFrustumCulling.js` scene, field, cull and marker setup | `compute_frustum_culling.jai` |
| Animation loop, resize and camera input | `main.jai`, `input.jai`, `OGPU.Orbit` |
| `field.wgsl`, `cameramarker.wgsl`, `cull.wgsl` | staged byte-for-byte under `examples/assets/ogpu/computefrustumculling/` |
| `forest.json`, `forest.jpg` | staged unchanged under `examples/assets/ogpu/frustumculling/` |
| Browser InfoBar | omitted |

## Scene and GPU culling

- The forest geometry is non-indexed: 1,560 vertices, position for location 0 and UV for location 1,
  with the local bounding sphere from `OGPU.create_geometry`.
- 400 model matrices are baked in row-major grid order. `x = (i % 20 − 10) × 2`,
  `z = (⌊i / 20⌋ − 10) × 2`, `y = sin(x/2)·sin(z/2)·0.5`; a uniform scale and then a Y rotation are
  drawn per instance. Each world sphere center and radius is baked from the same matrix.
- The forest texture is uploaded with a ten-level 2×2 box-filtered mip chain; the sampler is linear
  on all filters with repeat U/V.
- Group 0 holds the sampler and texture; group 2 holds the read-only `models` and `visible` arrays.
  The field reads `visible[instance_index]` and then `models[id]`.
- The cull kernel's group 0 has the 112-byte plane/count uniform, read-only `spheres`, read-write
  `visible` and the read-write `DrawArgs` record. `instanceCount` is atomic.
- The pre-render callback validates the candidate count against the 400 allocated spheres, uploads
  the planes, clears only the `instanceCount` word and dispatches `ceil(count/64)` workgroups. A
  zero count still clears the word and skips the plane upload and compute pass; 401 candidates are
  rejected before recording. The render pass encodes one indirect field draw plus one indexed
  marker draw in the same command buffer and submission.
- The field shader reads neither engine `object` member, so it does not acquire a per-draw object
  slot; the marker does. The viewer frustum extraction is skipped because both meshes disable CPU
  culling, while the demo camera still updates all six cull planes.

Culling is sphere-vs-plane: a sphere is outside when `dot(normal, center) + constant < −radius` for
any plane. The demo camera is independent of the viewer: `(4 sin t, 2, 2 sin 2t)` looking at
`(4 sin(t+1), 1, 2 sin(2(t+1)))`. The marker is an open 4-sided truncated cone (10 vertices,
24 `u16` indices) with slant normals, parented to the demo pose.

## Verification

`smoke.jai` shares the production client and covers:

- staged geometry counts, ten populated mip levels, marker counts, field shader group slots, the
  compute args minimum size and the 112-byte uniform record metadata;
- mip-helper rejection of short bases, zero/non-power sizes and out-of-range levels, accepting a
  larger valid prefix;
- field-first queue order, one indirect and one indexed draw per offscreen frame, one cull dispatch
  for nonzero input and one pass/submit (no present); candidate counts 0/1/64/65/400 derive the
  expected workgroups, 401 is rejected without work, and the field acquires no engine object slot;
- three engine slot uploads per frame (time, camera, marker) instead of four;
- a CPU oracle over the baked spheres plus outside, inside, mixed and near-tangent fixtures,
  including unique in-range IDs and the count guard with 400 candidates in 448 lanes;
- alternating high/zero visibility: only `instanceCount` resets, the retained visible tail and the
  other three argument words stay intact, and a zero candidate count skips the dispatch; live ID
  prefixes are range- and duplicate-checked and accept ID 0;
- a real 400×300 target checks the viewer aspect and depth extent, resource handles survive, a
  suspended update records nothing, and a frozen demo pose keeps the ID set while native input
  moves the viewer matrix and rendered pixels;
- a controlled device-loss notification stops before any further cull, draw or submit;
- a real-asset frame with forest coverage versus a forced-zero frame that keeps the marker over
  white, independent viewer orbit keeping visibility, advancing demo time changing it, and a resize
  retaining buffers, texture and kernel;
- indirect descriptor rejection for missing `.Indirect`, misalignment, a short range and indexed
  geometry, plus fixed vec4-array host packing and a wrong-count host rejection;
- the WebGPU validation scope reports nothing and the host leak report is zero.

## Asset attribution

`forest.json` is the Google Poly forest model shared with the CPU frustum-culling sample; the
culling scene follows the OGL / ogpu examples. `forest.jpg` and the three WGSL files are staged
unchanged from the local ogpu reference.

## Differences from the browser example

- The browser InfoBar and its DOM styling are omitted.
- The browser submits the cull pass separately; the native path records reset, compute and render in
  one encoder and submits once.
- `orbiting` is native pointer input applied to the viewer's `OGPU.Orbit`; the demo camera and the
  cull uniforms never depend on it.
