# OGPU Sorted Transparency

Native port of the local ogpu [SortTransparency](../ts-reference/ogpu/examples/sorttransparency/)
sample. Fifty overlapping subdivided leaves share one plane, one shader, one leaf texture and one
tint. Every leaf sits in the renderer's transparent bucket: the queue sorts it far-to-near each
frame, depth writes are off, and straight source-alpha blending composites the overlapping quads.

## Build and run

```powershell
jaic -import_dir modules examples/ogpu-transparency/main.jai -exe .build/ogpu_transparency.exe
jaic -import_dir modules examples/ogpu-transparency/smoke.jai -exe .build/ogpu_transparency_smoke.exe
./.build/ogpu_transparency.exe --frames 30
./.build/ogpu_transparency_smoke.exe
```

- `--frames N` ends after `N` rendered frames. Escape or window close exits.
- Primary drag orbits, Shift + primary or middle drag pans, wheel dollies. Focus or capture loss
  clears the gesture.

## Source mapping

| Upstream | Jai |
| --- | --- |
| `SortTransparency.js` scene, shader, texture, tint, 50 meshes | `sort_transparency.jai` (`Sort_Transparency`, `init`, `add_leaf`, `update`) |
| Animation loop and resize | `main.jai`, `Sort_Transparency.handle_resize` |
| Orbit and pointer mapping | `OGPU.Orbit` and `input.jai` |
| `sorttransparency.wgsl` | staged byte-for-byte as `assets/ogpu/sorttransparency/sorttransparency.wgsl` |
| `leaf.jpg` | staged byte-for-byte as `assets/ogpu/sorttransparency/leaf.jpg` |

The plane is `OGPU.create_plane` with 10×10 subdivisions: 121 vertices, 600 `u16` indices,
position/normal/UV at locations 0/1/2. The shader displaces local Y by
`((u − 0.5)² + (v − 0.5)² − 0.25) × 0.5`. The sampler is linear in both directions with
clamp-to-edge.

The tint is the source `Color('#ffc219')` conversion `(1, 194/255, 25/255)` uploaded once into a
16-byte record. Every leaf shares the same named group (`uniforms`, `textureSampler`, `tMap`) and
the same transparent mesh state.

## Animation and sorting

- Leaves are sampled in source order with a seeded xorshift32: position X/Z in ±1.5, Y in ±3,
  rotation Y/Z in ±3.14, uniform scale `0.2 + r × 0.5`, fall speed `0.2 + r × 1.5`.
- Each update adds `0.05` to leaf Euler Y and Z, subtracts `0.02 × speed` from Y, and adds `6` when
  the new Y is strictly below `−3`. The root adds `0.015` to Euler Y, then Orbit advances, then the
  scene renders. The initial camera is `(0, 0, 7)`, 35° vertical FOV, near 0.1, far 100.
- Transparent meshes sort ascending by `render_order`, then by greater projected clip depth, with
  traversal order breaking ties. Opaque meshes draw before the transparent bucket; an opaque leaf
  in front therefore masks a transparent one behind it. One indexed draw per visible leaf preserves
  the sort.

A frame records one colour+depth pass, one submission and one present, plus one pipeline build on
the first frame. The per-draw batch carries the engine time slot, the camera block and the changed object matrices; unchanged leaves skip their object slot.

## Verification

`smoke.jai` uses the production scene plus compact controlled fixtures:

- staged asset hashes match upstream; the leaf decodes to 512×512; geometry counts, the plane
  primitive kind, the tint bytes, the shader's group/binding/visibility/record slots, 50 leaves and
  the shared geometry/shader/texture/group are checked;
- the seeded first sample and all initialization ranges match the source order; one exact update,
  a leaf crossing `−3`, the strict wrap threshold and the root increment are checked; framing the
  whole scene from `z = 14` prepares all 50 leaves and issues 50 indexed draws;
- transparent order is far-to-near, reverses with the camera, follows `render_order` precedence and
  keeps insertion order for equal depths; an opaque depth write masks a transparent leaf; reversed
  and forced-near-first composites match the analytical straight-alpha rule including
  `As² + Ad × (1 − As)` alpha;
- a controlled texture checks upload orientation, linear interpolation between texels, the
  `alpha < 0.01` cutout and the real-asset frame's white background;
- one pass/submit per offscreen frame, one pipeline miss on the first frame, stable shared handles
  and pipeline count on repeated frames and a size-only resize, zero host leaks after teardown, and
  missing shader/image failures clean up.

## Asset credit

`leaf.jpg` and `sorttransparency.wgsl` are staged from the local ogpu reference, whose
SortTransparency sample ports the OGL sort-transparency example.

## Differences from the browser example

- The native client exposes orbit/pan/wheel only; there is no UI panel.
- The source sets a `-0.3` Z roll before Orbit replaces the pose; the port matches the Orbit pose
  directly, as rendered upstream after its first update.
- `update` is driven by the native loop rather than `requestAnimationFrame`; the reference's
  per-frame increments, wrap rule and sort are unchanged.
