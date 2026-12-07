# Picking cabinet

A native reimplementation of the TypeGPU picking-cabinet example. Five filing cabinets render with a
location-1 `R32Uint` ID target. A click runs the reference pick compute shader, selects the hit
mesh's nearest logical node, and draws a white mask plus a fullscreen orange outline.

```powershell
jaic -import_dir modules examples/picking-cabinet/main.jai -exe .build/picking_cabinet.exe
.build/picking_cabinet.exe
```

Stage the WGSL assets from `examples/assets/picking-cabinet/` into
`.build/assets/picking-cabinet/` (the test runner does this). Asset lookup is
executable-relative, so the example also runs from another working directory.

## Reference

`ts-reference/picking-cabinet/` now holds the previously missing `scene-cabinet.ts` and
`orbit-camera.ts` from the upstream `webgpu-samples/src/picking` checkout, alongside
`main-cabinet.ts`, `shaders-cabinet.ts` and `shaders.ts`. The scene hierarchy, cube bytes and
colours follow those files. Camera motion uses the shared `Example_Support.Orbit_Camera` API.

## Controls

| Input | Action |
| --- | --- |
| Primary drag | Orbit using the shared camera's incremental pointer deltas |
| Shift + primary drag, or middle drag | Translate the camera target in the shared camera's screen plane |
| Wheel | Zoom |
| Left click (press and release within 1 client pixel) | Pick the frontmost mesh and select its nearest logical ancestor |
| `F` | Frame the selection with the reference's 1.5 diameter margin and 0.01 minimum radius |
| `Escape`, window close | Exit |

A click on the background or an out-of-range ID clears the selection. A primary drag does not queue
a pick. Capture/focus loss cancels click eligibility. `--frames N` runs a finite number of drawn
frames.

## Scene

`scene.jai` reproduces `createCabinetScene`: `root` → `cabinets` → `cabinet0` through `cabinet4`,
each cabinet with one body mesh and four drawers, and each drawer with a drawer mesh and a handle
mesh. That is 72 nodes, 45 drawable meshes and one shared 36-vertex, 16-byte cube buffer. Body IDs
are 1, 10, 19, 28 and 37; the last drawer and handle are IDs 44 and 45. Local matrices are
`T * Rx * Ry * Rz * S`, world matrices are parent × local, and all uploads stay column-major.

A body or drawer node is logical: a drawer/handle hit selects the drawer and both its meshes, and a
body hit selects the cabinet and all nine descendant meshes without touching a neighbouring cabinet.
Tints stay float RGBA. The body is opaque so the premultiplied-alpha window compositor cannot
show the desktop through it, and the handle keeps its `0.5` grey tint.

## Rendering

One frame uses one encoder, one render/compute submission and (windowed) one present:

1. Scene pass: drawable colour cleared to `(0.06, 0.06, 0.08, 1)`, ID target cleared to zero,
   `Depth24Plus` cleared to 1. Depth `Less`, writes on, back-face culling.
2. Optional pick compute: `pick.wgsl` loads the one ID texel through a `texture_2d<u32>` binding into
   a length-one `Scalar_Storage(u32)`, recorded with `dispatchToPass` into the open encoder.
3. Optional 4-byte copy from the result buffer into reusable `MapRead | CopyDst` staging.
4. Optional mask pass: selected meshes only, white `RGBA8Unorm`, scene depth loaded, `LessEqual`,
   depth writes off.
5. Optional edge pass: one fullscreen triangle reads the mask and writes `(1, 0.5, 0, 1)` outside it
   within a clamped two-pixel neighbourhood.

The window path acquires and presents through `tgpu.canvasDrawFrame`; the headless smoke renders the
same recorder into a copy-readable colour texture. The map is asynchronous (`AllowProcessEvents`); a
token and drawable generation reject stale results, and the render loop is dirty-driven (startup,
camera/selection changes, resize/recovery and queued picks) while still pumping native and map
events when idle.

## Verification

`smoke.jai` checks the source node names/parents and IDs, exact cube bytes, tints, selection lists
and bounds, the shared orbit camera and screen-plane target translation, one-pixel slop,
production five-cabinet picks at both ends of the row before and after orbit,
occlusion, edge shape, resize and ledger stability, the one-submit/one-map contract, missing-asset
partial cleanup and shutdown with an outstanding map.
