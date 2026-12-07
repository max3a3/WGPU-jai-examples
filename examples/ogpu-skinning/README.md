# OGPU JSON Skinning

The native port of [Skinning.js](../../ts-reference/ogpu/examples/skinning/Skinning.js). The Snout
rig and its 11-frame clip are decoded with Jacket's `Extensions/Json`; a compute pass writes skinned
position and normal storage, the character's vertex shader reads that storage, and a transparent
baked shadow plane darkens the white floor.

`skin.wgsl`, `skinnedmesh.wgsl` and `shadow.wgsl` are byte-for-byte upstream. OGPU appends its
staged engine block to the two render shaders; the compute source is compiled as a stand-alone
module.

Model by [Carlos Quintero and Zach Baharov](https://artella.lpages.co/artella-lily-snout-giveaway/),
as credited by the upstream example. The JPEGs, rig and clip are redistributed from the checked-in
`ts-reference/ogpu/assets/skinning/` copies.

## Build and run

Run these PowerShell commands from the repository root:

```powershell
Copy-Item -LiteralPath examples/assets -Destination .build -Recurse -Force
jaic -import_dir modules examples/ogpu-skinning/main.jai -exe .build/ogpu_skinning.exe
jaic -import_dir modules examples/ogpu-skinning/smoke.jai -exe .build/ogpu_skinning_smoke.exe
./.build/ogpu_skinning.exe --frames 30
./.build/ogpu_skinning_smoke.exe
```

Omit `--frames` for an interactive run; Escape or window close exits. Assets resolve from the
working directory or beside the executable through `Extensions/Assets`.

## Client mapping and ownership

`main.jai` owns the window/device/queue, polls once per frame, consumes the ordered pointer batch,
refreshes the physical drawable, supplies the Example_Support clock and counts drawn frames.
`skinning.jai` keeps the upstream procedure order:

| Upstream | Jai operation order |
| --- | --- |
| `init()` | Renderer and white clear; 35° camera with a 300 far plane at `(6, 2, 6)`; Orbit at the origin; decode rig and clip; `Skin`; `Animation` at 1 fps registered on the skin; bind-pose geometry; two textures and one sampler; character and floor shaders; meshes and groups; character scale 0.01 and y −1; 7×7 plane at y −1 |
| `update()` | Advance `elapsed` by `delta × fps × 10`; the pre-render callback applies the pose and records the skinning compute; one scene pass draws the character then the transparent floor; Orbit updates after a drawn frame |
| `handleResize()` | Current physical width/height; aspect and projection only when the extent changes; matching depth attachment |

`Skinning` must stay at a stable address: camera/Orbit, meshes, the skin's nodes and buffers, the
animation, and the borrowed texture views all point at its members.

`ogpu.Renderer` stays the frame owner. `renderer_render_scene`/`renderer_frame` take a
`Pre_Render_Callback` that runs after scene preparation and before the render pass. The example
skins there, so the compute and the two draws share one submission. `skin_update` records at most
one pose per skin and leaves it dirty until the client calls `skin_commit` after a drawn frame; a
skipped acquire, a discarded encoder or a failed submit can be retried, and `skin_abandon_recording`
drops an unsubmitted recording without clearing the pose. `skin_commit` without a recording is a
no-op, so an unchanged frame cannot skip a pending deformation. `skin_update` without an encoder
submits a standalone pass for parity with upstream callers. An unchanged pose skips the palette
upload and the dispatch but still draws. A failed palette upload keeps the last queued palette and
lets the identical pose retry instead of comparing equal to a half-updated mirror.

## Controls and native differences

- Primary drag orbits; Shift + primary or middle drag pans; wheel dollies. A touch or pen contact
  rotates. Focus/capture loss clears the drag, and the gesture belongs to the button that started
  it. Pointer and client extents share units; projection and attachments use physical pixels.
- Ordered Windows pointer events, capture, release and focus loss come from `Example_Support`.
  Multi-contact pinch/pan is not implemented.
- The upstream DOM credit overlay is replaced by the README attribution above.
- The JSON skinning path is the only upstream feature ported here. `load-assets.jai` maps the flat
  Snout schema (all-root bones, derived inverses); the reusable `Skin` also supports optional
  skeleton ancestors and authored inverse-bind arrays. The adjacent glTF demo, PBR and dynamic
  shadow maps are separate work; the floor samples a JPEG and blends its green channel as a baked
  shadow over the background.
- The character sets `frustum_culled = false`, unlike upstream's default bind-pose bounds, because
  the CPU bounds do not follow the deformed output. Transparent UI ordering and custom blend states
  remain separate library work; this example uses the shared straight-alpha transparent bucket.

## Verification

The smoke shares the production loader, skin, animation and frame recorder and checks:

- the rig decodes to 126,900 position/normal floats, 84,600 UV floats, 169,200 index and weight
  entries, 70 root bones and 210/280/210 bind-pose floats; the clip has 11 frames of the same shape;
- a parented fixture with an ancestor and authored inverse binds keeps its matrices unchanged when
  the skin root is parented under a scaled, translated transform; a second fixture covers clip
  wrapping (including the last → first seam), non-looping clamping, paused fps, the lower elapsed
  clamp, invalid state and zero blend weight, two-clip weighting, label getter/replacement, and
  rejects a frame whose arrays do not match its transforms;
- a failed init (a valid target followed by null, or a malformed frame) leaves an empty object,
  live Animation/Skin re-init is refused without damage, and both can be initialized again after
  teardown;
- short arrays, an out-of-range bone index and a parent cycle fail validation before allocations;
- the character shader binds two vertex read-only storages at 0–1 and a fragment sampler/texture at
  2–3; the floor shader binds sampler/texture at 0–1; the skin kernel has seven compute-visible
  bindings at 0, 1, 2, 3, 5, 6 and 7 with the expected access modes and byte ranges;
- Snout bone positions and scales match the JS animation math at frames 0, a half frame, frame 10
  and the 10 → 0 seam; bone quaternions, palette entries and deformed vertices read back from the
  GPU match values generated independently from the JS Animation/matrix math at frames 0 and 0.5;
- the parented fixture's clip seam (distinct first and last frames, nonuniform bone scale) matches
  reference palette entries and deformed positions/normals through the production GPU path;
- a GPU readback of production skinned positions and normals also matches an in-app
  weighted-sum/cofactor oracle at the first and last vertices and an interior one;
- the first frame dispatches once, an unchanged pose does not, a recorded-but-unsubmitted pass keeps
  the pose dirty and refuses a second pose until it is abandoned, a commit without a dispatch is a
  no-op, and each pose change recomputes once;
- a forced palette-upload failure leaves the CPU mirror and the last queued palette intact, and the
  identical pose uploads and dispatches on retry;
- one frame draws exactly one non-indexed character and one indexed floor in one pass; probes find
  the white background, textured character pixels, a darkened shadow region and character occlusion
  at the centre; two poses render differently;
- suspended frames draw and skin nothing; resizing replaces the depth attachment but keeps the
  colour/shadow views, sampler and palette buffer; a null target and a failed callback discard the
  frame without submit; missing assets fail setup and tear down safely.

The reference values for the animation, palette and deformed vertices are generated outside Jai from
the JS `Animation`/matrix math and baked into the smoke, so a palette bug shared with the in-app
oracle cannot pass. Browser/Jai image parity against a checked-in capture is still pending; the
staged shader files are compared byte-for-byte in the gate run with `cmp`.

## Resource and API differences

- The JS client allocates its geometry/instance buffers through OGPU; the native client creates a
  non-indexed bind-pose geometry over the decoded arrays and borrows the skin's output storage.
  `Geometry` gains an optional index slice and the renderer derives `Draw`/`DrawIndexed`.
- `Skin` owns its transform nodes, storage buffers, layout and kernel; decoded rig arrays are
  borrowed only during initialization, and the decoded clip arrays stay alive for the animations.
- TypeGPU reflection gains opt-in runtime `array<u32>`/`array<mat4x4f>` storage and the narrow
  `texture_2d<f32>`/`sampler` pair; the default stays uniform-only.
- The render queue draws transparent meshes after opaque ones, far-to-near, with straight
  source-alpha blending; the pipeline registry keys include the transparent flag.

See [the delivery session](../../sessions/session-ogpu-skinning.md) for the gate results.
