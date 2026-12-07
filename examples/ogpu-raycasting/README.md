# OGPU Raycasting

Native port of [Raycasting.js](../../ts-reference/ogpu/examples/raycasting/Raycasting.js): a quad,
sphere and cube in one opaque scene pass, with every mesh whose CPU bounding volume the mouse ray
enters highlighted through its own four-byte `uHit` uniform.

## Build and run

```powershell
Copy-Item -LiteralPath examples/assets -Destination .build -Recurse -Force
jaic -import_dir modules examples/ogpu-raycasting/main.jai -exe .build/ogpu_raycasting.exe
jaic -import_dir modules examples/ogpu-raycasting/smoke.jai -exe .build/ogpu_raycasting_smoke.exe
./.build/ogpu_raycasting.exe --frames 30
./.build/ogpu_raycasting_smoke.exe
```

Omit `--frames` for interactive use; Escape or window close exits. `assets/ogpu/raycasting/raycast.wgsl`
is staged with the whole asset tree and loaded by the executable-relative loader; OGPU appends its
engine block.

## Scene and bindings

| Object | Geometry | Position | Scale | Bounds query |
| --- | --- | --- | --- | --- |
| quad | `create_quad`, 2×2 XY at z = 0 | (0, 1.3, 0) | 0.5 | AABB (flat, zero thickness) |
| sphere | `create_sphere`, radius 1, 24×12 | origin | 0.5 | `raycast_as_sphere = true` |
| cube | `create_box`, size 1 | (0, −1.3, 0) | 1 | AABB |

One shared shader and one root `Transform`; opaque triangle lists, culling disabled, depth writes
and `.Less` with `Depth24Plus`. Camera is 45°, at `(2, 1, 5)`, near 0.1, far 100; Orbit targets the
origin. Clear is opaque white.

Each mesh owns a 4-byte `Uniform_Buffer` and a group-0 binding `{ uniforms }`. The shader reflects
`struct Uniforms { uHit: f32 }` at group 0 binding 0 with a four-byte span. Camera/object data comes
from the engine groups. UV stays at location 2 even though the shader does not read it.

## CPU bounds query

`OGPU.intersect_bounds(ray, meshes, *hits, max_distance = 0)` fills caller-owned `Bounds_Hit`
storage with every mesh whose bounds the ray enters, nearest first, preserving input order for
ties. Each hit carries the mesh, local point, world point and world distance. The mesh world
matrices must be current. Every exit clears `out`, so a failed query (invalid ray or cutoff) and a
miss both leave it empty; the boolean distinguishes them.

- Dead or null meshes, missing or infinite bounds, instance-stream geometry and singular world
  transforms are skipped.
- The ray is transformed into local space for intersection, but the cutoff and the reported distance
  are the same world-space measurement. Scaling the input direction does not change the result;
  equality is inclusive and zero means unlimited. Rotated/nonuniform/mirrored scales keep the same
  cutoff because the world distance is measured after transforming the hit point back.
- An origin inside the chosen bounds returns distance zero. Spheres use the nearest nonnegative
  entry from the perpendicular residual, so a distant sphere does not lose its offset to f32
  cancellation; AABBs use inclusive slabs with an exact-zero parallel-axis rule, which handles the
  zero-thickness quad and near-parallel crossings. Only non-invertible transforms are rejected, so
  very small uniform scales still hit. Non-finite results are skipped.
- `geometry.raycast_as_sphere` selects the sphere; frustum culling is unchanged.

## Hover and frame flow

- Primary drag orbits, Shift + primary or middle pans, wheel dollies. Hover updates on every move,
  with or without a button. Capture/focus loss is a hover miss. The right button never captures.
- Client cursor coordinates map against the **client** extent (`2x/w − 1`, `1 − 2y/h`); projection
  and depth use the physical drawable. Offscreen `update(client, target)` uses target pixels. An
  actual client-extent change remaps a retained sample; unusable dimensions invalidate the cursor.
- Identical move samples are coalesced into one query. Passive exit (the window-relative pointer
  leaves the client with no capture) and focus loss are hover misses, and re-entry re-arms picking.
- The query runs in the renderer's pre-render callback, after scene preparation, so it sees the
  same camera matrices as the draw. Orbit advances before the frame, matching the reference.
- Only changed flags are uploaded (four bytes each); a repeated unchanged result writes nothing.
  A failed write fails the frame and leaves the sample pending for retry. A resize marks a retained
  sample dirty so its NDC mapping is re-evaluated; a missing sample leaves every uniform clear.
- Three indexed draws share one pass, one submission and one present in a window frame; the hover
  path creates no compute pass, readback, buffer, group or shader.

## Verification

The smoke shares the production client and checks:

- the quad's 4 vertices/6 indices/flat bounds, the sphere's 25×13 stream, cube counts, the
  `raycast_as_sphere` flags, the reflected `uniforms` binding/record and vertex formats, and stable
  group/uniform ownership;
- one hit per object, a miss that clears a prefilled output, equal-distance ties in input order, the
  quad's perpendicular/edge/parallel/inside cases, sphere tangent and AABB-corner miss, cube- and
  sphere-origin zero distances, cutoffs just below and exactly at a hit with the ray direction
  scaled by 1, 2 and 0.5, a mirrored/rotated parented box, a 1e-5 cube, a near-parallel quad
  crossing, a distant offset sphere, an invalid ray that clears the output, and singular or
  boundless meshes being skipped;
- the unfiltered reflected `uniforms` record (uHit/f32 at 0, fragment-only, group 0 binding 0) and a
  renamed-field shader variant rejected;
- NDC centre/corner/extent mapping, hover while dragging, middle and Shift + primary panning, wheel
  dolly, an unrelated right release, capture-loss miss, identical-sample coalescing, leave then
  re-entry, client-extent remapping and invalid dimensions, resize re-evaluation and a missing
  sample writing nothing;
- three prepared draws in one offscreen pass/submit with no present, white background and cyan
  silhouettes, the quad, sphere and cube transitioning to magenta and back, two writes for a
  one-object transition, zero writes on a repeated result, both overlap flags for a downward ray,
  all three flags changing through the actual callback for an overlapping centre ray, and a failed
  write retried successfully;
- a size-only resize preserves geometry, shader, group and uniform handles.

The staged shader is compared byte-for-byte with the local reference in the gate run. The upstream
triangle/UV `intersectMeshes` path and orthographic rays are outside this example's API surface; no
browser/Jai pixel comparison is claimed.

See [the delivery session](../../sessions/session-ogpu-raycasting.md) for gate results.
