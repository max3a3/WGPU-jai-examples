# Cubes — depth testing, MSAA and textures

The port of `ts-reference/cubes.ts` from `plan/14-cubes-example.md`, brought closer to the upstream
setup order by `plan/16-cubes-upstream-parity.md`, drawn from index buffers by
`plan/17-index-buffer.md`, moved onto `Mat4`/`Vector3` by `plan/18-modifying-wgpu-matrix.md` and
drawn from a per-instance stream by `plan/19-cubes-vertex-instancing.md`. Two cubes sit above a
ground plane, a camera orbits the origin, and every frame is drawn with 4x MSAA and a
`depth24plus` depth buffer.

The windowed entry point uses [Example_Support](../../modules/Example_Support/module.jai)
for native window and device setup. The frame loop and scene updates are in the example.

## Layout

| File | Contents |
| --- | --- |
| `cubes.jai` | Shared setup in `cubes.ts` order: data structures, scene setup, geometry (`cube_positions`/`create_cube_indices`/`create_cube`/`create_face`/`create_plane`), transforms, buffers and shared bind groups, textures, pipeline, frame drawing, controls |
| `main.jai` | Window, surface, frame loop, mouse and wheel input, resize and format-change recovery |
| `smoke.jai` | Offscreen checks: draw-order independence, depth occlusion, instance records in isolation, rotation uploads, resolve and projected centres |
| `smoke_support.jai` | Smoke targets, readback and pixel helpers |

`main.jai` and `smoke.jai` each load `cubes.jai` and build as separate executables.

## Build and run

From the repository root:

```sh
jaic -check -import_dir modules examples/cubes/main.jai
jaic -check -import_dir modules examples/cubes/smoke.jai
jaic -check -no_dce -import_dir modules examples/cubes/main.jai
jaic -check -no_dce -import_dir modules examples/cubes/smoke.jai

jaic -import_dir modules examples/cubes/main.jai  -exe .build/cubes.exe
jaic -import_dir modules examples/cubes/smoke.jai -exe .build/cubes_smoke.exe

./.build/cubes.exe                  # left drag orbits, Shift + left or middle drag translates camera, right drag rotates, wheel zooms
./.build/cubes.exe --frames 120     # draw 120 frames and exit
./.build/cubes.exe --frames 120 --trace  # debug build: print the root disposal trace
./.build/cubes_smoke.exe            # offscreen checks, no window
./.build/cubes_smoke.exe --png .build/cubes.png
```

`cubes_smoke.exe` runs 52 checks (53 with `--png`) and exits 0 or 1:

- Buffers and groups, targets, then the pipeline and draw states are created inside a WebGPU
  validation scope. The generated WGSL declarations, the camera-only layout and group, the mesh and
  instance streams, depth state and the 4-sample target are all checked there.
- The corner is the clear colour.
- Overlap pixels — fully covered by the plane alone and by cube 1 alone — are non-empty.
- Draw order A (`cube 1, cube 2, plane`) and order B (`plane, cube 2, cube 1`) give identical
  overlap pixels, and both equal cube 1's colour.
- Some silhouette pixels are MSAA blends, neither an object colour nor the clear colour.
- The CPU projection of each cube's centre lands on that cube's colour.
- Each instance record draws in isolation: `[0]` is cube 1, `[1]` is cube 2 (the other cube's
  centre stays clear) and `[2]` is the plane.
- A deterministic right-drag rotation is uploaded through the instance buffer: the frame changes,
  and restoring the identity rotations reproduces the original frame exactly.
- The same checks run again at 320 × 200 after recreating the targets; the root ledger count is
  unchanged across recreation, rotation uploads and rendering.
- The colour pipeline is rebuilt for BGRA8Unorm through the same typed shared layout. Every scene
  resource is reused, both draw states are rebound, and replacing the pipeline keeps the ledger
  balanced.
- Negative control: a second pipeline without depth state, drawing the plane last, paints the
  overlap pixels plane-coloured. Removing depth from the main pipeline makes the order and colour
  checks fail.

## Upstream parity

- Geometry is indexed, as in the upstream index-buffer sample. `cube_positions` lists four corners
  per face in the upstream `CUBE_FACES` order and winding (24 emitted vertices, with positions
  repeated between faces), `create_cube_indices` gives each face its
  `base, base + 1, base + 2, base, base + 2, base + 3` triangles, and both cubes share one index
  buffer. Colours are assigned per emitted vertex, so repeated corner positions keep their own
  random colours. `tests/cubes_camera.jai` checks the faces, the index pattern and the eight unique
  corner positions. `create_face` and `create_plane` keep the six explicit positions and the
  per-emitted-vertex colour rule; the plane is still drawn as six vertices, exercising both draw
  paths.
- `Cube_Instance` packs each object's model matrix as four `[4] float32` columns taken from
  `Mat4.values` (translation in `model_col3`) plus a tint: 80 bytes, five `Float32x4` attributes,
  fetched with `.Instance` step mode. The vertex shader rebuilds `mat4x4f` from the columns and
  multiplies the mesh colour by the tint.
- The tint is required by the shared mesh. `ts-reference/cubes.ts` builds two independent cube
  buffers, each with its own `createCube()` random colours, while the supplied instanced sample
  carries a per-instance `CUBE_INSTANCE.color`. This port keeps one coloured mesh, so without a
  per-instance colour term both cubes would render with the same pattern and the smoke's colour,
  projected-centre and isolation checks could not tell the objects apart. `tint` is that
  per-instance colour, multiplied by the mesh colour; the name also avoids a duplicate `color`
  input in the generated `VertexInput`. The plane keeps its seeded colours with a neutral tint.
  Dropping it would mean following the instanced sample exactly (a position-only mesh with
  per-instance colour), which loses the checked-in reference's per-vertex random colours.
- One shared 24-vertex cube mesh, one six-vertex plane mesh, one 36-index buffer and one
  three-record instance buffer are created in scene object order (cube 1, cube 2, plane). One
  camera record, one camera-only layout and one group serve both objects.
- The drag delta is computed once per drag, applied to both cube rotations, and the whole
  three-record instance array is uploaded through the vertex buffer.
- The camera caches its projection at initialization and recomputes it only when the drawable aspect
  changes; orbit, zoom and drag reuse it.
- `draw_cubes` coalesces adjacent cube records `[0, 1]` into one `frameDrawIndexed` with
  `instance_count = 2`, then draws the plane with `frameDraw` and `first_instance = 2`. Any other
  order emits one-instance cube draws with `first_instance` naming the record. The window's
  `[0, 1, 2]` order is therefore two passes, submitted once with `drawMany` so the frame acquires
  and presents once.

## Conventions and deviations

- Every matrix is `Mat4` (column-major, the WGSL `mat4x4f` layout, uploaded with no transpose) and
  every 3D vector is Math's `Vector3`. `cubes.jai` imports `WGPU_Matrix` unaliased, so the port's
  names (`lookAt`, `perspective`, `multiply`, `translation`, `scaling`, `IDENTITY`) and its
  `Mat4 * Mat4` / `Mat4 * Vector4` operators are used directly; there are no conversion helpers
  between matrix layouts. `tests/wgpu_matrix.jai` covers the port and `tests/cubes_camera.jai` the
  camera and geometry.
- The TypeScript example forces a square canvas. This port uses the real drawable aspect and
  rewrites only the cached projection when the size changes.
- The smoke test uses white geometry with flat red, green and blue instance tints. The window uses one seeded random colour pattern on the shared cube mesh with distinct warm/cool tints, and the plane keeps its seeded colours with a neutral tint.
- The wheel zooms by `-wheel_delta * 0.05` (Jai's wheel delta is ±120 per notch) with a minimum
  radius of 1.
- Touch input, the help overlay, the context-menu handler and the cleanup export are not ported.

## Module features exercised

- `Texture` / `Texture_View`, `RenderPipelineOptions.depth_stencil` / `.multisample_count` and the
  `Bound_Render_Pipeline` state fields.
- `Uniform_Record` schemas with `mat4x4f` members, explicit offsets and 16-byte alignment;
  record-typed `Typed_Uniform` creation and writes, with `Mat4` as the host field type.
- `Shared_Bind_Group_Layout` with named typed bindings: one native layout, one camera group,
  generated WGSL structs and bindings, type and foreign-root rejection.
- `Color_Attachment.resolve_view` / `.resolve_context`, `Depth_Attachment`, `Frame_Draw` /
  `drawMany`, and the `vertexLayout`/`attribs`/`inputs` path with `bindVertexBuffers`: a host mesh
  stream at `.Vertex` and a host instance stream at `.Instance` in one pipeline.
- `createIndexBuffer` with format inference (`u16` → `.Uint16`), `withIndexBuffer` and
  `frameDrawIndexed` with `instance_count` and `first_instance`; one shared index buffer serves
  both cubes.
