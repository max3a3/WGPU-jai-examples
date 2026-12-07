# Separable image blur

A port of `ts-reference/blur-pass.ts` from `plan/28-blur-pass-example.md`. The checked-in 1024 × 1024
`plums.jpg` is decoded to RGBA8, uploaded once, blurred horizontally and vertically on the GPU, and
presented with a full-screen triangle. The default is one iteration with a filter width of 12; the
letterbox colour is opaque `(0.05, 0.05, 0.05)`.

## Layout

| File | Contents |
| --- | --- |
| `blur.jai` | Image loading, uniform records, textures, typed groups, compute/presentation pipelines, dispatch order and aspect update |
| `shaders.jai` | Static tiled compute WGSL plus full-screen triangle vertex/fragment stages |
| `oracle.jai` | CPU clamped box blur, RGBA8 per-pass quantization and deterministic fixtures |
| `main.jai` | Native window, initial blur, cached repaint, resize and presentation-only format recovery |
| `smoke.jai` | Device/root setup, leak report and fixture orchestration |
| `smoke_support.jai` | Offscreen targets, readback, presentation and pixel helpers |
| `smoke_checks.jai` | CPU/GPU numeric comparisons, upload checks, real JPEG presentation and rebuild checks |
| `smoke_rejections.jai` | Intentional filter, usage, sampler, alias, layout, limit and lifetime rejections |

`main.jai` and `smoke.jai` each load `blur.jai`, which loads the shaders and CPU oracle.

## Asset staging and compatibility

The canonical asset is `examples/assets/blur/plums.jpg`. Stage it beside the executables:

```sh
mkdir -p .build/assets/blur
cp examples/assets/blur/plums.jpg .build/assets/blur/plums.jpg
```

`load_asset("assets/blur/plums.jpg")` tries the working directory and then the executable directory.
`decode_image_as(..., .RGBA8)` returns owning pixels; both encoded bytes and decoded pixels are freed
on every exit path. Missing, empty, malformed or wrongly sized assets fail startup clearly.

The original JPEG was valid but used an entropy encoding rejected by the installed Jai decoder
(`bad JPEG entropy alignment padding`). It was re-encoded as a baseline JPEG that `decode_image_as`
accepts, without changing its 1024 × 1024 dimensions or visual content. The session records the
original/new SHA-256 values and the measured re-encode difference. The TypeScript comparison uses
this same normalized asset.

## Build and run

```sh
jaic -check      -import_dir modules examples/blur-pass/main.jai
jaic -check      -import_dir modules examples/blur-pass/smoke.jai
jaic -check -no_dce -import_dir modules examples/blur-pass/main.jai
jaic -check -no_dce -import_dir modules examples/blur-pass/smoke.jai

jaic -import_dir modules examples/blur-pass/main.jai  -exe .build/blur_pass.exe
jaic -import_dir modules examples/blur-pass/smoke.jai -exe .build/blur_pass_smoke.exe

./.build/blur_pass.exe --frames 30
./.build/blur_pass_smoke.exe
./.build/blur_pass_smoke.exe --png .build/blur-pass.png
```

Run from the repository root after staging to exercise executable-relative asset lookup. Escape or
closing the window quits. `--frames N` performs a bounded run; omitting it runs until quit.

## Pass order and tiling

The source uses `.TextureBinding | .CopyDst`. The two ping-pong textures use
`.TextureBinding | .StorageBinding`; smoke adds `.CopySrc` only for readback.

The client declares one three-binding I/O layout (`flip`, `inTexture`, `outTexture`) and one group
per pass, built from a `Blur_IO_Resources` record. `flip` is a direct scalar `u32` uniform, not a
wrapped 16-byte record. The settings and the filtering sampler are captured by the compute
pipeline's generated group 1; the source names them and the resource record supplies them:

1. source → A, horizontal (`flip = 0`);
2. A → B, vertical (`flip = 1`);
3. B → A, horizontal, used only for additional iterations, followed again by A → B.

The uniforms are a compact two-field settings block (`filterDim: s32`, `blockDim: u32`, 8 bytes),
two 4-byte flip uniforms and a 4-byte aspect float. The initial uploads total 20 bytes; a resize
writes only the 4-byte aspect and unchanged frames write nothing. Two flip buffers are kept because
both passes of a batch must not observe one overwritten value.

The final output is always B. Each 32-thread workgroup loads four columns by four rows into
`array<array<vec3f, 128>, 4>` and every invocation reaches the barrier. For width `F`,
`left = (F - 1) / 2`, `right = F - 1 - left`, and `block = 128 - left - right`. Width 12 therefore
uses 5/6 taps and 117 centre columns. The store accepts only
`left <= center && center < 128 - right`, fixing the reference's extra out-of-bounds centre, and it
checks both lower and upper image bounds.

Horizontal dispatch is `ceil(width / block), ceil(height / 4), 1`; vertical dispatch is
`ceil(height / block), ceil(width / 4), 1`. This preserves the square reference behavior and makes
rectangular images correct. RGB taps have equal weights and every pass writes alpha 1.

## Presentation and resize

The full-screen triangle uses the reference positions and top-to-bottom UVs. The fragment captures
the aspect scalar, texture B's default view and the filtering sampler into its own generated group
0, so the client declares no presentation layout or group. It contains the image using canvas
aspect divided by image aspect, samples clamped UVs before the divergent outside test, and selects
the opaque bar colour. A square 1024 × 1024 offscreen presentation is
compared byte-for-byte with B, which also proves orientation.

The native loop computes once before the first draw. Canvas resize only rewrites the presentation
aspect and repaints; source extent, filter and pass count do not change. Suspended surfaces are
skipped. A surface-format change releases and recreates only the presentation pipeline (with its
generated capture group) and draw state, preserving the image, blur textures, sampler, uniforms,
I/O groups and compute pipeline.

## Verification

The smoke covers:

- a 1 × 5 tightly packed upload with 4-byte rows, exact readback and short/long/wrong-usage,
  wrong-format, multisampled, layered and released-texture rejection;
- CPU/GPU comparisons for directional impulses, constant colour, widths 1, 12 and 128, a 260 × 9
  image crossing the 117-column seam and four-row boundary, partial edge tiles and two iterations;
- the real JPEG at 1024 × 1024, 320 × 200 and 200 × 320, including byte-exact square orientation,
  dark wide/tall bars and repeated repaint;
- wrong sampler kinds and texture usage, filter bounds, same-texture sampled/storage aliasing through
  both the same and different views, wrong-layout groups, over-limit workgroups and released
  settings/sampler/group/view/pipeline dispatch rejection;
- BGRA8Unorm presentation rebuild and restoration with resource reuse and a stable root ledger.

All expected rejection diagnostics are intentional. The smoke passes 77 checks (78 with `--png`)
and 73 in the release profile, where the four ledger-count checks are compiled out; debug and
release both report zero leaked allocations. `tools/run_tests.ps1` runs normal/`-no_dce`, Jacket,
module-layout, windowed and release gates.
