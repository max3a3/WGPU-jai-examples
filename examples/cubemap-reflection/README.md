# Cubemap Reflection

Native port of the local TypeGPU [cubemap-reflection example](../../ts-reference/cubemap-reflection/).
A GPU-subdivided icosphere reflects one of four six-face environments. Two pipelines share the same
camera, light, material and cubemap groups: a `.Front`-culled skybox drawn first, then a
`.Back`-culled sphere at each subdivision level.

## Build and run

```powershell
jaic -import_dir modules examples/cubemap-reflection/main.jai -exe .build/cubemap_reflection.exe
jaic -import_dir modules examples/cubemap-reflection/smoke.jai -exe .build/cubemap_reflection_smoke.exe
./.build/cubemap_reflection.exe --frames 30
./.build/cubemap_reflection.exe --env beach --subdivisions 4 --smooth --frames 10
./.build/cubemap_reflection_smoke.exe
```

Startup flags default to the upstream values: `city`, subdivision 2, flat normals, ambient
`0.1,0.1,0.1`, diffuse `0.3,0.3,0.3`, specular `0.8,0.8,0.8`, shininess 32 and reflectivity 0.7.

- `--frames N` ends after `N` drawn frames. Escape or window close exits.
- `--subdivisions 0..10` requests a level; the live device limits may clamp the effective level.
- `--smooth` selects vertex normals; the default is flat normals.
- `--env city|campsite|beach|chapel` chooses the initial environment.
- `--ambient`, `--diffuse`, `--specular`, `--shininess` and `--reflectivity` set the material.

Live keys: `1`..`4` switch environments, `[` / `]` change subdivisions, `N` toggles smooth/flat.
Primary drag orbits, Shift + primary or middle drag pans the target, wheel zooms.

## Source mapping

| Upstream | Jai |
| --- | --- |
| `index.ts` entry, frame loop and controls | `main.jai` (`main`, `run_window`, `parse_rgb`) |
| `scene.ts` resources, camera, resize, pipelines and frame | `scene.jai` |
| `cubemap.ts` skybox vertices, faces and loader | `cubemap.jai` |
| `dataTypes.ts` host records, uniform schemas and vertex layout | `dataTypes.jai` |
| `icosphere.ts` seeds, faces, cache and subdivision kernel | `icosphere.jai` |
| `helpers.ts` midpoint, normal and packing code | `helpers.jai` |
| `index.html` controls and credits | this file |
| Orbit camera and pointer handling | `Example_Support.Orbit_Camera` and `input.jai` |

The four render stages (`SKYBOX_VERTEX_WGSL`, `SKYBOX_FRAGMENT_WGSL`, `SPHERE_VERTEX_WGSL`,
`SPHERE_FRAGMENT_WGSL`) live beside the pipelines in `scene.jai`; the subdivision kernel
(`SUBDIVIDE_WGSL`) and its shader helpers (`HELPER_WGSL`) are in `icosphere.jai` and `helpers.jai`.

## Environments and uploads

Each set is six 2048×2048 JPEGs in layer order `posx, negx, posy, negy, posz, negz`. Faces decode
one at a time, convert to tightly packed RGBA8, and upload top row first with no flip through
`writeTextureLayer` into layer `0..5` of one six-layer `.RGBA8Unorm` texture. Only one face's
converted pixels live on the host at a time. A replacement builds the new texture, cube view and
groups first, publishes them to both draw states, then releases the old set; a failed load leaves
the active environment untouched. An unchanged set issues no uploads.

The live keys use the incremental path: the latest request is kept, the active set keeps drawing,
and at most one face is decoded per drawn frame. A newer request cancels and releases the
superseded candidate before starting its own. Startup still loads the initial set synchronously.

## Icosphere ABI

Each GPU vertex is four `u32` words (16 bytes): half-float xy/zw pairs of position at bytes 0 and 4,
then the normal pairs at bytes 8 and 12. The compute kernel packs with `pack2x16float`; the sphere
pipeline binds the same buffer as a vertex stream with two `.Float16x4` attributes at offsets 0 and
8. Levels are cached by (effective level, smooth flag), reused from the nearest cached predecessor,
and batched into one submission with `prepareComputeDispatch` / `dispatchMany`. The requested level
is validated in `0..10`, then clamped to what the device's `maxBufferSize` and
`maxStorageBufferBindingSize` allow.

## Verification

`smoke.jai` shares the production loaders, generator and scene. It checks:

- the 36 skybox vertices and 32-byte layout; half-float packing and the 16-byte record stride;
- level 0/1/2 flat and smooth geometry against an independently computed CPU reference, with
  half-float quantization between levels, counts of 60, 240 and 960, winding, radii and normals;
- a cached level causes no compute dispatch, a failed subdivision change keeps the live mesh, and
  the device-limit arithmetic clamps large requests without allocating them;
- the camera/light/material record sizes and offsets against the reference schemas;
- all six cube faces through the production skybox pipeline at ±X, ±Y and ±Z, and asymmetric +Z
  quadrant markers for face orientation and row direction;
- the default 2D-array view, a BGRA view, a released view, an out-of-range layer and a short upload
  are rejected, and the single-layer `writeTexture` keeps its single-layer contract;
- reflectivity 1 and 0 pixel probes, an unchanged skybox across material writes, a changed
  background on orbit, a real `beach` switch uploading six faces into both shared draw states, and
  a missing face leaving the active set drawable;
- failed first-face and late-face loads release their texture, default view and group before the
  root closes, and an injected corrupt face through the live path leaves the active set drawable;
- coalesced environment requests keep only the latest, a superseded candidate is released, and a
  completed incremental switch shares its group with both draws and uploads six faces;
- a small inactive-cache budget evicts the largest levels on a cached reselect without dispatching
  or evicting the active buffer;
- an aspect change writes the camera once and an identical frame writes nothing; a resize and an
  idle frame rebuild no pipelines, groups, geometry or uploads;
- the WebGPU validation scope reports nothing and the leak report is zero.

## Credits

Uses textures by Emil "Humus" Persson under CC BY 4.0, modified from the originals.

## Differences from the browser example

- The browser controls panel is replaced by startup flags and compact live keys.
- The source's TypeGPU `createMutable`/dispatch path is mirrored with the local TypeGPU and WebGPU
  wrappers, but the shipping shader text is inline WGSL instead of the fluent TypeGPU render API.
- Assets are staged into `.build/assets/` so the executable resolves them relative to itself.
