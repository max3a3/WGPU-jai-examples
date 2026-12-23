# UI example

A filled red circle on a dark background, with a MicroUI-Jai window titled **Color**
holding **Red** and **Green** buttons plus an RGBA slider row. Clicking a button (or
pressing `R`/`G`) resets the sliders to that preset; dragging the sliders fine-tunes
the circle color directly. The choice persists until changed. The circle stays round
at any window size. Escape or closing the window quits.

## Browser build

The same Jai controls drive a Tweakpane panel in the browser. WebGPU draws
the circle. Click the swatch to edit color and opacity or enter `#RRGGBBAA`.
With Jacket 0.47.0, LLD, Node.js and npm available, run

```sh
./wasm-project/ui-example/build.sh
python3 -m http.server -d wasm-project/ui-example/target/out/web/debug
```

Open `http://localhost:8000` in a browser with WebGPU and WebAssembly JSPI.
With canvas focus, R and G select presets, W reopens the panel and Escape exits.

## Native build and run

```powershell
jaic -import_dir modules examples/ui-example/main.jai -exe .build/ui-example.exe
& .build/ui-example.exe --frames 30
```

The shaders are external assets staged to `.build/assets/ui-example/ui-example.wgsl`
(circle) and `.build/assets/microui/ui.wgsl` (the shared UI renderer) by the asset
staging step (`jaic build_all.jai`, or copy `examples/assets` beside the executable);
the loaders also try the working directory first.

The headless checks drive the real MicroUI button/input path offscreen and read pixels
back:

```powershell
jaic -import_dir modules examples/ui-example/smoke.jai -exe .build/ui_example_smoke.exe
& .build/ui_example_smoke.exe
```

## What it shows

- The circle pipeline is reflected from its WGSL asset with
  `tgpu.reflectWGSLFiles` + `tgpu.createReflectedRenderPipeline`: `circle_vs`/`circle_fs`
  (fullscreen triangle; the fragment discards outside a radius of one quarter of the
  shorter drawable side, measured in pixels). The reflection is kept so a
  surface-format rebuild recreates the pipeline and bind groups from the same
  snapshot. The UI overlay comes from the shared `Microui_WGPU` module (see
  [`modules/Microui_WGPU/README.md`](../../modules/Microui_WGPU/README.md)): embedded
  Noto Sans, a coverage glyph atlas, and one straight-alpha-blended pass.
- The circle color/size live in a reflected `circle` uniform prepared with
  `tgpu.createUniform`/`tgpu.createBindGroups`/`tgpu.withBindGroups`, written only when
  the selected or fine-tuned color or the drawable size changes. The RGBA row is the
  shared `mui.rgba_sliders` widget (`modules/Microui_WGPU/widgets.jai`) bound to
  `Ui_State.color`; `ui_select` resets that color to the clicked preset. While a
  slider is held, the circle and swatch update on the same frame. The alpha slider
  fades the circle into the dark background.
- One `tgpu.drawMany` per frame: the circle pass clears to an opaque dark color; the UI
  pass loads and draws the MicroUI rectangles/text. With a canvas that is one acquire,
  one submit, one present.
- MicroUI commands become one reusable vertex buffer inside `Microui_WGPU`:
  `.RECT`/`.TEXT` are emitted as triangle-list quads clipped by `.CLIP`, uploaded
  with `wgpuQueueWriteBuffer`. Text is real Noto Sans; `ui_new` sets the
  renderer's font to 16px (`mui.set_font_pixel_size`, module default 18px);
  window and row heights size to the renderer's line box.
- Input follows `Example_Support.pointer_update_window_events` ordering: a primary
  press evaluates the window at the press point so press-and-move cannot activate a
  different button; up/cancel/lost-capture release the held state.

## Attribution

MicroUI here is the third-party Jai port in `modules/Microui-Jai/`
(original Copyright (c) 2020 rxi, modified Copyright (c) 2023 SamuelDeboni; see its
`LICENSE`). This example feeds its command list to `T_WGPU` instead of the Simp
renderer used by the module's own sample.
