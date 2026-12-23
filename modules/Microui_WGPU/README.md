# Microui_WGPU

## Portable panels

Import `Microui_WGPU` on both targets. Native panels use MicroUI and the
renderer below. On WASM, the module imports synchronous Tweakpane functions
from the [shared browser host](../../wasm-project/shared/README.md).
Browser CSS handles text. Only the scene uses WebGPU.

Initialize a panel once with `mui.init(*panel, root, format)`, check the
boolean result, and call `mui.release(*panel)` before destroying the root.
Keep the panel and bound values alive across frames. The optional fourth
argument to initialization sets the native font size.

```jai
while mui.begin(*panel, "Color") {
    mui.row(*panel, 2);
    if mui.button(*panel, "Red") color = .{255, 0, 0, 255};
    if mui.button(*panel, "Green") color = .{0, 255, 0, 255};
    mui.rgba(*panel, "RGBA", *color);
    mui.end(*panel);
    if !mui.pending(*panel) break;
}
```

Use `mui.RGBA` for four byte channels. Each `mui.rgb` or `mui.rgba` call
edits one color. On the web, click the swatch to expand Tweakpane’s color
picker or type a hex value. `rgb` uses `#RRGGBB` and leaves alpha untouched.
`rgba` uses `#RRGGBBAA` and enables opacity editing. Native builds keep the
MicroUI channel sliders and swatch.
`slider` takes a persistent float64 pointer, minimum, maximum, step and
decimal precision. Color and number controls return true on edits.
`header` starts a collapsible section. Keep labels stable within a section
so the browser can reuse controls. The loop drains input in order before
the scene reads the values. A closed panel returns false from `begin`.
Use `mui.reopen(*panel, title)` to show it again.

[Color](../../examples/ui-example/ui.jai) and
[Metals](../../examples/metals/gui.jai) demonstrate native pointer handling,
layout and integration of the native overlay with the scene draw.

## Saving JSON

Import `mui :: #import "Microui_WGPU";` and call `mui.post_json(path, json)`
with a relative asset path and a serialized JSON string. The call needs no
panel or renderer. It returns a boolean and leaves ownership of the string
with the caller.

```jai
json := Json.to_json(settings, pretty = true);
defer free(json);
saved := mui.post_json("material.json", json);
```

Native builds create missing parent directories and write the bytes relative
to the working directory. WASM builds use the shared browser host to POST to
the same asset base as `Extensions/Assets.load_asset`. The call waits for
the response and returns true on HTTP 2xx. See the
[Metals persistence example](../../examples/metals/persistence.jai).

## Native renderer

A shared WebGPU renderer for [Microui-Jai](../Microui-Jai) command lists,
built on [T_WGPU](../T_WGPU). One `Renderer` per UI turns one finished
MicroUI command list into ordered rectangles and text in a single
load/store pass, using Noto Sans Regular embedded at compile time
(`fonts/NotoSans-Regular.ttf`, SIL OFL 1.1 — see `fonts/OFL.txt` to
distribute the font bytes).

The WGSL lives at `examples/assets/microui/ui.wgsl` and is staged to
`.build/assets/microui/ui.wgsl` with the other example assets; the renderer
loads it with `Extensions/Assets.load_asset` and retains the bytes for
format rebuilds. A missing asset fails creation with its own path in the
diagnostic.

## Ownership

- The renderer **borrows** a `tgpu.Root` and a caller-owned, stable-address
  `Mu.Context` (heap-allocate it; the app's `Mu.Style` is borrowed too).
- `create_renderer` returns heap storage that stays stable for the UI's
  life: `Mu.Style.font` points at its `Font`, and the context's
  `text_width`/`text_height` callbacks are bound to that font (the prior
  callbacks and font are saved and restored by `release_renderer`).
- One face at one size per renderer (18 framebuffer pixels by default).
  Glyphs are rasterized on demand into a 512×512 coverage atlas and cached
  by glyph index; missing code points and malformed UTF-8 use the preloaded
  U+FFFD glyph. When the page fills, new glyphs fall back to the replacement
  and exhaustion is reported once.
- `mui.set_font_pixel_size(renderer, size)` rescales the whole UI: the face
  is resized, cached glyphs and atlas contents are discarded, and text
  measurements, glyphs and the line box all follow the new size. Call it
  before evaluating or between frames — already-evaluated commands keep the
  old metrics. A non-positive size or a failed resize returns false and
  leaves the prior size in effect.
- `mui.line_height(renderer)` is the line-box height in pixels — size
  title and button rows to fit it plus your UI padding.

## Creating the renderer

`create_renderer` returns after CPU-side setup. The pipeline is native work,
so the caller owns the validation scope; success alone does not mean the
device accepted it:

```jai
mui :: #import "Microui_WGPU";

wgpuDevicePushErrorScope(device, .Validation);
renderer, created := mui.create_renderer(root, ctx, format);
error_type, message := webgpu_pop_error_scope(instance, device);
if error_type != .NoError || !created {
    mui.release_renderer(renderer);  // frees the candidate after a validation error
    log_error("Microui_WGPU: WebGPU % while creating the renderer: %", error_type, message);
    return false;
}
// Published: the app keeps `renderer` until release_renderer.
```

`examples/ui-example/scene.jai` (`ui_example_create_checked`) applies the same
sequence to a scene and its overlay together, so either one failing native
validation releases both. A renderer created outside the scope can report
success while the device has rejected its pipeline.

## Frame flow

```jai
// per frame: evaluate the UI on ctx (its command text lives in temporary
// storage), then convert + upload + prepare the pass, all before the
// temporary-store mark is rewound:
mark := get_temporary_storage_mark();
defer set_temporary_storage_mark(mark);
ui_evaluate(ui);  // Mu.begin ... Mu.end

attachment: tgpu.Color_Attachment;
attachment.load_op = .Load;
attachment.context = canvas;  // or attachment.view = view offscreen

// Fixed batch: at most a scene pass and the overlay pass. Submit the
// populated prefix; an empty overlay leaves a one-pass frame.
draws: [2] tgpu.Frame_Draw;
count := 0;
draws[count] = tgpu.frameDraw(scene_target, scene_vertices); count += 1;

ui_draw, ui_count, frame_ok := mui.frame(renderer, width, height, attachment);
if !frame_ok return .Failed;
if ui_count > 0 { draws[count] = tgpu.frameDraw(ui_draw, ui_count); count += 1; }
return tgpu.drawMany(array_view(draws, 0, count));
```

`mui.frame` preserves the caller's prior `context.mu_ctx` around command
access, uploads the atlas at most once per prepared frame when glyphs
changed, and writes the reused 8,192-vertex stream. Rectangles and text
composite in command order with straight-alpha blending (the pipeline is
built with `targets.alpha_blend = true`).

Temporary storage: event-only evaluations that only drive input state
should take their own scratch mark (`ui_evaluate_scratch` in the example)
so repeated input batches without a draw do not retain label copies. The
final evaluation for a drawn frame keeps its text alive until `mui.frame`
has consumed it; the caller's mark rewind then releases it.

## Widgets

Widgets are plain functions over the active MicroUI context (call them
between `Mu.begin`/`Mu.end`); they emit ordinary commands for `mui.frame`:

- `mui.u8_slider(value)` — one 0..255 slider bound to a `*u8` channel
  (step 1, so drags land on exact byte values). Keep the channel at the same
  address while the slider has focus.
- `mui.rgba_sliders(color, height = 0, edit_alpha = true, label = "")` edits
  a `*Mu.Color` in place. It shows RGBA sliders by default. With
  `edit_alpha = false`, it shows only RGB sliders and an opaque swatch. An
  empty `label` uses `RGBA:` or `RGB:`. Column widths follow the available
  layout width. `Rgba_Slider_Row` returns `changed`, `label_rect`,
  `channel_rects`, and `swatch_rect`. The alpha rectangle is empty in RGB
  mode. A zero `height` uses the MicroUI default row height.

## Command support

`mui.frame` walks the command list in order (`next_command`) and converts:

- `.RECT` — one quad sampling the reserved opaque white texel at atlas (0, 0);
- `.TEXT` — one quad per nonempty glyph, with texel coordinates that match
  the clipped rectangle so partially clipped glyphs stay aligned;
- `.ICON` — solid geometry over the same white texel: close and check are two
  bars, collapsed and expanded are triangles, all scaled to the icon rect and
  clipped to it exactly (the icon's own clip rect is honored per pixel);
- `.CLIP` — intersects every following rectangle with the clip rect.

Other command types are skipped. Icons cover the shapes MicroUI emits for
titled window close controls, checkboxes, and expanded/collapsed tree nodes;
`button`/`begin_treenode` icons and dropdown arrows use the same enum.

## Format rebuild

Rebuilds stage first and publish only after native validation succeeds:

```jai
wgpuDevicePushErrorScope(device, .Validation);
candidate, ok := mui.stage_renderer_pipeline(renderer, new_format);
error_type, message := webgpu_pop_error_scope(instance, device);
if error_type != .NoError || !ok {
    mui.release_renderer_pipeline(*candidate);  // previous pipeline still draws
    return false;
}
mui.publish_renderer_pipeline(renderer, candidate);  // releases the old one
```

## Teardown

Release the renderer before the context it borrowed (it restores the
style font and text callbacks first):

```jai
mui.release_renderer(renderer);  // group/pipeline/buffers, layout, atlas, font
```

See `examples/ui-example` for a complete consumer (window loop, ordered
pointer adapter, two-pass `drawMany` frame, staged rebuilds).
