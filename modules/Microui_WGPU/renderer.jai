// Shared MicroUI WebGPU renderer: owns the glyph atlas texture and bind
// group, the UI pipeline (built from the staged microui/ui.wgsl asset), and
// the reusable vertex stream. One stable Renderer per UI: the app's
// Mu.Style font points at its Font, so create_renderer returns heap storage
// and the caller keeps the pointer until release_renderer.
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";

UI_SHADER_PATH :: "assets/microui/ui.wgsl";
VERTEX_CAPACITY :: 8192;

Vertex :: struct {
    position: [2] float32;
    tint: [4] float32;
    texcoord: [2] float32;
}

Renderer :: struct {
    root: *tgpu.Root;
    ctx: *Mu.Context;
    style: *Mu.Style;
    font: Font;
    prior_width: (font: Mu.Font, str: string) -> int;
    prior_height: (font: Mu.Font) -> int;
    prior_font: Mu.Font;
    callbacks_bound: bool;
    shader_bytes: [] u8;
    atlas: tgpu.Texture;
    layout: tgpu.Shared_Bind_Group_Layout;
    group: tgpu.BindGroup;
    buffer: tgpu.Buffer;
    scratch: [..] Vertex;
    pipeline: tgpu.Bound_Render_Pipeline;
    state: tgpu.Draw_State;
    format: WGPUTextureFormat;
}

// A staged replacement pipeline for `format`, built against the renderer's
// retained shader, atlas group and vertex buffer. Nothing is published
// until publish_renderer_pipeline runs (after the caller's error scope
// pops), so a failed rebuild leaves the previous pipeline drawing.
Renderer_Pipeline :: struct {
    pipeline: tgpu.Bound_Render_Pipeline;
    state: tgpu.Draw_State;
    format: WGPUTextureFormat;
}

// Creates a renderer for `format`. Creation returns once CPU-side setup is
// done: pipeline construction is native work, so the caller owns the
// validation scope. Push `.Validation` before the call, pop it afterwards on
// every path, and release the returned candidate when the scope reports an
// error before publishing it to the app (see the README setup sequence).
create_renderer :: (root: *tgpu.Root, ctx: *Mu.Context, format: WGPUTextureFormat) -> *Renderer, bool {
    return create_renderer_with_shader(root, ctx, format, UI_SHADER_PATH);
}

// As create_renderer, with the shader asset path named explicitly. A missing
// or empty asset fails creation and reports its own path. The same validation
// scope rule applies: `success` only covers CPU-side setup.
create_renderer_with_shader :: (root: *tgpu.Root, ctx: *Mu.Context, format: WGPUTextureFormat,
                                shader_path: string) -> renderer: *Renderer, success: bool {
    renderer = New(Renderer);
    if !renderer return null, false;

    renderer.root = root;
    renderer.ctx = ctx;
    renderer.style = ctx.style;
    renderer.format = format;

    if !font_init(*renderer.font) {
        release_renderer(renderer);
        return null, false;
    }

    renderer.atlas, success = tgpu.createTexture(root, .{
        width = ATLAS_SIZE,
        height = ATLAS_SIZE,
        format = .RGBA8Unorm,
        usage = .TextureBinding | .CopyDst,
        label = "Microui_WGPU glyph atlas",
    });
    if !success {
        release_renderer(renderer);
        return null, false;
    }

    renderer.layout, success = tgpu.bindGroupLayout(root, .[tgpu.texture2DBinding("glyph_atlas")]);
    if !success {
        release_renderer(renderer);
        return null, false;
    }

    renderer.group, success = tgpu.createBindGroup(root, renderer.layout, .[
        tgpu.namedTexture2DEntry("glyph_atlas", renderer.atlas),
    ]);
    if !success {
        release_renderer(renderer);
        return null, false;
    }

    bytes, found := Assets.load_asset(shader_path);
    if !found || bytes.count == 0 {
        log_error("Microui_WGPU: could not read the UI shader at '%'", shader_path);
        release_renderer(renderer);
        return null, false;
    }
    renderer.shader_bytes = bytes;

    array_resize(*renderer.scratch, VERTEX_CAPACITY);
    renderer.buffer, success = tgpu.createVertexBuffer(root, renderer.scratch);
    if !success {
        release_renderer(renderer);
        return null, false;
    }

    candidate: Renderer_Pipeline;
    candidate, success = stage_renderer_pipeline(renderer, format);
    if !success {
        release_renderer(renderer);
        return null, false;
    }
    publish_renderer_pipeline(renderer, candidate);

    bind_font_callbacks(renderer);
    return renderer, true;
}

// Releases the group, pipeline and buffers before their layout and texture,
// then the font resources, and frees the renderer. Safe on partial creation
// and on a null renderer; the caller's Mu.Context must outlive it.
release_renderer :: (renderer: *Renderer) {
    if !renderer return;

    tgpu.release(*renderer.group);
    tgpu.release(*renderer.pipeline);
    tgpu.release(*renderer.buffer);
    tgpu.release(*renderer.layout);
    tgpu.release(*renderer.atlas);
    array_free(renderer.shader_bytes);
    array_free(renderer.scratch);

    unbind_font_callbacks(renderer);
    font_release(*renderer.font);

    free(renderer);
}

// The line-box height in framebuffer pixels; size title and button rows to
// fit this plus UI padding.
line_height :: (renderer: *Renderer) -> s32 {
    return renderer.font.line_height;
}

// Sets the pixel size of the renderer's font (default FONT_PIXEL_SIZE), so
// every glyph, text measurement and line box in this UI rescales together.
// Cached glyphs are discarded and the atlas is rebuilt at the new size;
// already-evaluated MicroUI commands keep their old metrics, so call before
// evaluating or between frames. Returns false, leaving the prior size in
// effect, for a non-positive size or a failed resize.
set_font_pixel_size :: (renderer: *Renderer, pixel_size: s32) -> bool {
    if !renderer {
        log_error("Microui_WGPU: set_font_pixel_size on a null renderer");
        return false;
    }
    return font_set_pixel_size(*renderer.font, pixel_size);
}

// Builds a replacement pipeline and draw state for `format` without touching
// the renderer's current pipeline.
stage_renderer_pipeline :: (renderer: *Renderer, format: WGPUTextureFormat) -> candidate: Renderer_Pipeline, success: bool {
    source := cast(string) renderer.shader_bytes;

    candidate.pipeline, success = tgpu.createRenderPipeline(renderer.root, .{
        inputs = .[tgpu.attribs(tgpu.vertexLayout(Vertex))],
        vertex = tgpu.vertexFn(source, "ui_vs"),
        fragment = tgpu.fragmentFn(source, "ui_fs"),
        targets = .{ format = format, alpha_blend = true },
        bind_group_layouts = .[renderer.layout.native_layout],
    });
    if !success return candidate, false;

    candidate.format = format;

    candidate.state, success = tgpu.bindVertexBuffers(candidate.pipeline, .[
        .{ layout = tgpu.vertexLayout(Vertex), buffer = renderer.buffer },
    ]);
    if !success {
        release_renderer_pipeline(*candidate);
        return .{}, false;
    }

    candidate.state = tgpu.withBindGroup(candidate.state, 0, renderer.group);
    if !candidate.state.pipeline.pipeline {
        release_renderer_pipeline(*candidate);
        return .{}, false;
    }

    return candidate, true;
}

// Publishes a staged pipeline: the previous pipeline is released and the
// candidate becomes current. Call only after native validation succeeds.
publish_renderer_pipeline :: (renderer: *Renderer, candidate: Renderer_Pipeline) {
    tgpu.release(*renderer.pipeline);
    renderer.pipeline = candidate.pipeline;
    renderer.state = candidate.state;
    renderer.format = candidate.format;
}

// Releases a staged pipeline that was never published.
release_renderer_pipeline :: (candidate: *Renderer_Pipeline) {
    tgpu.release(*candidate.pipeline);
    candidate.* = .{};
}

#scope_module

// Points the app style's font and the context text callbacks at this
// renderer's font, remembering the prior values for release.
bind_font_callbacks :: (renderer: *Renderer) {
    renderer.prior_width = renderer.ctx.text_width;
    renderer.prior_height = renderer.ctx.text_height;
    renderer.prior_font = renderer.style.font;
    renderer.style.font = cast(Mu.Font) *renderer.font;
    renderer.ctx.text_width = text_width;
    renderer.ctx.text_height = text_height;
    renderer.callbacks_bound = true;
}

unbind_font_callbacks :: (renderer: *Renderer) {
    if !renderer.callbacks_bound return;
    if renderer.style.font == cast(Mu.Font) *renderer.font renderer.style.font = renderer.prior_font;
    renderer.ctx.text_width = renderer.prior_width;
    renderer.ctx.text_height = renderer.prior_height;
    renderer.callbacks_bound = false;
}
