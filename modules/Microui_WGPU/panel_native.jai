// The heap context and style stay stable when an application moves a Panel.
RGBA :: Mu.Color;
Panel :: struct {
    ctx: *Mu.Context;
    style: *Mu.Style;
    renderer: *Renderer;
    prior: *Mu.Context;
    bounds: Mu.Rect = .{12, 12, 264, 200};
    fit_height: s32; // Nonzero anchors the panel and caps its content height.
    options: Mu.Opt = .NORESIZE | .NOSCROLL;
    last_color: Rgba_Slider_Row;
    last_label, last_slider: Mu.Rect;
}

init :: (p: *Panel, root: *tgpu.Root, format: WGPUTextureFormat, size: s32 = FONT_PIXEL_SIZE) -> bool {
    p.ctx = New(Mu.Context);
    if !p.ctx return false;
    p.style = New(Mu.Style);
    if !p.style {
        release(p);
        return false;
    }
    p.style.* = p.ctx.style.*;
    p.style.font = null;
    p.ctx.style = p.style;
    ok: bool;
    p.renderer, ok = create_renderer(root, p.ctx, format);
    if !ok || !set_font_pixel_size(p.renderer, size) {
        release(p);
        return false;
    }
    return true;
}

release :: (p: *Panel) {
    release_renderer(p.renderer);
    free(p.ctx);
    free(p.style);
    p.* = .{};
}

begin :: (p: *Panel, title: string) -> bool {
    p.prior = context.mu_ctx;
    context.mu_ctx = p.ctx;
    Mu.begin();
    if p.fit_height > 0 {
        // Container allocation requires a live frame.
        retained := Mu.get_container(title);
        retained.rect = p.bounds;
        if retained.content_size.y > 0 retained.rect.h = retained.content_size.y + p.style.padding * 2;
        retained.rect.h = min(retained.rect.h, p.fit_height);
    }
    if Mu.begin_window(title, p.bounds, p.options) return true;
    Mu.end();
    context.mu_ctx = p.prior;
    return false;
}

end :: (p: *Panel) {
    Mu.end_window();
    Mu.end();
    context.mu_ctx = p.prior;
}

reopen :: (p: *Panel, title: string) {
    if p.ctx.frame == 0 return;
    prior := context.mu_ctx;
    context.mu_ctx = p.ctx;
    defer context.mu_ctx = prior;
    container := Mu.get_container(title);
    if container container.open = 1;
}

// A native input batch is already replayed in order by the pointer adapter.
pending :: (_p: *Panel) -> bool { return false; }
row :: (_p: *Panel, columns: s32, height: s32 = 0) {
    style := context.mu_ctx.style;
    widths: [Mu.MU_MAX_WIDTHS] s32;
    n := clamp(columns, 1, cast(s32) widths.count);
    available := Mu.get_current_container().body.w - 2 * style.padding - (n - 1) * style.spacing;
    for i: 0..n-1 widths[i] = max(1, available / n);
    Mu.layout_row(array_view(widths, 0, n), height);
}
label :: (_p: *Panel, text: string) { Mu.label(text); }
button :: (_p: *Panel, text: string) -> bool { return cast(bool) (Mu.button(text) & Mu.Res.SUBMIT); }
header :: (_p: *Panel, text: string) -> bool { return cast(bool) Mu.header(text, .EXPANDED); }

rgba :: (p: *Panel, text: string, value: *RGBA) -> bool {
    p.last_color = rgba_sliders(value, line_height(p.renderer) + 8, label = text);
    return p.last_color.changed;
}

rgb :: (p: *Panel, text: string, value: *RGBA) -> bool {
    p.last_color = rgba_sliders(value, line_height(p.renderer) + 8, edit_alpha = false, label = text);
    return p.last_color.changed;
}

slider :: (p: *Panel, text: string, value: *float64, low, high, step: float64, digits: s32) -> bool {
    before := value.*;
    Mu.layout_row(.[92, -64, -1], 0);
    Mu.label(text);
    p.last_label = p.ctx.last_rect;
    fmt: FormatFloat = .{ trailing_width = digits, zero_removal = .NO };
    // The number field and slider share a value but need separate focus IDs.
    Mu.push_id(text.data, text.count);
    Mu.slider(value, low, high, step, fmt, .ALIGNCENTER);
    p.last_slider = p.ctx.last_rect;
    Mu.pop_id();
    Mu.number(value, step, fmt, .ALIGNRIGHT);
    value.* = ifx value.* == value.* then clamp(value.*, low, high) else before;
    return value.* != before;
}
