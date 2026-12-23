// MicroUI command conversion for Microui_WGPU: walks one finished command
// list in order (.RECT, .TEXT, .ICON, .CLIP) into the renderer's single
// ordered vertex stream, uploads the glyph atlas when it changed during the
// frame, and returns a load/store Frame_Draw target for the caller's drawMany.
// Module imports (Basic, Math, WebGPU, Mu, tgpu) are declared in font.jai and
// renderer.jai; all files of this module share one scope.

// Converts the commands from the renderer's context, uploads a dirty atlas
// (at most once per prepared frame) and the vertex stream, and prepares the
// UI pass over `attachment`. The caller's prior Mu context is restored, and
// command text stays owned by the caller's temporary-storage mark.
frame :: (renderer: *Renderer, width, height: s32, attachment: tgpu.Color_Attachment)
    -> draw: tgpu.Draw_Target, vertex_count: u32, success: bool {
    if !convert_commands(renderer, width, height) return .{}, 0, false;

    if renderer.font.dirty {
        if !tgpu.writeTexture(renderer.root, renderer.atlas, renderer.font.pixels) return .{}, 0, false;
        renderer.font.dirty = false;
    }

    vertex_count = cast(u32) renderer.scratch.count;
    if vertex_count > 0 {
        bytes := cast(Native_Size) (renderer.scratch.count * size_of(Vertex));
        wgpuQueueWriteBuffer(renderer.root.queue, renderer.buffer.native_buffer, 0, renderer.scratch.data, bytes);
    }

    draw = tgpu.withColorAttachment(renderer.state, attachment);
    if !draw.state.pipeline.pipeline return .{}, 0, false;

    return draw, vertex_count, true;
}

#scope_module

// Walks the context command list into the reusable vertex stream. Rectangles
// sample the reserved white texel; text emits one quad per nonempty glyph,
// clipped with matching texel coordinates; icons emit solid shapes over the
// white texel. The caller's prior context is preserved around command access.
convert_commands :: (renderer: *Renderer, width, height: s32) -> bool {
    prior := context.mu_ctx;
    context.mu_ctx = renderer.ctx;
    defer context.mu_ctx = prior;

    ctx := renderer.ctx;
    if ctx.command_list_overflowed {
        log_error("Microui_WGPU: MicroUI command list overflowed");
        return false;
    }

    renderer.scratch.count = 0;

    bounds := Mu.Rect.{ 0, 0, width, height };
    clip := bounds;

    cmd: *Mu.Command;
    while Mu.next_command(*cmd) {
        if cmd.type == .CLIP {
            clip = rect_intersect(cmd.clip.rect, bounds);
        } else if cmd.type == .RECT {
            rect := rect_intersect(cmd.rect.rect, clip);
            if !push_quad(renderer, rect, 0, 0, 1, 1, cmd.rect.color, width, height) return false;
        } else if cmd.type == .TEXT {
            if !push_text(renderer, cmd.text.str, cmd.text.pos, cmd.text.color, clip, width, height) return false;
        } else if cmd.type == .ICON {
            if !push_icon(renderer, cmd.icon.rect, cmd.icon.id, cmd.icon.color, clip, width, height) return false;
        }
    }

    return true;
}

push_text :: (renderer: *Renderer, text: string, pos: Mu.Vec2, color: Mu.Color,
              clip: Mu.Rect, width, height: s32) -> bool {
    pen_x := pos.x;
    offset: s64;

    while offset < text.count {
        glyph := resolve_glyph(*renderer.font, decode_next(text, *offset));

        if glyph.w > 0 && glyph.h > 0 {
            glyph_rect := Mu.Rect.{ pen_x + glyph.left, pos.y + renderer.font.ascent - glyph.top, glyph.w, glyph.h };
            rect := rect_intersect(glyph_rect, clip);

            if rect.w > 0 && rect.h > 0 {
                u0 := glyph.x + (rect.x - glyph_rect.x);
                v0 := glyph.y + (rect.y - glyph_rect.y);
                if !push_quad(renderer, rect, u0, v0, u0 + rect.w, v0 + rect.h, color, width, height) return false;
            }
        }

        pen_x += glyph.advance;
    }

    return true;
}

// Emits one clip-space quad for pixel `rect` with atlas texel bounds
// (u0, v0)-(u1, v1) texel centers. Rectangles pass the white texel.
push_quad :: (renderer: *Renderer, rect: Mu.Rect, u0, v0, u1, v1: s32, color: Mu.Color,
              width, height: s32) -> bool {
    if rect.w <= 0 || rect.h <= 0 return true;

    tint := color_tint(color);
    tu0 := cast(float32) u0 + 0.5;
    tv0 := cast(float32) v0 + 0.5;
    tu1 := cast(float32) u1 - 0.5;
    tv1 := cast(float32) v1 - 0.5;
    x0 := cast(float32) rect.x;
    y0 := cast(float32) rect.y;
    x1 := x0 + cast(float32) rect.w;
    y1 := y0 + cast(float32) rect.h;

    return push_vertex(renderer, x0, y0, tint, tu0, tv0, width, height) &&
           push_vertex(renderer, x1, y0, tint, tu1, tv0, width, height) &&
           push_vertex(renderer, x0, y1, tint, tu0, tv1, width, height) &&
           push_vertex(renderer, x1, y0, tint, tu1, tv0, width, height) &&
           push_vertex(renderer, x1, y1, tint, tu1, tv1, width, height) &&
           push_vertex(renderer, x0, y1, tint, tu0, tv1, width, height);
}

// Emits one vertex for pixel position (x, y) with float atlas texel
// coordinates, converting to clip space for the given framebuffer size.
push_vertex :: (renderer: *Renderer, x, y: float32, tint: [4] float32,
                tu, tv: float32, width, height: s32) -> bool {
    if renderer.scratch.count + 1 > VERTEX_CAPACITY {
        log_error("Microui_WGPU: UI vertex capacity exceeded");
        return false;
    }

    vertex: Vertex;
    vertex.position = float32.[((x / cast(float32) width) * 2.0) - 1.0,
                               1.0 - ((y / cast(float32) height) * 2.0)];
    vertex.tint = tint;
    vertex.texcoord = float32.[tu, tv];
    array_add(*renderer.scratch, vertex);
    return true;
}

color_tint :: (color: Mu.Color) -> [4] float32 {
    return .[cast(float32) color.r / 255.0, cast(float32) color.g / 255.0,
             cast(float32) color.b / 255.0, cast(float32) color.a / 255.0];
}

// Emits a MicroUI icon as solid geometry over the reserved white texel:
// close/check are two bars, collapsed/expanded are triangles. Shapes scale
// with the icon square and are clipped exactly to `clip`.
push_icon :: (renderer: *Renderer, rect: Mu.Rect, id: Mu.Icon, color: Mu.Color,
              clip: Mu.Rect, width, height: s32) -> bool {
    if rect.w <= 0 || rect.h <= 0 return true;

    clipped := rect_intersect(rect, clip);
    if clipped.w <= 0 || clipped.h <= 0 return true;

    tint := color_tint(color);
    size := cast(float32) min(rect.w, rect.h);
    // Square icon shapes centered in the command rect (buttons pass a wide rect).
    x := cast(float32) rect.x + (cast(float32) rect.w - size) * 0.5;
    y := cast(float32) rect.y + (cast(float32) rect.h - size) * 0.5;
    inset := size * 0.25;
    thickness := max(1.5, size * 0.08);

    if id == {
        case .CLOSE;
            return push_bar(renderer, x + inset, y + inset, x + size - inset, y + size - inset,
                            thickness, clip, tint, width, height) &&
                   push_bar(renderer, x + size - inset, y + inset, x + inset, y + size - inset,
                            thickness, clip, tint, width, height);
        case .CHECK;
            return push_bar(renderer, x + inset, y + size * 0.52, x + size * 0.38, y + size - inset,
                            thickness, clip, tint, width, height) &&
                   push_bar(renderer, x + size * 0.38, y + size - inset, x + size - inset, y + inset,
                            thickness, clip, tint, width, height);
        case .COLLAPSED;
            return push_triangle(renderer, .[x + inset, y + inset], .[x + inset, y + size - inset],
                                 .[x + size - inset, y + size * 0.5], clip, tint, width, height);
        case .EXPANDED;
            return push_triangle(renderer, .[x + inset, y + inset], .[x + size - inset, y + inset],
                                 .[x + size * 0.5, y + size - inset], clip, tint, width, height);
    }

    return true;
}

// One thick line segment as a quad (two triangles).
push_bar :: (renderer: *Renderer, ax, ay, bx, by, thickness: float32, clip: Mu.Rect,
             tint: [4] float32, width, height: s32) -> bool {
    dx := bx - ax;
    dy := by - ay;
    length := sqrt(dx * dx + dy * dy);
    if length <= 0.0 return true;

    half := thickness * 0.5;
    px := (-dy / length) * half;
    py := (dx / length) * half;

    return push_triangle(renderer, .[ax + px, ay + py], .[bx + px, by + py], .[bx - px, by - py],
                         clip, tint, width, height) &&
           push_triangle(renderer, .[ax + px, ay + py], .[bx - px, by - py], .[ax - px, ay - py],
                         clip, tint, width, height);
}

// Clips one pixel-space triangle to the axis-aligned rect and emits the
// resulting fan. Sutherland-Hodgman against four half-planes; a triangle
// yields at most seven vertices, so the work arrays stay small.
push_triangle :: (renderer: *Renderer, a, b, c: [2] float32, clip: Mu.Rect,
                  tint: [4] float32, width, height: s32) -> bool {
    polygon: [8][2] float32;
    work: [8][2] float32;
    polygon[0] = a;
    polygon[1] = b;
    polygon[2] = c;
    count: s32 = 3;

    for edge: 0..3 {
        axis_x := edge < 2;
        keep_greater := (edge % 2) == 0;
        bound: float32;
        if edge == 0 bound = cast(float32) clip.x;
        else if edge == 1 bound = cast(float32) (clip.x + clip.w);
        else if edge == 2 bound = cast(float32) clip.y;
        else bound = cast(float32) (clip.y + clip.h);

        proceeded: s32;
        for index: 0..count - 1 {
            current := polygon[index];
            next := polygon[(index + 1) % count];
            current_inside := inside_boundary(current, axis_x, bound, keep_greater);
            next_inside := inside_boundary(next, axis_x, bound, keep_greater);
            if current_inside {
                work[proceeded] = current;
                proceeded += 1;
            }
            if current_inside != next_inside {
                work[proceeded] = boundary_intersection(current, next, axis_x, bound);
                proceeded += 1;
            }
        }

        if proceeded < 3 return true;
        for index: 0..proceeded - 1 polygon[index] = work[index];
        count = proceeded;
    }

    // Icons and rectangles draw over the reserved white texel at its center.
    for index: 1..count - 2 {
        if !push_vertex(renderer, polygon[0][0], polygon[0][1], tint, 0.5, 0.5, width, height) return false;
        if !push_vertex(renderer, polygon[index][0], polygon[index][1], tint, 0.5, 0.5, width, height) return false;
        if !push_vertex(renderer, polygon[index + 1][0], polygon[index + 1][1], tint, 0.5, 0.5, width, height) return false;
    }

    return true;
}

inside_boundary :: (point: [2] float32, axis_x: bool, bound: float32, keep_greater: bool) -> bool {
    value := ifx axis_x point[0] else point[1];
    return ifx keep_greater value >= bound else value <= bound;
}

boundary_intersection :: (from, to: [2] float32, axis_x: bool, bound: float32) -> [2] float32 {
    from_value := ifx axis_x from[0] else from[1];
    to_value := ifx axis_x to[0] else to[1];
    span := to_value - from_value;
    t := 0.0;
    if span > 0.000001 || span < -0.000001 t = (bound - from_value) / span;

    result: [2] float32;
    result[0] = from[0] + (to[0] - from[0]) * t;
    result[1] = from[1] + (to[1] - from[1]) * t;
    return result;
}

rect_intersect :: (a, b: Mu.Rect) -> Mu.Rect {
    x1 := max(a.x, b.x);
    y1 := max(a.y, b.y);
    x2 := min(a.x + a.w, b.x + b.w);
    y2 := min(a.y + a.h, b.y + b.h);
    if x2 < x1 x2 = x1;
    if y2 < y1 y2 = y1;
    return .{ x1, y1, x2 - x1, y2 - y1 };
}
