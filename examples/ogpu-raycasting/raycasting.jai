// Raycasting.js client: a quad, sphere and cube in one scene, with every mesh whose bounding volume
// the mouse ray enters highlighted through its own 4-byte `uHit` uniform.
//
// The hover query runs in the renderer's pre-render callback so it sees the same camera pose as the
// draw. Client procedure order mirrors the JS constructor/init/handleMove/update/handleResize.

#import "Basic";
#import "Extensions/Assets";
#import "Extensions/WebGPU";
ogpu :: #import "OGPU";

RAYCAST_ASSET :: "assets/ogpu/raycasting/raycast.wgsl";
RAYCAST_OBJECT_COUNT :: 3;

Hit_Resources :: struct {
    uniforms: ogpu.Uniform_Buffer;
}

Ray_Object :: struct {
    mesh: ogpu.Mesh;
    geometry: ogpu.Geometry;
    hit_uniform: ogpu.Uniform_Buffer;
    group: ogpu.Bind_Group;
    is_hit: bool;
    // Last value successfully queued to the GPU.
    queued: float;
}

Raycasting :: struct {
    renderer: ogpu.Renderer;
    camera: ogpu.Camera;
    orbit: ogpu.Orbit;
    scene: ogpu.Transform;
    shader: ogpu.Shader;
    objects: [RAYCAST_OBJECT_COUNT]Ray_Object;
    mesh_ptrs: [RAYCAST_OBJECT_COUNT]*ogpu.Mesh;
    hits: [..]ogpu.Bounds_Hit;
    // Client-local cursor in pixels; converted against the current extent in the callback.
    cursor_x, cursor_y: float;
    has_cursor: bool;
    pending_hover: bool;
    // Cursor and extent share units: client pixels on a surface, target pixels offscreen.
    client_width, client_height: s32;
    pick_width, pick_height: s32;
    resize_width, resize_height: s32;
    suspended := true;
    updates: u64;
    uniform_writes: u64;
    // Bounds queries actually run (a pending sample consumed with a usable cursor).
    queries: u64;
}

// Caller owns stable storage and calls `deinit` even when initialization fails.
init :: (client: *Raycasting, options: ogpu.Renderer_Options, width, height: s32,
         shader_path := RAYCAST_ASSET) -> bool {
    client.* = .{};
    if !ogpu.init_renderer(*client.renderer, options) return false;
    ogpu.renderer_set_clear_color(*client.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;
    ogpu.init_camera(*client.camera, .{ aspect = aspect, fov_degrees = 45, near = 0.1, far = 100 });
    ogpu.set_position(*client.camera.transform, .{ 2, 1, 5 });
    ogpu.look_at(*client.camera, .{});
    ogpu.init_orbit(*client.orbit, *client.camera);

    ogpu.init_transform(*client.scene);

    quad_ok, sphere_ok, cube_ok: bool;
    client.objects[0].geometry, quad_ok = ogpu.create_quad(*client.renderer.gpu, .{ size = 2 });
    client.objects[1].geometry, sphere_ok = ogpu.create_sphere(*client.renderer.gpu);
    client.objects[2].geometry, cube_ok = ogpu.create_box(*client.renderer.gpu);
    if !quad_ok || !sphere_ok || !cube_ok return false;

    // Prefer the bounding-sphere query for the sphere; the rest use the AABB.
    client.objects[1].geometry.raycast_as_sphere = true;

    shader_bytes, shader_loaded := load_asset(shader_path);
    defer array_free(shader_bytes);
    if !shader_loaded || shader_bytes.count == 0 {
        log_error("OGPU Raycasting: missing shader '%'", shader_path);
        return false;
    }

    if !ogpu.init_shader(*client.shader, *client.renderer.gpu, .{
        label = "raycast-shader",
        code = cast(string) shader_bytes,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }) return false;

    if !shader_uniforms_ok(*client.shader) return false;

    labels: [3] string = .["quad", "sphere", "cube"];
    positions: [3] ogpu.Vec3 = .[.{ 0, 1.3, 0 }, .{}, .{ 0, -1.3, 0 }];
    scales: [3] ogpu.Vec3 = .[.{ 0.5, 0.5, 0.5 }, .{ 0.5, 0.5, 0.5 }, .{ 1, 1, 1 }];

    for *object, index: client.objects {
        object_ok: bool;
        object.hit_uniform, object_ok = ogpu.create_uniform_buffer(*client.renderer.gpu, 4);
        if !object_ok return false;

        if !write_hit_uniform(*client.renderer.gpu, *object.hit_uniform, 0.0) return false;

        object.group, object_ok = ogpu.create_bind_group(*client.shader, 0,
                                                         Hit_Resources.{ uniforms = object.hit_uniform });
        if !object_ok return false;

        if !ogpu.init_mesh(*object.mesh, .{
            label = labels[index],
            geometry = *object.geometry,
            shader = *client.shader,
            state = .{ cull_mode = .None },
        }) return false;

        object.mesh.bind_groups[0] = object.group;
        ogpu.set_position(*object.mesh.transform, positions[index]);
        ogpu.set_scale(*object.mesh.transform, scales[index]);
        if !ogpu.set_parent(*object.mesh.transform, *client.scene) return false;

        client.mesh_ptrs[index] = *object.mesh;
    }

    array_reserve(*client.hits, RAYCAST_OBJECT_COUNT);

    return handle_resize(client, width, height);
}

// Reference order: Orbit advances before the draw, and the hover result is resolved inside the
// renderer's pre-render callback from the latest pending sample.
update :: (client: *Raycasting, target: *ogpu.Offscreen_Target = null) -> ogpu.Render_Status {
    if client.suspended return .SUSPENDED;

    if target {
        client.pick_width = target.width;
        client.pick_height = target.height;
    } else {
        client.pick_width = client.client_width;
        client.pick_height = client.client_height;
    }

    ogpu.update_orbit(*client.orbit);

    status: ogpu.Render_Status;
    if target {
        status = ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, target,
                                            hover_pre_render, client);
    } else {
        status = ogpu.renderer_frame(*client.renderer, *client.scene, *client.camera,
                                     hover_pre_render, client);
    }

    if status != .DRAWN return status;
    if client.renderer.pipelines.failures != 0 return .FAILED;

    client.updates += 1;
    return .DRAWN;
}

// Identical samples are coalesced: only a new position or the first valid sample arms a query.
handle_move :: (client: *Raycasting, x, y: float) {
    changed := !client.has_cursor || x != client.cursor_x || y != client.cursor_y;
    client.cursor_x = x;
    client.cursor_y = y;
    client.has_cursor = true;
    if changed client.pending_hover = true;
}

// Focus or capture loss clears the hover; the next draw clears the stale highlights.
handle_leave :: (client: *Raycasting) {
    client.has_cursor = false;
    client.pending_hover = true;
}

// The window owner measures the client extent in pointer units. A real change remaps any retained
// sample; unusable dimensions invalidate the cursor so the next draw clears stale highlights.
handle_client_size :: (client: *Raycasting, width, height: s32) {
    if width == client.client_width && height == client.client_height return;

    client.client_width = width;
    client.client_height = height;

    if width <= 0 || height <= 0 {
        client.has_cursor = false;
        client.pending_hover = true;
        return;
    }

    if client.has_cursor client.pending_hover = true;
}

// A retained hover sample is re-evaluated when the extent (and so the NDC mapping) changes.
handle_resize :: (client: *Raycasting, width, height: s32) -> bool {
    client.suspended = width <= 0 || height <= 0;
    if client.suspended return true;
    if width == client.resize_width && height == client.resize_height return true;

    client.resize_width = width;
    client.resize_height = height;
    client.camera.aspect = cast(float) width / cast(float) height;
    ogpu.update_projection_matrix(*client.camera);
    client.pending_hover = client.pending_hover || client.has_cursor;

    return ogpu.renderer_resize(*client.renderer, width, height);
}

deinit :: (client: *Raycasting) {
    for *object: client.objects {
        ogpu.destroy_bind_group(*object.group);
        ogpu.deinit_mesh(*object.mesh);
        ogpu.destroy_uniform_buffer(*object.hit_uniform);
        ogpu.destroy_geometry(*object.geometry);
    }

    ogpu.clear_pipeline_registry(*client.renderer.pipelines);
    ogpu.destroy_shader(*client.shader);
    array_free(client.hits);
    ogpu.deinit_transform(*client.scene);
    ogpu.deinit_camera(*client.camera);
    ogpu.destroy_renderer(*client.renderer);
    client.* = .{};
}

// Client cursor pixels to clip NDC; false when the extent is unusable.
cursor_ndc :: (cursor_x, cursor_y: float, width, height: s32) -> x: float, y: float, valid: bool {
    if width <= 0 || height <= 0 return 0, 0, false;

    return 2.0 * cursor_x / cast(float) width - 1.0,
           1.0 - 2.0 * cursor_y / cast(float) height,
           true;
}

// The reflected index is independent of the filtered user-binding list. Require the actual
// `uniforms` declaration at group 0 binding 0, fragment-only, with `uHit: f32` at offset 0 in a
// four-byte record, and an active user binding of the same shape.
shader_uniforms_ok :: (shader: *ogpu.Shader) -> bool {
    if !shader.alive return false;

    for index: 0..shader.reflection.binding_count - 1 {
        reflected := shader.reflection.bindings[index];
        if reflected.name != "uniforms" continue;

        if reflected.group != 0 || reflected.binding != 0 return false;
        if reflected.visibility != .Fragment return false;
        if reflected.address_space != "uniform" || reflected.buffer_kind != .UNIFORM return false;

        record := reflected.record;
        if record.field_count != 1 || record.stride != 4 ||
           record.fields[0].name != "uHit" || record.fields[0].kind != .F32 ||
           record.fields[0].offset != 0 return false;

        for active: shader.bindings {
            if active.name != "uniforms" continue;
            return active.group == 0 && active.binding == 0 && active.min_size == 4;
        }

        return false;
    }

    return false;
}

#scope_file

// The hover query and per-mesh uniform writes run after the renderer prepared the camera/scene.
hover_pre_render :: (encoder: WGPUCommandEncoder, userdata: *void) -> bool {
    client := cast(*Raycasting) userdata;
    if !client.pending_hover return true;

    ndc_x, ndc_y := -2.0, -2.0;
    valid := false;

    if client.has_cursor {
        x, y, extent_ok := cursor_ndc(client.cursor_x, client.cursor_y, client.pick_width,
                                      client.pick_height);
        // An out-of-client sample is a hover miss.
        if extent_ok && x >= -1.0 && x <= 1.0 && y >= -1.0 && y <= 1.0 {
            ndc_x = x;
            ndc_y = y;
            valid = true;
        }
    }

    for *object: client.objects object.is_hit = false;

    if valid {
        client.queries += 1;
        ray := ogpu.cast_mouse_ray(*client.camera, ndc_x, ndc_y);

        if !ogpu.intersect_bounds(ray, client.mesh_ptrs, *client.hits) return false;

        for hit: client.hits {
            for *object: client.objects {
                if hit.mesh == *object.mesh object.is_hit = true;
            }
        }
    }

    for *object: client.objects {
        value := ifx object.is_hit then 1.0 else 0.0;
        if value == object.queued continue;

        if !write_hit_uniform(*client.renderer.gpu, *object.hit_uniform, value) return false;

        object.queued = value;
        client.uniform_writes += 1;
    }

    client.pending_hover = false;
    return true;
}

// The four-byte payload stays in this frame while the queue write copies it.
write_hit_uniform :: (gpu: *ogpu.GPU_Context, uniform: *ogpu.Uniform_Buffer, value: float) -> bool {
    bytes: [4]u8;
    memcpy(bytes.data, *value, 4);
    return ogpu.write_uniform_buffer(gpu, uniform, bytes);
}
