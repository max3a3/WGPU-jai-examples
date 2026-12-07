sgcheck :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: %\n", tprint(message, ..args));
    }
    return ok;
}

RELOAD_FIXTURE_WGSL :: #string WGSL
@vertex fn vs(@location(0) pos: vec3f) -> @builtin(position) vec4f { return vec4f(pos, 1.0); }
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }
WGSL

check_owners_and_retirement :: (graph: *Scene_Graph, target: *ogpu.Offscreen_Target) -> bool {
    renderer := *graph.renderer;
    shader := *graph.shader;
    mesh := renderer.prepared[0].mesh;
    parent, slot := mesh.parent, mesh.per_draw_slot;
    old_module, old_id := shader.module, shader.id;
    old_layout := renderer.engine_layouts.engine;
    per_draw := *renderer.per_draw;
    old_buffer, mirror := per_draw.buffer, per_draw.mirror.data;
    old_entries := renderer.pipelines.entries.count;
    old_version := renderer.pipelines.version;
    options := ogpu.Shader_Options.{ code = RELOAD_FIXTURE_WGSL, engine_source = "// standalone fixture",
                                     layouts = *renderer.engine_layouts, cache = *renderer.layout_cache };

    sgcheck(!ogpu.init_shader(shader, *renderer.gpu, options) &&
            shader.module == old_module && shader.id == old_id, "live shader init replaced its owner");
    sgcheck(!ogpu.init_mesh(mesh, .{ geometry = mesh.geometry, shader = shader }) &&
            mesh.parent == parent && mesh.per_draw_slot.owner == slot.owner &&
            mesh.per_draw_slot.index == slot.index, "live mesh init discarded scene or slot ownership");
    sgcheck(!ogpu.init_engine_layouts(*renderer.engine_layouts, *renderer.gpu) &&
            renderer.engine_layouts.engine == old_layout, "live engine layout init replaced its handle");
    sgcheck(!ogpu.init_per_draw_buffer(per_draw, *renderer.gpu) && per_draw.buffer == old_buffer &&
            per_draw.mirror.data == mirror && per_draw.time_offset == 0, "live per-draw init replaced its storage");
    sgcheck(!ogpu.init_pipeline_registry(*renderer.pipelines, renderer.gpu.device) &&
            renderer.pipelines.entries.count == old_entries, "live registry init discarded its entries");

    info := ogpu.Render_Pass_Info.{ color_format = target.format, depth_format = renderer.depth_format };
    original_pipeline := renderer.prepared[0].pipeline;
    replacement: ogpu.Shader;
    defer ogpu.destroy_shader(*replacement);
    for 1..12 {
        if !sgcheck(ogpu.init_shader(*replacement, *renderer.gpu, options), "replacement shader init failed")
            return false;
        transient: ogpu.Mesh;
        if !sgcheck(ogpu.init_mesh(*transient, .{ geometry = mesh.geometry, shader = *replacement }),
                    "replacement mesh init failed") return false;
        defer ogpu.deinit_mesh(*transient);
        sgcheck(ogpu.get_pipeline(*renderer.pipelines, *transient, info) != null,
                "replacement pipeline failed");
        // A shader version change adds a second variant under the same retirement identity.
        replacement.version += 1;
        sgcheck(ogpu.get_pipeline(*renderer.pipelines, *transient, info) != null &&
                renderer.pipelines.entries.count == old_entries + 2, "version did not add a variant");
        ogpu.deinit_mesh(*transient);
        ogpu.retire_shader_pipelines(*renderer.pipelines, replacement.id);
        ogpu.destroy_shader(*replacement);
        sgcheck(renderer.pipelines.entries.count == old_entries, "shader retirement left stale entries");
    }
    sgcheck(renderer.pipelines.version == old_version + 12 &&
            ogpu.get_pipeline(*renderer.pipelines, mesh, info) == original_pipeline,
            "shader retirement evicted a live pipeline or missed an invalidation");
    sgcheck(per_draw.size <= ogpu.DEFAULT_PER_DRAW_SIZE && per_draw.buffer_version == 0,
            "the scene exceeded the default per-draw capacity");
    return failures == 0;
}

check_per_draw_growth :: (gpu: *ogpu.GPU_Context) -> bool {
    small: ogpu.Per_Draw_Buffer;
    defer ogpu.destroy_per_draw_buffer(*small);
    sgcheck(!ogpu.init_per_draw_buffer(*small, gpu, .{ size = 0xFFFF_FFFF_FFFF_FFFF }),
            "oversized per-draw allocation was accepted");
    if !sgcheck(ogpu.init_per_draw_buffer(*small, gpu, .{ size = 1 }), "small per-draw init failed")
        return false;

    original, version := small.buffer, small.buffer_version;
    ogpu.write_time(*small, 2.0, 0.25);
    offset, wrote := ogpu.write_camera(*small, null, 16, 16);
    sgcheck(wrote && offset == small.stride && small.buffer != original &&
            small.retired.count == 1 && small.retired[0] == original &&
            small.buffer_version == version + 1 && (cast(*float) small.mirror.data).* == 2.0,
            "growth did not retain the old buffer and copy live uniform data");

    ogpu.flush(*small);
    ogpu.reset(*small);
    sgcheck(small.retired.count == 0, "old per-draw buffer survived the next frame boundary");
    _, wrote = ogpu.write_camera(*small, null, 16, 16);
    sgcheck(wrote && small.buffer_version == version + 1, "next frame failed to reuse the camera slot");

    small.max_capacity = small.capacity;
    buffer, writes := small.buffer, small.upload_calls;
    _, wrote = ogpu.write_camera(*small, null, 16, 16);
    sgcheck(!wrote && small.buffer == buffer && small.buffer_version == version + 1 &&
            small.retired.count == 0 && small.upload_calls == writes,
            "a growth past the device limit changed the current buffer or flushed pending writes");
    return failures == 0;
}

check_topology :: (graph: *Scene_Graph) {
    sgcheck(graph.shape_count == 51 && graph.scene.kind == .TRANSFORM && graph.scene.children.count == 1,
            "expected 51 meshes and one non-drawable root");
    sphere_count, box_count, grandchildren: s64;
    for shape, index: graph.shapes {
        mesh := shape.mesh;
        if !sgcheck(mesh != null, "shape-% missing", index) continue;
        sgcheck(mesh.shader == *graph.shader && mesh.kind == .MESH && mesh.label == tprint("shape-%", index),
                "shape-% lost shader, kind or copied label", index);
        if mesh.geometry == *graph.sphere sphere_count += 1;
        if mesh.geometry == *graph.box box_count += 1;
        if index == 0 {
            sgcheck(mesh.parent == *graph.scene && shape.speed == -0.5, "root shape differs");
            continue;
        }
        parent_index: s64 = -1;
        for prior: 0..index - 1 {
            if mesh.parent == *graph.shapes[prior].mesh.transform parent_index = prior;
        }
        sgcheck(parent_index >= 0, "shape-% parent is not earlier (or has a cycle)", index);
        if parent_index > 0 grandchildren += 1;
    }
    sgcheck(sphere_count > 0 && box_count > 0 && sphere_count + box_count == 51 && grandchildren > 0,
            "shared geometry identities or nested topology differ");
    sgcheck(graph.shader.reflection.vertex_input_count == 2 && ogpu.shader_needs_normal(*graph.shader),
            "external shader lacks position/normal inputs or normal demand");
    for index: 0..1 {
        input := graph.shader.reflection.vertex_inputs[index];
        sgcheck(input.location == cast(u32) index && input.format == .Float32x3, "input % differs", index);
    }
    sgcheck(graph.camera.fov_degrees == 35 && abs(graph.camera.projection_matrix.values[5] - 3.171595) < 1.0e-5,
            "35-degree camera projection changed");
    sgcheck(ogpu.CAMERA_SIZE == 176 && ogpu.OBJECT_SIZE == 176 && ogpu.TIME_BINDING_SIZE == 16,
            "engine slot ranges differ");
}

// Compose independently with explicit scalar matrix multiplication and the parent's expected world.
check_world_matrices :: (graph: *Scene_Graph) {
    expected: [51] ogpu.Mat4;
    for shape, index: graph.shapes {
        mesh := shape.mesh;
        if !mesh continue;
        parent := graph.scene.world_matrix;
        for prior: 0..index - 1 {
            if mesh.parent == *graph.shapes[prior].mesh.transform parent = expected[prior];
        }
        local := ogpu.mat4_compose(mesh.position, mesh.quaternion, mesh.scale);
        for column: 0..3 {
            for row: 0..3 {
                value: float;
                for term: 0..3 value += parent.values[term * 4 + row] * local.values[column * 4 + term];
                expected[index].values[column * 4 + row] = value;
                sgcheck(abs(value - mesh.world_matrix.values[column * 4 + row]) < 1.0e-5,
                        "shape-% world matrix differs at %, %", index, column, row);
            }
        }
    }
    records: [51] Scene_Reference_Record;
    for shape, index: graph.shapes {
        record := *records[index];
        mesh := shape.mesh;
        record.cube = ifx mesh.geometry == *graph.box then 1 else 0;
        record.parent = -1;
        for prior: 0..index - 1 {
            if mesh.parent == *graph.shapes[prior].mesh.transform record.parent = cast(s32) prior;
        }
        record.position = mesh.position;
        record.scale = mesh.scale.x;
        record.speed = shape.speed;
        record.world = mesh.world_matrix.values;
    }
    sgcheck(write_entire_file(scene_smoke_path("ogpu_scenegraph_fixture.bin"), records.data, size_of(Scene_Reference_Record) * 51),
            "could not write upstream comparison fixture");
}

Scene_Reference_Record :: struct {
    cube: u32;
    parent: s32;
    position: ogpu.Vec3;
    scale: float;
    speed: float;
    world: [16] float;
}

scene_smoke_path :: (filename: string) -> string {
    return tprint("%1%2", path_strip_filename(get_path_of_running_executable()), filename);
}

check_image :: (pixels: [] u8, width, height: s32) {
    if !sgcheck(pixels.count == cast(s64) width * height * 4, "readback byte count differs") return;
    white, orange, opaque: s64;
    for index: 0..pixels.count / 4 - 1 {
        pixel := pixels.data + index * 4;
        if pixel[0] == 255 && pixel[1] == 255 && pixel[2] == 255 white += 1;
        if pixel[0] > pixel[1] + 10 && pixel[0] > pixel[2] + 10 orange += 1;
        if pixel[3] == 255 opaque += 1;
    }
    sgcheck(white > pixels.count / 8 && orange > 100 && opaque == pixels.count / 4,
            "image lacks opaque white background/orange silhouette: white %, orange %, opaque %", white, orange, opaque);
}
