// InstancingPicking.js client: 20 animated cubes drawn as one indexed instanced draw, with a
// compute pass that casts the cursor ray against every instance and writes a 0/1 hit flag.
//
// Procedure order mirrors the JS constructor/init/handleMove/update/handleResize. The client keeps
// a stable address: camera/Orbit, mesh/geometry/shader and borrowed storage views point at it.

#import "Basic";
#import "Extensions/Assets";
ogpu :: #import "OGPU";

INSTANCING_RENDER_ASSET :: "assets/ogpu/instancingpicking/instances.wgsl";
INSTANCING_COMPUTE_ASSET :: "assets/ogpu/instancingpicking/picking.wgsl";
INSTANCE_COUNT :: 20;
BOX_SIZE :: 0.2;
PICK_WORKGROUP_SIZE :: 64;

Compute_Resources :: struct {
    uniforms: ogpu.Uniform_Buffer;
    offsets: ogpu.Storage_Buffer;
    randoms: ogpu.Storage_Buffer;
    hits: ogpu.Storage_Buffer;
}

Render_Resources :: struct {
    hits: ogpu.Storage_Buffer;
}

// Matches picking.wgsl's Uniforms: vec3 at 0, vec3 at 16, f32 at 28.
Pick_Uniforms :: struct {
    ray_origin: ogpu.Vec3;
    pad: float;
    ray_dir: ogpu.Vec3;
    half_size: float;
}

Instancing_Picking :: struct {
    renderer: ogpu.Renderer;
    camera: ogpu.Camera;
    orbit: ogpu.Orbit;
    scene: ogpu.Transform;
    geometry: ogpu.Geometry;
    shader: ogpu.Shader;
    mesh: *ogpu.Mesh;
    kernel: ogpu.Compute_Kernel;
    pick_uniforms: ogpu.Uniform_Buffer;
    hits: ogpu.Storage_Buffer;
    offsets: ogpu.Storage_Buffer;
    randoms: ogpu.Storage_Buffer;
    pick_workgroups: u32;
    // Client-local cursor in pixels; converted against the current drawable each frame.
    cursor_x, cursor_y: float;
    has_cursor: bool;
    ndc_x, ndc_y: float = -2.0;
    // Cursor and extent share units: client pixels for a surface frame, target pixels offscreen.
    client_width, client_height: s32;
    pick_width, pick_height: s32;
    resize_width, resize_height: s32;
    pick_uploads: u64;
    random_state: u32;
    suspended := true;
    updates: u64;
}

// Caller owns stable storage and calls `deinit` even when initialization fails. Pass fixed records
// (20 each) for deterministic smoke runs; empty arrays generate seeded random records.
init :: (client: *Instancing_Picking, options: ogpu.Renderer_Options, width, height: s32,
         seed: u32 = 36, fixture_offsets: [] ogpu.Vec4 = .[],
         fixture_randoms: [] ogpu.Vec4 = .[],
         render_path := INSTANCING_RENDER_ASSET,
         compute_path := INSTANCING_COMPUTE_ASSET) -> bool {
    client.* = .{};
    client.random_state = seed;
    assert(size_of(Pick_Uniforms) == 32 && pick_uniform_layout_ok(),
           "pick uniform host layout must match WGSL");

    if fixture_offsets.count != 0 || fixture_randoms.count != 0 {
        if fixture_offsets.count != INSTANCE_COUNT || fixture_randoms.count != INSTANCE_COUNT {
            log_error("OGPU Instancing Picking: fixtures need 0 or % offset and random records, got % and %",
                      INSTANCE_COUNT, fixture_offsets.count, fixture_randoms.count);
            return false;
        }
    }

    if !ogpu.init_renderer(*client.renderer, options) return false;
    ogpu.renderer_set_clear_color(*client.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;
    ogpu.init_camera(*client.camera, .{ aspect = aspect, fov_degrees = 15 });
    ogpu.set_position(*client.camera.transform, .{ 0, 0, 15 });
    ogpu.look_at(*client.camera, .{});
    ogpu.init_orbit(*client.orbit, *client.camera);

    ogpu.init_transform(*client.scene);

    offset_floats: [..] float;
    random_floats: [..] float;
    defer array_free(offset_floats);
    defer array_free(random_floats);
    array_resize(*offset_floats, INSTANCE_COUNT * 4, initialize = true);
    array_resize(*random_floats, INSTANCE_COUNT * 4, initialize = true);

    for index: 0..INSTANCE_COUNT - 1 {
        if fixture_offsets.count == INSTANCE_COUNT {
            offset_floats[index * 4 + 0] = fixture_offsets[index].x;
            offset_floats[index * 4 + 1] = fixture_offsets[index].y;
            offset_floats[index * 4 + 2] = fixture_offsets[index].z;
            random_floats[index * 4 + 0] = fixture_randoms[index].x;
            random_floats[index * 4 + 1] = fixture_randoms[index].y;
            random_floats[index * 4 + 2] = fixture_randoms[index].z;
        } else {
            offset_floats[index * 4 + 0] = pick_random(client) * 2.0 - 1.0;
            offset_floats[index * 4 + 1] = pick_random(client) * 2.0 - 1.0;
            offset_floats[index * 4 + 2] = pick_random(client) * 2.0 - 1.0;
            random_floats[index * 4 + 0] = pick_random(client);
            random_floats[index * 4 + 1] = pick_random(client);
            random_floats[index * 4 + 2] = pick_random(client);
        }
    }

    geometry_ok: bool;
    client.geometry, geometry_ok = ogpu.create_box(*client.renderer.gpu, .{
        size = BOX_SIZE,
        instance_attributes = .[
            .{ location = 3, format = .Float32x4, components = 4, data = float_bytes_view(offset_floats) },
            .{ location = 4, format = .Float32x4, components = 4, data = float_bytes_view(random_floats) },
        ],
    });
    if !geometry_ok return false;

    // The geometry owns the instance streams; the picker borrows them as compute storage inputs.
    offset_buffer, offset_bytes, offset_stride, offset_found := ogpu.geometry_instance_stream(*client.geometry, 0);
    random_buffer, random_bytes, random_stride, random_found := ogpu.geometry_instance_stream(*client.geometry, 1);
    if !offset_found || !random_found {
        log_error("OGPU Instancing Picking: geometry lacks its two instance streams");
        return false;
    }
    client.offsets = ogpu.borrow_storage_buffer(*client.renderer.gpu, offset_buffer, offset_bytes);
    client.randoms = ogpu.borrow_storage_buffer(*client.renderer.gpu, random_buffer, random_bytes);

    hits_ok: bool;
    client.hits, hits_ok = ogpu.create_storage_buffer(*client.renderer.gpu, INSTANCE_COUNT * 4,
                                                       .Storage | .CopySrc, "hit-data");
    if !hits_ok return false;

    // The kernel bounds lanes by the hit slots, so both inputs must cover exactly that count.
    if offset_stride != 16 || random_stride != 16 || offset_bytes != random_bytes ||
       offset_bytes / 16 != INSTANCE_COUNT || client.hits.byte_size != INSTANCE_COUNT * 4 {
        log_error("OGPU Instancing Picking: instance streams and hit slots disagree on the count");
        return false;
    }

    uniform_ok: bool;
    client.pick_uniforms, uniform_ok = ogpu.create_uniform_buffer(*client.renderer.gpu, 32);
    if !uniform_ok return false;

    render_bytes, render_loaded := load_asset(render_path);
    defer array_free(render_bytes);
    if !render_loaded || render_bytes.count == 0 {
        log_error("OGPU Instancing Picking: missing shader '%'", render_path);
        return false;
    }
    if !ogpu.init_shader(*client.shader, *client.renderer.gpu, .{
        label = "instancing-picking-shader",
        code = cast(string) render_bytes,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }) return false;

    compute_bytes, compute_loaded := load_asset(compute_path);
    defer array_free(compute_bytes);
    if !compute_loaded || compute_bytes.count == 0 {
        log_error("OGPU Instancing Picking: missing compute shader '%'", compute_path);
        return false;
    }
    if !ogpu.init_compute_kernel(*client.kernel, *client.renderer.gpu, .{
        label = "picking-compute",
        code = cast(string) compute_bytes,
        entry = "pick",
        cache = *client.renderer.layout_cache,
    }, Compute_Resources.{
        uniforms = client.pick_uniforms,
        offsets = client.offsets,
        randoms = client.randoms,
        hits = client.hits,
    }) return false;

    mesh_ok: bool;
    client.mesh, mesh_ok = ogpu.create_mesh(.{
        label = "cubes", geometry = *client.geometry, shader = *client.shader,
    });
    if !mesh_ok return false;
    if !ogpu.set_parent(*client.mesh.transform, *client.scene) return false;

    group, group_ok := ogpu.create_bind_group(*client.shader, 0, Render_Resources.{ hits = client.hits });
    if !group_ok return false;
    client.mesh.bind_groups[0] = group;

    client.pick_workgroups = cast(u32) ((INSTANCE_COUNT + PICK_WORKGROUP_SIZE - 1) / PICK_WORKGROUP_SIZE);

    return handle_resize(client, width, height);
}

// Reference order: pick with the current camera pose, render, then apply pending Orbit changes.
// The pick itself runs inside the renderer's pre-render callback, so a skipped acquire costs no
// upload or dispatch and the ray uses the matrices the renderer just prepared.
update :: (client: *Instancing_Picking, target: *ogpu.Offscreen_Target = null) -> ogpu.Render_Status {
    if client.suspended return .SUSPENDED;

    if target {
        client.pick_width = target.width;
        client.pick_height = target.height;
    } else {
        client.pick_width = client.client_width;
        client.pick_height = client.client_height;
    }

    status: ogpu.Render_Status;
    if target {
        status = ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, target,
                                            pick_pre_render, client);
    } else {
        status = ogpu.renderer_frame(*client.renderer, *client.scene, *client.camera,
                                     pick_pre_render, client);
    }

    if status != .DRAWN return status;
    if client.renderer.pipelines.failures != 0 return .FAILED;

    ogpu.update_orbit(*client.orbit);
    client.updates += 1;
    return .DRAWN;
}

handle_move :: (client: *Instancing_Picking, x, y: float) {
    client.cursor_x = x;
    client.cursor_y = y;
    client.has_cursor = true;
}

// The window owner measures the client extent in pointer units, matching pointer event positions.
// The renderer keeps physical pixels for projection aspect and attachments.
handle_client_size :: (client: *Instancing_Picking, width, height: s32) {
    client.client_width = width;
    client.client_height = height;
}

// Main refreshes the surface before passing its current physical dimensions here. Projection and
// the depth attachment only change when the physical extent does.
handle_resize :: (client: *Instancing_Picking, width, height: s32) -> bool {
    client.suspended = width <= 0 || height <= 0;
    if client.suspended return true;
    if width == client.resize_width && height == client.resize_height return true;
    client.resize_width = width;
    client.resize_height = height;
    client.camera.aspect = cast(float) width / cast(float) height;
    ogpu.update_projection_matrix(*client.camera);
    return ogpu.renderer_resize(*client.renderer, width, height);
}

write_pick_uniforms :: (client: *Instancing_Picking, origin, direction: ogpu.Vec3) -> bool {
    pick := Pick_Uniforms.{
        ray_origin = origin,
        pad = 0,
        ray_dir = direction,
        half_size = BOX_SIZE * 0.5,
    };
    if !ogpu.write_uniform_buffer(*client.renderer.gpu, *client.pick_uniforms, struct_bytes(*pick))
        return false;
    client.pick_uploads += 1;
    return true;
}

deinit :: (client: *Instancing_Picking) {
    if client.mesh {
        ogpu.destroy_bind_group(*client.mesh.bind_groups[0]);
        ogpu.destroy_mesh(client.mesh);
    }
    ogpu.destroy_compute_kernel(*client.kernel);
    ogpu.clear_pipeline_registry(*client.renderer.pipelines);
    ogpu.destroy_shader(*client.shader);
    ogpu.destroy_geometry(*client.geometry);
    ogpu.destroy_storage_buffer(*client.hits);
    ogpu.destroy_storage_buffer(*client.offsets);
    ogpu.destroy_storage_buffer(*client.randoms);
    ogpu.destroy_uniform_buffer(*client.pick_uniforms);
    ogpu.deinit_transform(*client.scene);
    ogpu.deinit_camera(*client.camera);
    ogpu.destroy_renderer(*client.renderer);
    client.* = .{};
}

// Shared with the smoke fixture builder: a float slice viewed as upload bytes.
float_bytes_view :: (values: [] float) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) values.data;
    bytes.count = values.count * 4;
    return bytes;
}

// Client cursor pixels to clip NDC. Cursor and extent must be in the same units, so 1x and 2x
// surface scales map identically; false when the extent is unusable.
cursor_ndc :: (cursor_x, cursor_y: float, width, height: s32) -> x: float, y: float, valid: bool {
    if width <= 0 || height <= 0 return 0, 0, false;
    return 2.0 * cursor_x / cast(float) width - 1.0,
           1.0 - 2.0 * cursor_y / cast(float) height,
           true;
}

// The frame callback: recast from the prepared camera pose, upload the pick uniform and dispatch.
// Module-scoped so the smoke can drive the same path.
pick_pre_render :: (encoder: WGPUCommandEncoder, userdata: *void) -> bool {
    client := cast(*Instancing_Picking) userdata;
    // The renderer prepared the camera matrices for this frame before calling here.
    width := client.pick_width;
    height := client.pick_height;

    if client.has_cursor {
        x, y, valid := cursor_ndc(client.cursor_x, client.cursor_y, width, height);
        if valid {
            client.ndc_x = x;
            client.ndc_y = y;
        }
    }

    ray := ogpu.cast_mouse_ray(*client.camera, client.ndc_x, client.ndc_y);
    if !write_pick_uniforms(client, ray.origin, ray.direction) return false;

    pass_desc: WGPUComputePassDescriptor;
    pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);
    if !pass {
        log_error("OGPU Instancing Picking: could not begin the pick pass");
        return false;
    }

    dispatched := ogpu.compute_kernel_dispatch(*client.kernel, pass, client.pick_workgroups);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    return dispatched;
}

#scope_file

// A reproducible local distribution; Math.random has no portable seed contract.
pick_random :: (client: *Instancing_Picking) -> float {
    client.random_state = cast(u32) ((cast(u64) client.random_state * 1_664_525 + 1_013_904_223) & 0xffff_ffff);
    return cast(float) (client.random_state >> 8) / 16_777_216.0;
}

struct_bytes :: (data: *$T) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) data;
    bytes.count = size_of(T);
    return bytes;
}

// The shader's uniform offsets: vec3 at 0, vec3 at 16, f32 at 28, inside a 32-byte block.
pick_uniform_layout_ok :: () -> bool {
    info := type_info(Pick_Uniforms);

    if !info || info.type != .STRUCT return false;

    members := cast(*Type_Info_Struct) info;
    return members.members[1].offset_in_bytes == 12 &&
           members.members[2].offset_in_bytes == 16 &&
           members.members[3].offset_in_bytes == 28;
}
