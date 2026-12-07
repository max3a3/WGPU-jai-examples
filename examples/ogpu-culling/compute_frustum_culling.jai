// ComputeFrustumCulling.js client: a static 20x20 forest is culled on the GPU against the demo
// camera's six frustum planes. Survivors are atomic-appended to `visible`; the indirect draw's
// instanceCount is the same atomic. One indirect instanced draw renders the field, then an indexed
// marker rides the demo camera.

#import "Basic";
#import "Math";
#import "Extensions/WebGPU";

#load "load-assets.jai";

CULL_SIZE :: 20;
CULL_NUM :: CULL_SIZE * CULL_SIZE;
CULL_WORKGROUP :: 64;
CULL_DISPATCH :: (CULL_NUM + CULL_WORKGROUP - 1) / CULL_WORKGROUP;
FOREST_VERTEX_COUNT :: 1560;
FOREST_TRIANGLE_COUNT :: 520;
MARKER_VERTEX_COUNT :: 10;
MARKER_INDEX_COUNT :: 24;
CULL_FALLBACK_SEED :: 0x51ED_270B;

bytes_of :: (pointer: *void, count: s64) -> [] u8 {
    return .{ count, cast(*u8) pointer };
}

float_bytes :: (values: [] float) -> [] u8 {
    return bytes_of(values.data, values.count * 4);
}

Cull_Uniforms :: struct {
    planes: [6][4] float32;
    count: u32;
    padding: [3] u32;
}

#assert size_of(Cull_Uniforms) == 112;

cull_uniforms_record :: () -> ogpu.tgpu.Uniform_Record {
    return ogpu.tgpu.uniformRecord("CullUniforms", 112, .[
        ogpu.tgpu.uniformVec4fArray("planes", 0, 6),
        ogpu.tgpu.uniformU32("count", 96),
    ]);
}

Field_Texture_Resources :: struct {
    textureSampler: ogpu.Sampler;
    tMap: ogpu.Texture_View;
}

Field_Instance_Resources :: struct {
    models: ogpu.Storage_Buffer;
    visible: ogpu.Storage_Buffer;
}

Cull_Resources :: struct {
    u: ogpu.Uniform_Buffer;
    spheres: ogpu.Storage_Buffer;
    visible: ogpu.Storage_Buffer;
    args: ogpu.Storage_Buffer;
}

Cull_Client :: struct {
    renderer: ogpu.Renderer;
    viewer: ogpu.Camera;
    orbit: ogpu.Orbit;
    demo: ogpu.Camera;
    scene: ogpu.Transform;
    frustum_transform: ogpu.Transform;

    forest: ogpu.Geometry;
    marker_geometry: ogpu.Geometry;
    field_shader: ogpu.Shader;
    marker_shader: ogpu.Shader;
    texture: ogpu.Texture;
    sampler: ogpu.Sampler;
    field_texture_group: ogpu.Bind_Group;
    field_instance_group: ogpu.Bind_Group;

    models: ogpu.Storage_Buffer;
    spheres: ogpu.Storage_Buffer;
    visible: ogpu.Storage_Buffer;
    args: ogpu.Storage_Buffer;
    cull_uniform: ogpu.Uniform_Buffer;
    cull_kernel: ogpu.Compute_Kernel;

    field_mesh: *ogpu.Mesh;
    marker_mesh: *ogpu.Mesh;

    candidate_count: u32;
    resize_width, resize_height: s32;
    suspended := true;
    updates: u64;
}

cull_seed_from_ms :: (now_ms: u64) -> u32 {
    seed := cast(u32) (now_ms & 0xFFFF_FFFF);
    if seed == 0 return CULL_FALLBACK_SEED;
    return seed;
}

// Caller owns stable storage and calls `deinit` even when initialization fails.
init :: (client: *Cull_Client, options: ogpu.Renderer_Options, width, height: s32,
         seed: u32) -> bool {
    client.* = .{};
    client.candidate_count = CULL_NUM;
    if !ogpu.init_renderer(*client.renderer, options) return false;
    ogpu.renderer_set_clear_color(*client.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;
    ogpu.init_camera(*client.viewer, .{ aspect = aspect, fov_degrees = 45, near = 0.1,
                                        far = 100 });
    ogpu.set_position(*client.viewer.transform, .{ 6, 6, 12 });
    ogpu.look_at(*client.viewer, .{});
    ogpu.init_orbit(*client.orbit, *client.viewer);

    ogpu.init_camera(*client.demo, .{ aspect = 1, fov_degrees = 65, near = 0.1, far = 10 });
    ogpu.init_transform(*client.scene);
    ogpu.init_transform(*client.frustum_transform);
    if !ogpu.set_parent(*client.frustum_transform, *client.scene) return false;

    if !init_field(client, seed) return false;
    if !init_cull(client) return false;
    if !init_marker(client) return false;

    return handle_resize(client, width, height);
}

// --- Field ---------------------------------------------------------------------------------

init_field :: (client: *Cull_Client, seed: u32) -> bool {
    forest, loaded := load_forest();
    defer free_forest(*forest);
    if !loaded return false;

    if forest.position.count % 3 != 0 || forest.uv.count % 2 != 0 ||
       forest.position.count / 3 != FOREST_VERTEX_COUNT ||
       forest.uv.count / 2 != FOREST_VERTEX_COUNT ||
       forest.position.count / 9 != FOREST_TRIANGLE_COUNT {
        log_error("OGPU Culling: forest has %, % and % values", forest.position.count,
                  forest.normal.count, forest.uv.count);
        return false;
    }

    for value: forest.position if !is_finite(value) return false;
    for value: forest.uv if !is_finite(value) return false;

    positions := float_bytes(forest.position);
    uvs := float_bytes(forest.uv);

    success: bool;
    client.forest, success = ogpu.create_geometry(*client.renderer.gpu, .[
        .{ location = 0, format = .Float32x3, components = 3, data = positions },
        .{ location = 1, format = .Float32x2, components = 2, data = uvs },
    ]);
    if !success return false;

    // Baked model matrices and world bounding spheres, in row-major grid order.
    models: [] u8;
    model_floats: [] float32;
    array_resize(*model_floats, CULL_NUM * 16);
    models.data = cast(*u8) model_floats.data;
    models.count = cast(s64) CULL_NUM * 64;

    spheres: [CULL_NUM * 4] float32;
    rng := seed;
    tmp: ogpu.Transform;
    ogpu.init_transform(*tmp);
    defer ogpu.deinit_transform(*tmp);

    for index: 0..CULL_NUM - 1 {
        x := cast(float) (cast(s32) index % CULL_SIZE - CULL_SIZE / 2) * 2.0;
        z := cast(float) (cast(s32) index / CULL_SIZE - CULL_SIZE / 2) * 2.0;
        y := sin(x * 0.5) * sin(z * 0.5) * 0.5;

        ogpu.set_position(*tmp, .{ x, y, z });
        scale := 0.8 + cull_random(*rng) * 0.4;
        rotation := cull_random(*rng) * 2.0 * PI;
        ogpu.set_rotation(*tmp, .{ 0, rotation, 0 });
        ogpu.set_scale(*tmp, .{ scale, scale, scale });
        ogpu.update_matrix(*tmp);

        memcpy(model_floats.data + index * 16, tmp.matrix.values.data, 64);

        center := ogpu.mat4_transform_point(tmp.matrix, client.forest.bounds.center);
        spheres[index * 4 + 0] = center.x;
        spheres[index * 4 + 1] = center.y;
        spheres[index * 4 + 2] = center.z;
        spheres[index * 4 + 3] = client.forest.bounds.radius * ogpu.mat4_max_scale_on_axis(tmp.matrix);
    }

    defer array_free(model_floats);

    client.models, success = ogpu.create_storage_buffer(*client.renderer.gpu, cast(u64) models.count,
                                                         .Storage | .CopyDst, "culling models");
    if !success return false;
    if !ogpu.write_storage_buffer(*client.renderer.gpu, *client.models, models) return false;

    sphere_bytes := bytes_of(spheres.data, CULL_NUM * 4 * 4);
    client.spheres, success = ogpu.create_storage_buffer(*client.renderer.gpu,
                                                         cast(u64) sphere_bytes.count,
                                                         .Storage | .CopyDst | .CopySrc,
                                                         "culling spheres");
    if !success return false;
    if !ogpu.write_storage_buffer(*client.renderer.gpu, *client.spheres, sphere_bytes) return false;

    client.visible, success = ogpu.create_storage_buffer(*client.renderer.gpu,
                                                         cast(u64) (CULL_NUM * 4),
                                                         .Storage | .CopySrc | .CopyDst,
                                                         "culling visible");
    if !success return false;

    args: [4] u32 = .[FOREST_VERTEX_COUNT, 0, 0, 0];
    args_bytes := bytes_of(args.data, 16);
    client.args, success = ogpu.create_storage_buffer(*client.renderer.gpu, 16,
                                                      .Storage | .Indirect | .CopySrc | .CopyDst,
                                                      "culling draw args");
    if !success return false;
    if !ogpu.write_storage_buffer(*client.renderer.gpu, *client.args, args_bytes) return false;

    image, image_ok := support.load_rgba8(FOREST_IMAGE_ASSET);
    if !image_ok return false;
    defer support.free_rgba8(*image);

    client.texture, success = ogpu.create_texture_rgba8(*client.renderer.gpu, image.width,
                                                        image.height, image.pixels,
                                                        "forest texture", mip_levels = 10);
    if !success return false;

    client.sampler, success = ogpu.create_sampler(*client.renderer.gpu, "forest sampler",
                                                  .Linear, .Linear, .Linear, .Repeat, .Repeat,
                                                  .Repeat);
    if !success return false;

    field_source, field_loaded := load_shader(FIELD_SHADER_ASSET);
    defer free(field_source);
    if !field_loaded return false;

    if !ogpu.init_shader(*client.field_shader, *client.renderer.gpu, .{
        label = "compute-frustum-field-shader",
        code = field_source,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }) return false;

    client.field_texture_group, success = ogpu.create_bind_group(*client.field_shader, 0,
                                                                 Field_Texture_Resources.{
        textureSampler = client.sampler,
        tMap = client.texture.view,
    });
    if !success return false;

    client.field_instance_group, success = ogpu.create_bind_group(*client.field_shader, 2,
                                                                  Field_Instance_Resources.{
        models = client.models,
        visible = client.visible,
    });
    if !success return false;

    client.field_mesh, success = ogpu.create_mesh(.{
        label = "tree-field",
        geometry = *client.forest,
        shader = *client.field_shader,
        frustum_culled = false,
        indirect = client.args,
    });
    if !success return false;

    client.field_mesh.bind_groups[0] = client.field_texture_group;
    client.field_mesh.bind_groups[2] = client.field_instance_group;
    if !ogpu.set_parent(*client.field_mesh.transform, *client.scene) return false;

    return true;
}

// --- Cull ----------------------------------------------------------------------------------

init_cull :: (client: *Cull_Client) -> bool {
    source, loaded := load_shader(CULL_SHADER_ASSET);
    defer free(source);
    if !loaded return false;

    success: bool;
    client.cull_uniform, success = ogpu.create_uniform_buffer(*client.renderer.gpu, 112);
    if !success return false;

    if !ogpu.init_compute_kernel(*client.cull_kernel, *client.renderer.gpu, .{
        label = "cull-shader",
        code = source,
        entry = "cull",
        cache = *client.renderer.layout_cache,
    }, Cull_Resources.{
        u = client.cull_uniform,
        spheres = client.spheres,
        visible = client.visible,
        args = client.args,
    }) return false;

    return true;
}

// --- Marker --------------------------------------------------------------------------------

init_marker :: (client: *Cull_Client) -> bool {
    success: bool;
    client.marker_geometry, success = create_marker_geometry(*client.renderer.gpu);
    if !success return false;

    source, loaded := load_shader(MARKER_SHADER_ASSET);
    defer free(source);
    if !loaded return false;

    if !ogpu.init_shader(*client.marker_shader, *client.renderer.gpu, .{
        label = "compute-frustum-marker-shader",
        code = source,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }) return false;

    client.marker_mesh, success = ogpu.create_mesh(.{
        label = "camera-marker",
        geometry = *client.marker_geometry,
        shader = *client.marker_shader,
        state = .{ cull_mode = .None },
        frustum_culled = false,
    });
    if !success return false;

    ogpu.set_rotation(*client.marker_mesh.transform, .{ -PI / 2, PI / 4, 0 });
    if !ogpu.set_parent(*client.marker_mesh.transform, *client.frustum_transform) return false;

    return true;
}

// The upstream open truncated cone: two seam-duplicated rings, slant normals, no caps.
create_marker_geometry :: (gpu: *ogpu.GPU_Context) -> geometry: ogpu.Geometry, success: bool {
    bottom_radius := 0.2;
    top_radius := 0.5;
    height := 0.7;
    radial := 4;
    verts_around := radial + 1;

    positions: [MARKER_VERTEX_COUNT * 3] float32;
    normals: [MARKER_VERTEX_COUNT * 3] float32;
    indices: [MARKER_INDEX_COUNT] u16;

    slant := atan2(bottom_radius - top_radius, height);
    cos_slant := cos(slant);
    sin_slant := sin(slant);

    for ring: 0..1 {
        v := cast(float) ring;
        y := height * v - height / 2.0;
        radius := bottom_radius + (top_radius - bottom_radius) * v;

        for ii: 0..radial {
            angle := cast(float) ii * 2.0 * PI / cast(float) radial;
            sin_angle := sin(angle);
            cos_angle := cos(angle);
            index := ring * verts_around + ii;
            positions[index * 3 + 0] = sin_angle * radius;
            positions[index * 3 + 1] = y;
            positions[index * 3 + 2] = cos_angle * radius;
            normals[index * 3 + 0] = sin_angle * cos_slant;
            normals[index * 3 + 1] = sin_slant;
            normals[index * 3 + 2] = cos_angle * cos_slant;
        }
    }

    for ii: 0..radial - 1 {
        base := ii * 6;
        indices[base + 0] = cast(u16) ii;
        indices[base + 1] = cast(u16) (ii + 1);
        indices[base + 2] = cast(u16) (verts_around + 1 + ii);
        indices[base + 3] = cast(u16) ii;
        indices[base + 4] = cast(u16) (verts_around + 1 + ii);
        indices[base + 5] = cast(u16) (verts_around + ii);
    }

    return ogpu.create_geometry(gpu, .[
        .{ location = 0, format = .Float32x3, components = 3,
           data = bytes_of(positions.data, MARKER_VERTEX_COUNT * 12) },
        .{ location = 1, format = .Float32x3, components = 3,
           data = bytes_of(normals.data, MARKER_VERTEX_COUNT * 12) },
    ], .{ MARKER_INDEX_COUNT, indices.data });
}

// --- Update --------------------------------------------------------------------------------

cull_random :: (state: *u32) -> float {
    x := state.*;
    x ^= (x << 13);
    x ^= (x >> 17);
    x ^= (x << 5);
    state.* = x;
    return cast(float) (x & 0x00FF_FFFF) / 16_777_216.0;
}

camera_path :: (time, y: float) -> ogpu.Vec3 {
    return .{ 4.0 * sin(time), y, 2.0 * sin(time * 2.0) };
}

// The demo pose and frustum are current before the renderer prepares the indirect queue.
update_demo :: (client: *Cull_Client, time: float) {
    eye := camera_path(time, 2);
    target := camera_path(time + 1.0, 1);
    ogpu.set_position(*client.demo.transform, eye);
    ogpu.look_at(*client.demo, target);
    ogpu.update_matrix_world(*client.demo);
    ogpu.update_frustum(*client.demo);

    ogpu.set_position(*client.frustum_transform, eye);
    ogpu.set_quaternion(*client.frustum_transform, client.demo.transform.quaternion);
}

// The frame callback: upload the planes, reset instanceCount, dispatch the cull, then draw.
cull_pre_render :: (encoder: WGPUCommandEncoder, userdata: *void) -> bool {
    client := cast(*Cull_Client) userdata;
    return cull_record(client, encoder);
}

cull_record :: (client: *Cull_Client, encoder: WGPUCommandEncoder) -> bool {
    if client.candidate_count > CULL_NUM {
        log_error("OGPU Culling: % candidates exceed the % allocated spheres",
                  client.candidate_count, CULL_NUM);
        return false;
    }

    // Zero candidates still clear the count word, but skip the plane upload and compute pass.
    if client.candidate_count == 0 {
        wgpuCommandEncoderClearBuffer(encoder, client.args.buffer, 4, 4);
        return true;
    }

    uniforms: Cull_Uniforms;
    uniforms.count = client.candidate_count;
    for plane, index: client.demo.frustum {
        uniforms.planes[index][0] = plane.normal.x;
        uniforms.planes[index][1] = plane.normal.y;
        uniforms.planes[index][2] = plane.normal.z;
        uniforms.planes[index][3] = plane.constant;
    }

    if !ogpu.write_uniform_buffer(*client.renderer.gpu, *client.cull_uniform,
                                  bytes_of(*uniforms, size_of(Cull_Uniforms))) {
        return false;
    }

    wgpuCommandEncoderClearBuffer(encoder, client.args.buffer, 4, 4);

    workgroups := (client.candidate_count + CULL_WORKGROUP - 1) / CULL_WORKGROUP;

    pass_desc: WGPUComputePassDescriptor;
    pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);
    if !pass return false;

    recorded := ogpu.compute_kernel_dispatch(*client.cull_kernel, pass, workgroups);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    return recorded;
}

update :: (client: *Cull_Client, time: float, target: *ogpu.Offscreen_Target = null) ->
        ogpu.Render_Status {
    if client.suspended return .SUSPENDED;

    update_demo(client, time);

    status: ogpu.Render_Status;
    if target {
        status = ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.viewer,
                                            target, cull_pre_render, client,
                                            frustum_cull = false);
    } else {
        status = ogpu.renderer_frame(*client.renderer, *client.scene, *client.viewer,
                                     cull_pre_render, client, frustum_cull = false);
    }

    // Upstream advances the viewer Orbit after the draw.
    ogpu.update_orbit(*client.orbit);

    if status != .DRAWN return status;
    if client.renderer.pipelines.failures != 0 return .FAILED;

    client.updates += 1;
    return .DRAWN;
}

handle_resize :: (client: *Cull_Client, width, height: s32) -> bool {
    client.suspended = width <= 0 || height <= 0;
    if client.suspended return true;
    if width == client.resize_width && height == client.resize_height return true;

    client.resize_width = width;
    client.resize_height = height;
    client.viewer.aspect = cast(float) width / cast(float) height;
    ogpu.update_projection_matrix(*client.viewer);

    return ogpu.renderer_resize(*client.renderer, width, height);
}

deinit :: (client: *Cull_Client) {
    if client.field_mesh {
        ogpu.destroy_mesh(client.field_mesh);
        client.field_mesh = null;
    }
    if client.marker_mesh {
        ogpu.destroy_mesh(client.marker_mesh);
        client.marker_mesh = null;
    }

    ogpu.destroy_bind_group(*client.field_texture_group);
    ogpu.destroy_bind_group(*client.field_instance_group);
    ogpu.destroy_compute_kernel(*client.cull_kernel);
    ogpu.destroy_storage_buffer(*client.args);
    ogpu.destroy_storage_buffer(*client.visible);
    ogpu.destroy_storage_buffer(*client.spheres);
    ogpu.destroy_storage_buffer(*client.models);
    ogpu.destroy_uniform_buffer(*client.cull_uniform);
    ogpu.destroy_texture(*client.texture);
    ogpu.destroy_sampler(*client.sampler);
    ogpu.clear_pipeline_registry(*client.renderer.pipelines);
    ogpu.destroy_shader(*client.marker_shader);
    ogpu.destroy_shader(*client.field_shader);
    ogpu.destroy_geometry(*client.marker_geometry);
    ogpu.destroy_geometry(*client.forest);
    ogpu.deinit_transform(*client.frustum_transform);
    ogpu.deinit_transform(*client.scene);
    ogpu.deinit_camera(*client.demo);
    ogpu.deinit_camera(*client.viewer);
    ogpu.destroy_renderer(*client.renderer);
    client.* = .{};
}
