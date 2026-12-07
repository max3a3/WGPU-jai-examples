// SortTransparency.js client: 50 overlapping subdivided leaves sharing one geometry, shader,
// texture and tinted material. `transparent = true` puts every leaf in the renderer's
// far-to-near transparent bucket; depth writes are disabled so farther leaves still contribute.

#import "Basic";
#import "Math";
#import "Extensions/Assets";
#import "Extensions/WebGPU";

TRANSPARENCY_LEAF_COUNT :: 50;
TRANSPARENCY_SHADER_ASSET :: "assets/ogpu/sorttransparency/sorttransparency.wgsl";
TRANSPARENCY_IMAGE_ASSET :: "assets/ogpu/sorttransparency/leaf.jpg";
TRANSPARENCY_TINT :: ogpu.Vec3.{ 1.0, 194.0 / 255.0, 25.0 / 255.0 };

Leaf_Resources :: struct {
    uniforms: ogpu.Uniform_Buffer;
    textureSampler: ogpu.Sampler;
    tMap: ogpu.Texture_View;
}

Leaf :: struct {
    mesh: *ogpu.Mesh;
    speed: float;
}

Sort_Transparency :: struct {
    renderer: ogpu.Renderer;
    camera: ogpu.Camera;
    orbit: ogpu.Orbit;
    scene: ogpu.Transform;

    geometry: ogpu.Geometry;
    shader: ogpu.Shader;
    texture: ogpu.Texture;
    sampler: ogpu.Sampler;
    tint: ogpu.Uniform_Buffer;
    group: ogpu.Bind_Group;

    leaves: [..]Leaf;

    resize_width, resize_height: s32;
    suspended := true;
    updates: u64;
}

// Caller owns stable storage and calls `deinit` even when initialization fails.
init :: (client: *Sort_Transparency, options: ogpu.Renderer_Options, width, height: s32,
         seed: u32,
         shader_path := TRANSPARENCY_SHADER_ASSET,
         image_path := TRANSPARENCY_IMAGE_ASSET,
         shader_source := "",
         image_pixels: [] u8 = .[],
         image_width: s32 = 0,
         image_height: s32 = 0) -> bool {
    client.* = .{};
    if !ogpu.init_renderer(*client.renderer, options) return false;
    ogpu.renderer_set_clear_color(*client.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;
    ogpu.init_camera(*client.camera, .{ aspect = aspect, fov_degrees = 35, near = 0.1, far = 100 });
    ogpu.set_position(*client.camera.transform, .{ 0, 0, 7 });
    ogpu.init_orbit(*client.orbit, *client.camera);

    ogpu.init_transform(*client.scene);

    success: bool;
    client.geometry, success = ogpu.create_plane(*client.renderer.gpu, .{
        width = 1, depth = 1, subdivisions_width = 10, subdivisions_depth = 10,
    });
    if !success return false;

    code := shader_source;
    shader_bytes: [] u8;

    if !code.count {
        shader_loaded: bool;
        shader_bytes, shader_loaded = load_asset(shader_path);
        if !shader_loaded || shader_bytes.count == 0 {
            log_error("OGPU Transparency: missing shader '%'", shader_path);
            return false;
        }
        code = cast(string) shader_bytes;
    }

    defer array_free(shader_bytes);

    if !ogpu.init_shader(*client.shader, *client.renderer.gpu, .{
        label = "sort-transparency-shader",
        code = code,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }) return false;

    // The retained leaf shader is part of the contract; reject an override with other slots.
    if !shader_ok(*client.shader) {
        log_error("OGPU Transparency: the shader interface does not match the leaf contract");
        return false;
    }

    if image_pixels.count {
        if image_width <= 0 || image_height <= 0 ||
           image_pixels.count != cast(s64) image_width * image_height * 4 {
            log_error("OGPU Transparency: the override image size does not match its pixels");
            return false;
        }
        client.texture, success = ogpu.create_texture_rgba8(*client.renderer.gpu, image_width,
                                                            image_height, image_pixels,
                                                            "leaf-texture");
        if !success return false;
    } else {
        image, image_ok := support.load_rgba8(image_path);
        if !image_ok return false;
        defer support.free_rgba8(*image);

        client.texture, success = ogpu.create_texture_rgba8(*client.renderer.gpu, image.width,
                                                            image.height, image.pixels,
                                                            "leaf-texture");
        if !success return false;
    }

    client.sampler, success = ogpu.create_sampler(*client.renderer.gpu, "leaf-sampler",
                                                  .Linear, .Linear);
    if !success return false;

    client.tint, success = ogpu.create_uniform_buffer(*client.renderer.gpu, 16);
    if !success return false;
    if !write_tint(*client.renderer.gpu, *client.tint, TRANSPARENCY_TINT) return false;

    client.group, success = ogpu.create_bind_group(*client.shader, 0, Leaf_Resources.{
        uniforms = client.tint,
        textureSampler = client.sampler,
        tMap = client.texture.view,
    });
    if !success return false;

    rng := seed;
    for index: 0..TRANSPARENCY_LEAF_COUNT - 1 {
        if !add_seeded_leaf(client, *rng, index) return false;
    }

    return handle_resize(client, width, height);
}

// One source sample: seven draws in source order, then one mesh with the shared resources.
add_seeded_leaf :: (client: *Sort_Transparency, rng: *u32, index: s64) -> bool {
    x := (next_random(rng) - 0.5) * 3.0;
    y := (next_random(rng) - 0.5) * 6.0;
    z := (next_random(rng) - 0.5) * 3.0;
    rotation_y := (next_random(rng) - 0.5) * 6.28;
    rotation_z := (next_random(rng) - 0.5) * 6.28;
    scale := 0.2 + next_random(rng) * 0.5;
    speed := 0.2 + next_random(rng) * 1.5;

    return add_leaf(client, tprint("leaf-%", index), .{ x, y, z },
                    ogpu.Euler_Angles.{ 0, rotation_y, rotation_z },
                    .{ scale, scale, scale }, speed);
}

add_leaf :: (client: *Sort_Transparency, label: string, position: ogpu.Vec3,
             rotation: ogpu.Euler_Angles, scale: ogpu.Vec3, speed: float) -> bool {
    mesh, mesh_ok := ogpu.create_mesh(.{
        label = label,
        geometry = *client.geometry,
        shader = *client.shader,
        state = .{
            transparent = true,
            depth_write = false,
            depth_test = true,
            cull_mode = .None,
        },
    });
    if !mesh_ok return false;

    mesh.bind_groups[0] = client.group;
    ogpu.set_position(*mesh.transform, position);
    ogpu.set_rotation(*mesh.transform, rotation);
    ogpu.set_scale(*mesh.transform, scale);

    if !ogpu.set_parent(*mesh.transform, *client.scene) {
        ogpu.destroy_mesh(mesh);
        return false;
    }

    array_add(*client.leaves, Leaf.{ mesh = mesh, speed = speed });
    return true;
}

// Reference update order: every leaf increments first, then the root, then Orbit, then the draw.
update :: (client: *Sort_Transparency, target: *ogpu.Offscreen_Target = null) -> ogpu.Render_Status {
    if client.suspended return .SUSPENDED;

    for *leaf: client.leaves {
        rotation := ogpu.get_euler(*leaf.mesh.transform);
        ogpu.set_rotation(*leaf.mesh.transform, rotation.x, rotation.y + 0.05, rotation.z + 0.05);

        position := leaf.mesh.transform.position;
        y := position.y - 0.02 * leaf.speed;
        if y < -3.0 y += 6.0;
        ogpu.set_position(*leaf.mesh.transform, .{ position.x, y, position.z });
    }

    root_rotation := ogpu.get_euler(*client.scene);
    ogpu.set_rotation(*client.scene, root_rotation.x, root_rotation.y + 0.015, root_rotation.z);

    ogpu.update_orbit(*client.orbit);

    status: ogpu.Render_Status;
    if target {
        status = ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera,
                                            target);
    } else {
        status = ogpu.renderer_frame(*client.renderer, *client.scene, *client.camera);
    }

    if status != .DRAWN return status;
    if client.renderer.pipelines.failures != 0 return .FAILED;

    client.updates += 1;
    return .DRAWN;
}

handle_resize :: (client: *Sort_Transparency, width, height: s32) -> bool {
    client.suspended = width <= 0 || height <= 0;
    if client.suspended return true;
    if width == client.resize_width && height == client.resize_height return true;

    client.resize_width = width;
    client.resize_height = height;
    client.camera.aspect = cast(float) width / cast(float) height;
    ogpu.update_projection_matrix(*client.camera);

    return ogpu.renderer_resize(*client.renderer, width, height);
}

deinit :: (client: *Sort_Transparency) {
    for *leaf: client.leaves ogpu.destroy_mesh(leaf.mesh);

    ogpu.destroy_bind_group(*client.group);
    ogpu.destroy_uniform_buffer(*client.tint);
    ogpu.destroy_texture(*client.texture);
    ogpu.destroy_sampler(*client.sampler);
    ogpu.clear_pipeline_registry(*client.renderer.pipelines);
    ogpu.destroy_shader(*client.shader);
    ogpu.destroy_geometry(*client.geometry);
    ogpu.deinit_transform(*client.scene);
    ogpu.deinit_camera(*client.camera);
    ogpu.destroy_renderer(*client.renderer);

    array_free(client.leaves);
    client.* = .{};
}

// xorshift32 in [0, 1); seeded once at interactive startup and fixed by the smoke.
next_random :: (state: *u32) -> float {
    x := state.*;
    x ^= (x << 13);
    x ^= (x >> 17);
    x ^= (x << 5);
    state.* = x;
    return cast(float) (x & 0x00FF_FFFF) / 16_777_216.0;
}

// The tint record is a vec3f followed by four padding bytes.
tint_bytes :: (color: ogpu.Vec3) -> bytes: [16] u8 {
    memcpy(bytes.data + 0, *color.x, 4);
    memcpy(bytes.data + 4, *color.y, 4);
    memcpy(bytes.data + 8, *color.z, 4);
    return bytes;
}

write_tint :: (gpu: *ogpu.GPU_Context, uniform: *ogpu.Uniform_Buffer, color: ogpu.Vec3) -> bool {
    bytes := tint_bytes(color);
    return ogpu.write_uniform_buffer(gpu, uniform, bytes);
}

// Reflection contract: one fragment-visible vec3 uniform, a filtering sampler and a 2D texture in
// group 0 at bindings 0, 1 and 2, with a 16-byte uniform record.
shader_ok :: (shader: *ogpu.Shader) -> bool {
    if !shader.alive return false;

    if shader.user_groups[0] == null || shader.user_groups[1] != null ||
       shader.user_groups[2] != null || shader.user_groups[3] != null return false;

    saw_uniform := false;
    saw_sampler := false;
    saw_texture := false;

    for binding: shader.bindings {
        if binding.group != 0 continue;

        if binding.name == "uniforms" && binding.binding == 0 {
            if binding.resource_kind != .BUFFER || binding.buffer_kind != .UNIFORM ||
               binding.min_size != 16 || binding.visibility != .Fragment return false;

            record: ogpu.tgpu.Uniform_Record;
            for reflected: shader.reflection.bindings {
                if reflected.group == 0 && reflected.binding == 0 &&
                   reflected.name == "uniforms" record = reflected.record;
            }
            if record.field_count != 1 || record.stride != 16 ||
               record.fields[0].name != "color" ||
               record.fields[0].kind != .VEC3F || record.fields[0].offset != 0 return false;
            saw_uniform = true;
        } else if binding.name == "textureSampler" && binding.binding == 1 {
            if binding.resource_kind != .SAMPLER || binding.visibility != .Fragment return false;
            saw_sampler = true;
        } else if binding.name == "tMap" && binding.binding == 2 {
            if binding.resource_kind != .TEXTURE_2D || binding.visibility != .Fragment return false;
            saw_texture = true;
        } else {
            return false;
        }
    }

    return saw_uniform && saw_sampler && saw_texture;
}

TRANSPARENCY_FALLBACK_SEED :: 0x9E37_79B9;

// Reduces a monotonic millisecond count to u32 without trapping; zero keeps the fallback.
transparency_seed_from_ms :: (now_ms: u64) -> u32 {
    seed := cast(u32) (now_ms & 0xFFFF_FFFF);
    if seed == 0 return TRANSPARENCY_FALLBACK_SEED;
    return seed;
}
