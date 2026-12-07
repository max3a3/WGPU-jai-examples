// Skinning.js client: the Snout rig is skinned on the GPU every posed frame, the character draws
// from the skin's output storage, and a transparent baked shadow plane darkens the white floor.
//
// Procedure order mirrors the JS constructor/init/update/handleResize. The client keeps a stable
// address: camera/Orbit, meshes, skin, animation and borrowed texture views point at it.

#import "Basic";
#import "Extensions/Assets";
ogpu :: #import "OGPU";
#load "load-assets.jai";

SKINNING_RIG_ASSET :: "assets/ogpu/skinning/snout-rig.json";
SKINNING_ANIM_ASSET :: "assets/ogpu/skinning/snout-anim.json";
SKINNING_COLOR_ASSET :: "assets/ogpu/skinning/snout.jpg";
SKINNING_SHADOW_ASSET :: "assets/ogpu/skinning/snout-shadow.jpg";
SKINNING_RENDER_ASSET :: "assets/ogpu/skinning/skinnedmesh.wgsl";
SKINNING_FLOOR_ASSET :: "assets/ogpu/skinning/shadow.wgsl";
SKINNING_COMPUTE_ASSET :: "assets/ogpu/skin.wgsl";
ANIMATION_LABEL :: "snout-anim";
CHARACTER_SCALE :: 0.01;

Skinning_Options :: struct {
    rig_path := SKINNING_RIG_ASSET;
    anim_path := SKINNING_ANIM_ASSET;
    color_path := SKINNING_COLOR_ASSET;
    shadow_path := SKINNING_SHADOW_ASSET;
    render_path := SKINNING_RENDER_ASSET;
    floor_path := SKINNING_FLOOR_ASSET;
    compute_path := SKINNING_COMPUTE_ASSET;
}

Character_Resources :: struct {
    positionBuffer: ogpu.Storage_Buffer;
    normalBuffer: ogpu.Storage_Buffer;
    textureSampler: ogpu.Sampler;
    tMap: ogpu.Texture_View;
}

Floor_Resources :: struct {
    shadowSampler: ogpu.Sampler;
    tMap: ogpu.Texture_View;
}

Skinning :: struct {
    renderer: ogpu.Renderer;
    camera: ogpu.Camera;
    orbit: ogpu.Orbit;
    scene: ogpu.Transform;
    character: *ogpu.Mesh;
    character_geometry: ogpu.Geometry;
    character_shader: ogpu.Shader;
    floor: *ogpu.Mesh;
    floor_geometry: ogpu.Geometry;
    floor_shader: ogpu.Shader;
    skin: ogpu.Skin;
    animation: ogpu.Animation;
    animation_clip: ogpu.Animation_Clip;
    animation_data: Snout_Anim_File;
    color_texture: ogpu.Texture;
    shadow_texture: ogpu.Texture;
    sampler: ogpu.Sampler;
    client_width, client_height: s32;
    resize_width, resize_height: s32;
    suspended := true;
    updates: u64;
}

// Caller owns stable storage and calls `deinit` even when initialization fails.
init :: (client: *Skinning, options: ogpu.Renderer_Options, width, height: s32,
         assets := Skinning_Options.{}) -> bool {
    client.* = .{};

    if !ogpu.init_renderer(*client.renderer, options) return false;
    ogpu.renderer_set_clear_color(*client.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;
    ogpu.init_camera(*client.camera, .{ aspect = aspect, fov_degrees = 35, near = 0.1, far = 300 });
    ogpu.set_position(*client.camera.transform, .{ 6, 2, 6 });
    ogpu.look_at(*client.camera, .{});
    ogpu.init_orbit(*client.orbit, *client.camera);

    ogpu.init_transform(*client.scene);

    rig, rig_ok := load_snout_rig(assets.rig_path);
    if !rig_ok return false;
    rig_owned := true;
    defer { if rig_owned free_snout_rig(*rig); }

    skin_data := build_skin_data(*rig);
    defer free_skin_data(*skin_data);

    compute_bytes, compute_loaded := load_asset(assets.compute_path);
    defer array_free(compute_bytes);
    if !compute_loaded || !ogpu.init_skin(*client.skin, *client.renderer.gpu, .{
        label = "snout",
        data = *skin_data,
        code = cast(string) compute_bytes,
        cache = *client.renderer.layout_cache,
    }) return false;

    geometry_ok: bool;
    client.character_geometry, geometry_ok = ogpu.create_geometry(*client.renderer.gpu, .[
        .{ location = 0, format = .Float32x3, components = 3, data = float_bytes_view(rig.position) },
        .{ location = 1, format = .Float32x3, components = 3, data = float_bytes_view(rig.normal) },
        .{ location = 2, format = .Float32x2, components = 2, data = float_bytes_view(rig.uv) },
    ]);
    if !geometry_ok return false;

    animation, animation_ok := load_snout_animation(assets.anim_path);
    if !animation_ok return false;
    client.animation_data = animation;

    client.animation_clip = build_animation_clip(*client.animation_data);
    if !ogpu.init_animation(*client.animation, .{
        label = ANIMATION_LABEL,
        clip = *client.animation_clip,
        transforms = client.skin.bones,
    }) return false;
    ogpu.animation_set_fps(*client.animation, 1.0);
    ogpu.skin_add_animation(*client.skin, *client.animation);

    free_snout_rig(*rig);
    rig_owned = false;

    color_image, color_ok := support.load_rgba8(assets.color_path);
    if !color_ok return false;
    defer support.free_rgba8(*color_image);
    texture_ok: bool;
    client.color_texture, texture_ok = ogpu.create_texture_rgba8(*client.renderer.gpu,
        color_image.width, color_image.height, color_image.pixels, "snout colour");
    if !texture_ok return false;

    shadow_image, shadow_ok := support.load_rgba8(assets.shadow_path);
    if !shadow_ok return false;
    defer support.free_rgba8(*shadow_image);
    client.shadow_texture, texture_ok = ogpu.create_texture_rgba8(*client.renderer.gpu,
        shadow_image.width, shadow_image.height, shadow_image.pixels, "snout shadow");
    if !texture_ok return false;

    sampler_ok: bool;
    client.sampler, sampler_ok = ogpu.create_sampler(*client.renderer.gpu, "snout sampler");
    if !sampler_ok return false;

    render_bytes, render_loaded := load_asset(assets.render_path);
    defer array_free(render_bytes);
    if !render_loaded || !init_character_shader(client, render_bytes) return false;

    floor_bytes, floor_loaded := load_asset(assets.floor_path);
    defer array_free(floor_bytes);
    if !floor_loaded || !init_floor(client, floor_bytes) return false;

    if !init_meshes(client) return false;

    return handle_resize(client, width, height);
}

// Advances the clip, then draws. The skin applies the new pose inside the frame callback so the
// compute and render share one submission; only a drawn frame commits it.
update :: (client: *Skinning, target: *ogpu.Offscreen_Target = null) -> ogpu.Render_Status {
    if client.suspended return .SUSPENDED;

    fps, fps_ok := ogpu.animation_fps(*client.animation);
    if fps_ok client.animation.elapsed += client.renderer.delta_time * fps * 10.0;

    status: ogpu.Render_Status;
    if target {
        status = ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, target,
                                            skin_pre_render, client);
    } else {
        status = ogpu.renderer_frame(*client.renderer, *client.scene, *client.camera,
                                     skin_pre_render, client);
    }

    if status != .DRAWN return status;
    if client.renderer.pipelines.failures != 0 return .FAILED;

    if ogpu.skin_recording_pending(*client.skin) ogpu.skin_commit(*client.skin);
    ogpu.update_orbit(*client.orbit);
    client.updates += 1;

    return .DRAWN;
}

// Client extent in pointer units; the renderer keeps physical pixels for aspect and attachments.
handle_client_size :: (client: *Skinning, width, height: s32) {
    client.client_width = width;
    client.client_height = height;
}

// Projection and depth only change when the physical extent does.
handle_resize :: (client: *Skinning, width, height: s32) -> bool {
    client.suspended = width <= 0 || height <= 0;
    if client.suspended return true;
    if width == client.resize_width && height == client.resize_height return true;
    client.resize_width = width;
    client.resize_height = height;
    client.camera.aspect = cast(float) width / cast(float) height;
    ogpu.update_projection_matrix(*client.camera);
    return ogpu.renderer_resize(*client.renderer, width, height);
}

deinit :: (client: *Skinning) {
    if client.character {
        ogpu.destroy_bind_group(*client.character.bind_groups[0]);
        ogpu.destroy_mesh(client.character);
    }
    if client.floor {
        ogpu.destroy_bind_group(*client.floor.bind_groups[0]);
        ogpu.destroy_mesh(client.floor);
    }

    ogpu.destroy_skin(*client.skin);
    ogpu.destroy_animation(*client.animation);
    free_animation_clip(*client.animation_clip);
    free_snout_animation(*client.animation_data);
    ogpu.destroy_texture(*client.color_texture);
    ogpu.destroy_texture(*client.shadow_texture);
    ogpu.destroy_sampler(*client.sampler);
    ogpu.clear_pipeline_registry(*client.renderer.pipelines);
    ogpu.destroy_shader(*client.character_shader);
    ogpu.destroy_shader(*client.floor_shader);
    ogpu.destroy_geometry(*client.character_geometry);
    ogpu.destroy_geometry(*client.floor_geometry);
    ogpu.deinit_transform(*client.scene);
    ogpu.deinit_camera(*client.camera);
    ogpu.destroy_renderer(*client.renderer);
    client.* = .{};
}

// The frame callback: apply the current pose and record the skinning compute into the frame.
// Module-scoped so the smoke can drive the same path.
skin_pre_render :: (encoder: WGPUCommandEncoder, userdata: *void) -> bool {
    client := cast(*Skinning) userdata;
    return ogpu.skin_update(*client.skin, encoder);
}

#scope_file

init_character_shader :: (client: *Skinning, bytes: [] u8) -> bool {
    return !(bytes.count == 0 || !ogpu.init_shader(*client.character_shader, *client.renderer.gpu, .{
        label = "skinned-mesh-shader",
        code = cast(string) bytes,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }));
}

init_floor :: (client: *Skinning, bytes: [] u8) -> bool {
    if bytes.count == 0 || !ogpu.init_shader(*client.floor_shader, *client.renderer.gpu, .{
        label = "shadow-floor-shader",
        code = cast(string) bytes,
        layouts = *client.renderer.engine_layouts,
        cache = *client.renderer.layout_cache,
    }) return false;

    floor_ok: bool;
    client.floor_geometry, floor_ok = ogpu.create_plane(*client.renderer.gpu, .{ width = 7, depth = 7 });
    return floor_ok;
}

init_meshes :: (client: *Skinning) -> bool {
    character_ok: bool;
    client.character, character_ok = ogpu.create_mesh(.{
        label = "dancer-mesh",
        geometry = *client.character_geometry,
        shader = *client.character_shader,
        frustum_culled = false,
    });
    if !character_ok return false;

    character_group, character_group_ok := ogpu.create_bind_group(*client.character_shader, 0,
        Character_Resources.{
            positionBuffer = client.skin.skinned_position,
            normalBuffer = client.skin.skinned_normal,
            textureSampler = client.sampler,
            tMap = client.color_texture.view,
        });
    if !character_group_ok return false;
    client.character.bind_groups[0] = character_group;

    floor_ok: bool;
    client.floor, floor_ok = ogpu.create_mesh(.{
        label = "shadow-floor",
        geometry = *client.floor_geometry,
        shader = *client.floor_shader,
        state = .{ transparent = true },
    });
    if !floor_ok return false;

    floor_group, floor_group_ok := ogpu.create_bind_group(*client.floor_shader, 0, Floor_Resources.{
        shadowSampler = client.sampler,
        tMap = client.shadow_texture.view,
    });
    if !floor_group_ok return false;
    client.floor.bind_groups[0] = floor_group;

    ogpu.set_scale(*client.character.transform, .{ CHARACTER_SCALE, CHARACTER_SCALE, CHARACTER_SCALE });
    ogpu.set_position(*client.character.transform, .{ 0, -1, 0 });
    ogpu.set_position(*client.floor.transform, .{ 0, -1, 0 });

    if !ogpu.set_parent(*client.skin.root, *client.character.transform) return false;
    if !ogpu.set_parent(*client.character.transform, *client.scene) return false;
    return ogpu.set_parent(*client.floor.transform, *client.scene);
}

float_bytes_view :: (values: [] float) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) values.data;
    bytes.count = values.count * 4;
    return bytes;
}
