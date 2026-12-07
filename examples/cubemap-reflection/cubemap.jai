// Skybox vertices, environment names and the face loader, mirroring cubemap.ts.
//
// Each set has six 2048x2048 JPEG faces in layer order posx, negx, posy, negy, posz, negz.
// Faces decode one at a time, convert to tightly packed RGBA8, upload top row first with no flip,
// and only then is the next face decoded.

#import "Basic";
#import "Extensions/Assets";
Image :: #import "Extensions/Image";

CUBEMAP_NAMES: [4] string = .["city", "campsite", "beach", "chapel"];

// Layer order matches the reference's URL list.
CUBEMAP_FACES: [6] string = .["posx", "negx", "posy", "negy", "posz", "negz"];

CUBEMAP_FACE_SIZE :: 2048;
CUBEMAP_LAYER_COUNT :: 6;

// A loaded environment: one six-layer texture, its cube view and the group used by both pipelines.
Cubemap :: struct {
    texture: tgpu.Texture;
    view: tgpu.Texture_View;
    group: tgpu.BindGroup;
    name: string;
    alive: bool;
}

Cube_Source :: struct {
    position: Vector3;
    uv: Vector2;
}

cube_vertices :: () -> vertices: [..]CubeVertex {
    pairs: [36]Cube_Source = .[
        // Bottom face
        .{ .{ -1, -1, -1 }, .{ 0, 0 } }, .{ .{ 1, -1, -1 }, .{ 1, 0 } },
        .{ .{ 1, -1, 1 }, .{ 1, 1 } }, .{ .{ 1, -1, 1 }, .{ 1, 1 } },
        .{ .{ -1, -1, 1 }, .{ 0, 1 } }, .{ .{ -1, -1, -1 }, .{ 0, 0 } },
        // Right face
        .{ .{ 1, 1, 1 }, .{ 0, 1 } }, .{ .{ 1, -1, 1 }, .{ 1, 1 } },
        .{ .{ 1, -1, -1 }, .{ 1, 0 } }, .{ .{ 1, 1, -1 }, .{ 0, 0 } },
        .{ .{ 1, 1, 1 }, .{ 0, 1 } }, .{ .{ 1, -1, -1 }, .{ 1, 0 } },
        // Top face
        .{ .{ -1, 1, 1 }, .{ 0, 1 } }, .{ .{ 1, 1, 1 }, .{ 1, 1 } },
        .{ .{ 1, 1, -1 }, .{ 1, 0 } }, .{ .{ -1, 1, -1 }, .{ 0, 0 } },
        .{ .{ -1, 1, 1 }, .{ 0, 1 } }, .{ .{ 1, 1, -1 }, .{ 1, 0 } },
        // Left face
        .{ .{ -1, -1, 1 }, .{ 0, 1 } }, .{ .{ -1, 1, 1 }, .{ 1, 1 } },
        .{ .{ -1, 1, -1 }, .{ 1, 0 } }, .{ .{ -1, -1, -1 }, .{ 0, 0 } },
        .{ .{ -1, -1, 1 }, .{ 0, 1 } }, .{ .{ -1, 1, -1 }, .{ 1, 0 } },
        // Front face
        .{ .{ 1, 1, 1 }, .{ 0, 1 } }, .{ .{ -1, 1, 1 }, .{ 1, 1 } },
        .{ .{ -1, -1, 1 }, .{ 1, 0 } }, .{ .{ -1, -1, 1 }, .{ 1, 0 } },
        .{ .{ 1, -1, 1 }, .{ 0, 0 } }, .{ .{ 1, 1, 1 }, .{ 0, 1 } },
        // Back face
        .{ .{ 1, -1, -1 }, .{ 0, 1 } }, .{ .{ -1, -1, -1 }, .{ 1, 1 } },
        .{ .{ -1, 1, -1 }, .{ 1, 0 } }, .{ .{ 1, 1, -1 }, .{ 0, 0 } },
        .{ .{ 1, -1, -1 }, .{ 0, 1 } }, .{ .{ -1, 1, -1 }, .{ 1, 0 } },
    ];

    for pair: pairs {
        array_add(*vertices, CubeVertex.{
            position = pair.position,
            pad_position = 0,
            uv = pair.uv,
            pad_uv = .[0, 0],
        });
    }

    return vertices;
}

Cubemap_Load_Status :: enum {
    LOADING;
    READY;
    FAILED;
}

// One candidate environment being built. The texture exists from the begin call; each step decodes
// and uploads at most one face, then the last step creates the cube view and shared group.
Cubemap_Load :: struct {
    cubemap: Cubemap;
    layout: *tgpu.Shared_Bind_Group_Layout;
    sampler: tgpu.Sampler;
    next_face: s32;
    started: bool;
}

// Decodes, validates and uploads one tightly packed face into its layer.
upload_cubemap_face :: (root: *tgpu.Root, texture: tgpu.Texture, name, face: string,
                        layer: u32) -> bool {
    path := tprint("assets/cubemap-reflection/%/%.jpg", name, face);
    bytes, found := load_asset(path);

    if !found {
        log_error("cubemap-reflection: missing face '%'", path);
        return false;
    }

    decoded, decoded_ok, decode_error := Image.decode_image(bytes);
    array_free(bytes);

    if !decoded_ok {
        log_error("cubemap-reflection: could not decode '%': %", path, decode_error);
        return false;
    }

    rgba := Image.convert(decoded, .RGBA8);
    Image.deinit(*decoded);

    expected := CUBEMAP_FACE_SIZE * CUBEMAP_FACE_SIZE * 4;

    if rgba.width != CUBEMAP_FACE_SIZE || rgba.height != CUBEMAP_FACE_SIZE ||
       rgba.pixels.count != expected {
        log_error("cubemap-reflection: face '%' is % x %, expected % x %", path, rgba.width,
                  rgba.height, CUBEMAP_FACE_SIZE, CUBEMAP_FACE_SIZE);
        Image.deinit(*rgba);
        return false;
    }

    uploaded := tgpu.writeTextureLayer(root, texture, rgba.pixels, layer);
    Image.deinit(*rgba);
    return uploaded;
}

// Allocates the candidate texture. Faces are uploaded one at a time by step_cubemap_load.
begin_cubemap_load :: (root: *tgpu.Root, layout: *tgpu.Shared_Bind_Group_Layout,
                       sampler: tgpu.Sampler, name: string) -> load: Cubemap_Load, success: bool {
    texture_ok: bool;
    load.cubemap.texture, texture_ok = tgpu.createTexture(root, .{
        width = CUBEMAP_FACE_SIZE,
        height = CUBEMAP_FACE_SIZE,
        format = .RGBA8Unorm,
        usage = .TextureBinding | .CopyDst,
        layers = CUBEMAP_LAYER_COUNT,
        label = "cubemap environment",
    });
    if !texture_ok return .{}, false;

    load.cubemap.name = name;
    load.layout = layout;
    load.sampler = sampler;
    load.started = true;
    return load, true;
}

// Advances the candidate by one face, then creates the cube view and group after the sixth.
// A failure releases the candidate; the caller's active environment is untouched.
step_cubemap_load :: (root: *tgpu.Root, load: *Cubemap_Load) -> Cubemap_Load_Status {
    if !load.started return .FAILED;

    if load.next_face < CUBEMAP_LAYER_COUNT {
        face := CUBEMAP_FACES[load.next_face];

        if !upload_cubemap_face(root, load.cubemap.texture, load.cubemap.name, face,
                                cast(u32) load.next_face) {
            cancel_cubemap_load(load);
            return .FAILED;
        }

        load.next_face += 1;
        return .LOADING;
    }

    view_desc: WGPUTextureViewDescriptor;
    view_desc.dimension = .Cube;
    view_desc.baseMipLevel = 0;
    view_desc.mipLevelCount = 1;
    view_desc.baseArrayLayer = 0;
    view_desc.arrayLayerCount = CUBEMAP_LAYER_COUNT;
    view_desc.aspect = .All;

    view_ok: bool;
    load.cubemap.view, view_ok = tgpu.createTextureView(root, load.cubemap.texture, *view_desc);

    if !view_ok {
        cancel_cubemap_load(load);
        return .FAILED;
    }

    group_ok: bool;
    load.cubemap.group, group_ok = tgpu.createBindGroup(root, load.layout.*, .[
        tgpu.namedTextureCubeEntry("cubemap", load.cubemap.view),
        tgpu.namedFilteringSamplerEntry("texSampler", load.sampler),
    ]);

    if !group_ok {
        cancel_cubemap_load(load);
        return .FAILED;
    }

    load.cubemap.alive = true;
    load.started = false;
    return .READY;
}

// Releases a pending candidate.
cancel_cubemap_load :: (load: *Cubemap_Load) {
    release_cubemap(*load.cubemap);
    load.* = .{};
}

// Transfers a ready candidate to the caller and clears the load.
take_cubemap_load :: (load: *Cubemap_Load) -> Cubemap {
    result := load.cubemap;
    load.* = .{};
    return result;
}

// Loads and publishes one environment synchronously. The caller keeps its previous cubemap on
// failure; this function releases everything it created itself.
load_cubemap :: (root: *tgpu.Root, layout: *tgpu.Shared_Bind_Group_Layout,
                 sampler: tgpu.Sampler, name: string) -> cubemap: Cubemap, success: bool {
    load, began := begin_cubemap_load(root, layout, sampler, name);
    if !began return .{}, false;
    defer { if !success cancel_cubemap_load(*load); }

    while true {
        status := step_cubemap_load(root, *load);
        if status == .FAILED return .{}, false;
        if status == .READY break;
    }

    cubemap = take_cubemap_load(*load);
    success = true;
    return cubemap, true;
}

// Releases the group, cube view and texture in that order.
release_cubemap :: (cubemap: *Cubemap) {
    if !cubemap return;

    tgpu.release(*cubemap.group);
    tgpu.release(*cubemap.view);
    tgpu.release(*cubemap.texture);
    cubemap.* = .{};
}
