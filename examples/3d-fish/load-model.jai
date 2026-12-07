// OBJ expansion, UV conversion, image decode and the per-model GPU upload, mirroring
// `load-model.ts`.
#import "Basic";
#import "Math";
#import "Extensions/Assets";
#import "Extensions/Image";
obj_support :: #import "Example_Support";

FISH_MODEL_PATH :: "assets/3d-fish/fish.obj";
FISH_TEXTURE_PATH :: "assets/3d-fish/fish.jpg";
FLOOR_MODEL_PATH :: "assets/3d-fish/ocean_floor.obj";
FLOOR_TEXTURE_PATH :: "assets/3d-fish/ocean_floor.png";

Fish_Mesh :: struct {
    vertices: [..] Model_Vertex;
    triangle_count: s64;
    face_count: s64;
}

Fish_Model :: struct {
    vertex_buffer: tgpu.Buffer;
    polygon_count: s64;
    texture: tgpu.Texture;
}

// Reads, expands and uploads one OBJ and its texture. The CPU vertex array is freed after upload.
load_fish_model :: (root: *tgpu.Root, model_path, texture_path: string) -> model: Fish_Model, success: bool {
    bytes, found := load_asset(model_path);

    if !found || bytes.count == 0 {
        if found array_free(bytes);
        log_error("3d fish: missing or empty model '%'", model_path);
        return .{}, false;
    }

    mesh, parsed := parse_fish_obj(bytes);
    array_free(bytes);

    if !parsed return .{}, false;

    defer array_free(mesh.vertices);

    model.vertex_buffer, success = tgpu.createVertexBuffer(root, mesh.vertices);
    if !success return .{}, false;

    model.polygon_count = mesh.vertices.count;

    image_bytes, image_found := load_asset(texture_path);

    if !image_found || image_bytes.count == 0 {
        if image_found array_free(image_bytes);
        log_error("3d fish: missing or empty texture '%'", texture_path);

        tgpu.release(*model.vertex_buffer);
        return .{}, false;
    }

    decoded, decoded_ok, error := decode_image_as(image_bytes, .RGBA8);
    array_free(image_bytes);

    if !decoded_ok {
        log_error("3d fish: could not decode '%': %", texture_path, error);
        tgpu.release(*model.vertex_buffer);
        return .{}, false;
    }

    defer deinit(*decoded);

    expected := cast(u64) decoded.width * cast(u64) decoded.height * 4;

    if decoded.width <= 0 || decoded.height <= 0 || decoded.format != .RGBA8 ||
       cast(u64) decoded.pixels.count != expected {
        log_error("3d fish: decoded '%' has an invalid RGBA8 size", texture_path);
        tgpu.release(*model.vertex_buffer);
        return .{}, false;
    }

    model.texture, success = tgpu.createTexture(root, .{
        width = decoded.width,
        height = decoded.height,
        format = .RGBA8Unorm,
        usage = .TextureBinding | .CopyDst,
        label = texture_path,
    });

    if !success {
        tgpu.release(*model.vertex_buffer);
        return .{}, false;
    }

    if !tgpu.write(model.texture, decoded.pixels) {
        tgpu.release(*model.texture);
        tgpu.release(*model.vertex_buffer);
        return .{}, false;
    }

    return model, true;
}

// Uses the shared OBJ expansion and keeps position, normal and the flipped UV of each corner.
parse_fish_obj :: (data: [] u8) -> mesh: Fish_Mesh, success: bool {
    shared, parsed := obj_support.parse_obj(data);

    if !parsed return .{}, false;

    defer array_free(shared.vertices);

    array_resize(*mesh.vertices, shared.vertices.count);

    for index: 0..shared.vertices.count - 1 {
        source := shared.vertices[index];

        mesh.vertices[index] = .{
            modelPosition = source.position,
            modelNormal = source.normal,
            textureUV = source.uv,
        };
    }

    mesh.triangle_count = shared.triangle_count;
    mesh.face_count = shared.face_count;

    return mesh, true;
}
