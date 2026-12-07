// CPU-side model loading for the phong-reflection example.
//
// The shared Example_Support OBJ loader expands faces, triangulates the fan and reverses the whole
// vertex array. This adapter keeps the position and normal fields the Phong vertex input emits and
// drops the optional texture coordinates.
#import "Basic";
#import "Math";
#import "Extensions/Assets";
obj_support :: #import "Example_Support";

// The asset is staged beside the executable under this relative path. `load_asset` tries it from
// the working directory first and then next to the running executable.
PHONG_MODEL_PATH :: "assets/phong/teapot.obj";

// Only position and normal are needed. The field names are what the reflected vertex input emits,
// and the layout puts them at offsets 0 and 12 into a 24-byte stride.
Phong_Vertex :: struct {
    modelPosition: Vector3;
    modelNormal: Vector3;
}

#assert size_of(Phong_Vertex) == 24;

Phong_Mesh :: struct {
    vertices: [..] Phong_Vertex;
    triangle_count: s64;
    position_count: s64;
    normal_count: s64;
    face_count: s64;
}

// Reads `path` through the shared loader. A missing, empty or malformed asset fails with a
// diagnostic; the plan treats all three as startup errors because the TypeScript example needs the
// mesh.
load_phong_object :: (path: string) -> mesh: Phong_Mesh, success: bool {
    bytes, found := load_asset(path);

    if !found {
        log_error("phong: could not read the OBJ asset '%'", path);
        return .{}, false;
    }

    defer array_free(bytes);

    if bytes.count == 0 {
        log_error("phong: the OBJ asset '%' is empty", path);
        return .{}, false;
    }

    return parse_phong_obj(bytes);
}

// Parses OBJ bytes through the shared loader and keeps only the fields this example draws. The
// returned vertex array belongs to the caller.
parse_phong_obj :: (data: [] u8) -> mesh: Phong_Mesh, success: bool {
    shared, parsed := obj_support.parse_obj(data);

    if !parsed return .{}, false;

    defer array_free(shared.vertices);

    array_resize(*mesh.vertices, shared.vertices.count);

    for index: 0..shared.vertices.count - 1 {
        source := shared.vertices[index];

        mesh.vertices[index] = .{
            modelPosition = source.position,
            modelNormal = source.normal,
        };
    }

    mesh.triangle_count = shared.triangle_count;
    mesh.position_count = shared.position_count;
    mesh.normal_count = shared.normal_count;
    mesh.face_count = shared.face_count;

    return mesh, true;
}
