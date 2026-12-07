// Staged culling assets: forest JSON, JPEG and the three WGSL sources.
#import "Basic";
#import "Extensions/Assets";
Json :: #import "Extensions/Json";

FOREST_ASSET :: "assets/ogpu/frustumculling/forest.json";
FOREST_IMAGE_ASSET :: "assets/ogpu/frustumculling/forest.jpg";
CULL_SHADER_ASSET :: "assets/ogpu/computefrustumculling/cull.wgsl";
FIELD_SHADER_ASSET :: "assets/ogpu/computefrustumculling/field.wgsl";
MARKER_SHADER_ASSET :: "assets/ogpu/computefrustumculling/cameramarker.wgsl";

Forest_File :: struct {
    position: [] float;
    normal: [] float;
    uv: [] float;
}

load_forest :: (path := FOREST_ASSET) -> forest: Forest_File, success: bool {
    bytes, found := load_asset(path);
    if !found {
        log_error("OGPU Culling: missing forest '%'", path);
        return .{}, false;
    }
    defer array_free(bytes);

    error: Json.Json_Error;
    forest, error = Json.from_json(Forest_File, cast(string) bytes);
    defer Json.free_json(*error);

    if error.kind != .NONE {
        log_error("OGPU Culling: % is invalid at line %, column % (%): %", path, error.line,
                  error.column, error.path, error.message);
        Json.free_json(*forest);
        return .{}, false;
    }

    return forest, true;
}

free_forest :: (forest: *Forest_File) {
    Json.free_json(forest);
}

// Loads one WGSL source; the caller frees the returned bytes.
load_shader :: (path: string) -> source: string, success: bool {
    bytes, found := load_asset(path);
    if !found {
        log_error("OGPU Culling: missing shader '%'", path);
        return "", false;
    }
    if bytes.count == 0 {
        array_free(bytes);
        return "", false;
    }
    return cast(string) bytes, true;
}
