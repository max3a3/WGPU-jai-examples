// Host records and explicit WGSL layouts, mirroring schemas.ts.
//
// A Mat4 uploads as its column-major `values`, which is exactly WGSL's mat4x4f order.

#import "Math";
wm :: #import "WGPU_Matrix";
tgpu :: #import "T_WGPU";

Vertex :: struct {
    position: Vector3;
    normal: Vector3;
}

Camera :: struct {
    position: Vector4;
    viewProjection: wm.Mat4;
}

Cube :: struct {
    model: wm.Mat4;
}

Terrain_Params :: struct {
    terrainHeight: float;
    noiseScale: float;
}

// Camera: eye vec4f at 0, combined view-projection mat4x4f at 16, 80 bytes.
camera_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Camera", 80, .[
        tgpu.uniformVec4f("position", 0),
        tgpu.uniformMat4x4f("viewProjection", 16),
    ]);
}

// TerrainParams: two f32 members in an 8-byte, 4-aligned block.
terrain_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("TerrainParams", 8, .[
        tgpu.uniformF32("terrainHeight", 0),
        tgpu.uniformF32("noiseScale", 4),
    ], align = 4);
}

camera_binding :: (record: tgpu.Uniform_Record) -> tgpu.Uniform_Binding {
    return tgpu.uniformBinding("camera", Camera, record, .Vertex | .Fragment);
}

cube_binding :: (minimum_count: s64) -> tgpu.Uniform_Binding {
    return tgpu.storageBufferBinding("cubes", Cube, minimum_count, .READ_ONLY, .Vertex);
}

terrain_binding :: (record: tgpu.Uniform_Record) -> tgpu.Uniform_Binding {
    return tgpu.uniformBinding("terrain", Terrain_Params, record, .Vertex);
}
