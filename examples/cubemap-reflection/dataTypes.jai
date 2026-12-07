// Host records and explicit WGSL uniform schemas, mirroring dataTypes.ts.
//
// WGSL uniform vec3 members are 16-byte aligned, so the light and material hosts carry explicit
// padding members at the same offsets. Those pads appear in the generated WGSL structs; the shader
// only reads the named fields.

#import "Math";
#import "Extensions/WebGPU";
wm :: #import "WGPU_Matrix";
tgpu :: #import "T_WGPU";

Camera :: struct {
    view: wm.Mat4;       // 0
    projection: wm.Mat4; // 64
    position: Vector4;   // 128
}

// The 16-byte packed render/compute vertex: two half-float pairs for position and normal.
ComputeVertex :: struct {
    position_xy: u32; // bytes 0-3
    position_zw: u32; // bytes 4-7
    normal_xy: u32;   // bytes 8-11
    normal_zw: u32;   // bytes 12-15
}

Vertex :: ComputeVertex;

// The reference's vec3 position / vec2 uv record pads to the same 32-byte WGSL stride; uv sits at
// byte 16 and the explicit stream attributes read 0 and 16.
CubeVertex :: struct {
    position: Vector3;   // 0
    pad_position: float; // 12
    uv: Vector2;         // 16
    pad_uv: [2]float;    // 24
}

#assert size_of(Camera) == 144;
#assert size_of(ComputeVertex) == 16;
#assert size_of(CubeVertex) == 32;

DirectionalLight :: struct {
    direction: Vector3;   // 0
    pad_direction: float; // 12
    color: Vector3;       // 16
    intensity: float;     // 28
}

Material :: struct {
    ambient: Vector3;    // 0
    pad_ambient: float;  // 12
    diffuse: Vector3;    // 16
    pad_diffuse: float;  // 28
    specular: Vector3;   // 32
    shininess: float;    // 44
    reflectivity: float; // 48
    pad_tail0: float;    // 52
    pad_tail1: float;    // 56
    pad_tail2: float;    // 60
}

#assert size_of(DirectionalLight) == 32;
#assert size_of(Material) == 64;

camera_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Camera", 144, .[
        tgpu.uniformMat4x4f("view", 0),
        tgpu.uniformMat4x4f("projection", 64),
        tgpu.uniformVec4f("position", 128),
    ]);
}

light_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("DirectionalLight", 32, .[
        tgpu.uniformVec3f("direction", 0),
        tgpu.uniformF32("pad_direction", 12),
        tgpu.uniformVec3f("color", 16),
        tgpu.uniformF32("intensity", 28),
    ]);
}

material_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Material", 64, .[
        tgpu.uniformVec3f("ambient", 0),
        tgpu.uniformF32("pad_ambient", 12),
        tgpu.uniformVec3f("diffuse", 16),
        tgpu.uniformF32("pad_diffuse", 28),
        tgpu.uniformVec3f("specular", 32),
        tgpu.uniformF32("shininess", 44),
        tgpu.uniformF32("reflectivity", 48),
        tgpu.uniformF32("pad_tail0", 52),
        tgpu.uniformF32("pad_tail1", 56),
        tgpu.uniformF32("pad_tail2", 60),
    ]);
}

// The skybox stream is a 32-byte record: vec3 position at 0, vec2 uv at 16 (offset 12 is padding).
CUBE_VERTEX_STRIDE :: 32;

CUBE_VERTEX_ATTRIBUTES: [2]WGPUVertexAttribute = .[
    .{ format = .Float32x3, offset = 0, shaderLocation = 0 },
    .{ format = .Float32x2, offset = 16, shaderLocation = 1 },
];

// The packed sphere stream: two float16x4 attributes at offsets 0 and 8, 16-byte stride.
SPHERE_VERTEX_ATTRIBUTES: [2]WGPUVertexAttribute = .[
    .{ format = .Float16x4, offset = 0, shaderLocation = 0 },
    .{ format = .Float16x4, offset = 8, shaderLocation = 1 },
];
