// Host records, storage and vertex layouts, uniform schemas, and the named render and compute
// bind group layouts, mirroring `schemas.ts`.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
#import "WGPU_Matrix";

// The model vertex stream: position, normal and UV in a 32-byte stride.
Model_Vertex :: struct {
    modelPosition: Vector3;
    modelNormal: Vector3;
    textureUV: Vector2;
}

#assert size_of(Model_Vertex) == 32;

// The per-instance record. WGSL encodes it as a 48-byte storage record: vec3f position and
// direction, two floats, then three u32 flags. Upstream also declares a `renderInstanceLayout`
// instance vertex stream at the draw site, but supplies no shader attributes; the vertex stage
// fetches `modelData[instance_index]` instead, so no instance stream is bound here.
ModelData :: struct {
    position: Vector3;
    direction: Vector3;
    scale: float;
    variant: float;
    applySinWave: u32;
    applySeaFog: u32;
    applySeaDesaturation: u32;
}

#assert size_of(ModelData) == 44;

Camera :: struct {
    position: Vector4;
    targetPos: Vector4;
    view: Mat4;
    projection: Mat4;
}

#assert size_of(Camera) == 160;

// A point and a normalized direction. The two floats pad the 12-byte vectors to WGSL's 16-byte
// offsets while keeping the host field order and names identical to the schema.
Line3 :: struct {
    origin: Vector3;
    pad0: float;
    dir: Vector3;
    pad1: float;
}

#assert size_of(Line3) == 32;

Fish_Behavior :: struct {
    separationDist: float;
    separationStr: float;
    alignmentDist: float;
    alignmentStr: float;
    cohesionDist: float;
    cohesionStr: float;
}

#assert size_of(Fish_Behavior) == 24;

camera_uniform_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Camera", 160, .[
        tgpu.uniformVec4f("position", 0),
        tgpu.uniformVec4f("targetPos", 16),
        tgpu.uniformMat4x4f("view", 32),
        tgpu.uniformMat4x4f("projection", 96),
    ]);
}

line3_uniform_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Line3", 32, .[
        tgpu.uniformVec3f("origin", 0),
        tgpu.uniformF32("pad0", 12),
        tgpu.uniformVec3f("dir", 16),
        tgpu.uniformF32("pad1", 28),
    ]);
}

fish_behavior_uniform_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("FishBehaviorParams", 24, .[
        tgpu.uniformF32("separationDist", 0),
        tgpu.uniformF32("separationStr", 4),
        tgpu.uniformF32("alignmentDist", 8),
        tgpu.uniformF32("alignmentStr", 12),
        tgpu.uniformF32("cohesionDist", 16),
        tgpu.uniformF32("cohesionStr", 20),
    ], align = 4);
}

// One group per pipeline. The render record names every binding of the render layout; the compute
// record names the read, read-write, ray and behavior inputs; the reset record is the guarded
// compute pair plus its seed.
Fish_Render_Resources :: struct {
    modelData: tgpu.Mutable(ModelData);
    modelTexture: tgpu.Texture;
    camera: tgpu.Typed_Uniform(Camera);
    sampler: tgpu.Sampler;
    currentTime: tgpu.Typed_Uniform(float32);
}

Fish_Compute_Resources :: struct {
    currentFishData: tgpu.Mutable(ModelData);
    nextFishData: tgpu.Mutable(ModelData);
    mouseRay: tgpu.Typed_Uniform(Line3);
    timePassed: tgpu.Typed_Uniform(float32);
    fishBehavior: tgpu.Typed_Uniform(Fish_Behavior);
}

Fish_Reset_Resources :: struct {
    buffer0: tgpu.Mutable(ModelData);
    buffer1: tgpu.Mutable(ModelData);
    seed: tgpu.Typed_Uniform(float32);
}

// Render: one read-only runtime array of fish (minimum one record, so the floor and both fish
// buffers share the layout), the fish texture, camera, filtering sampler and current time.
fish_create_render_layout :: (root: *tgpu.Root) -> layout: tgpu.Shared_Bind_Group_Layout, success: bool {
    return tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("modelData", ModelData, 1, .READ_ONLY, .Vertex),
        tgpu.texture2DBinding("modelTexture", .Fragment),
        tgpu.uniformBinding("camera", Camera, camera_uniform_record(), .Vertex | .Fragment),
        tgpu.filteringSamplerBinding("sampler", .Fragment),
        tgpu.uniformBinding("currentTime", float32, .Vertex),
    ]);
}

// Simulation: current (read) and next (read-write) fish arrays, the pointer line and its scalars.
fish_create_compute_layout :: (root: *tgpu.Root, fish_count: s64) -> layout: tgpu.Shared_Bind_Group_Layout, success: bool {
    return tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("currentFishData", ModelData, fish_count, .READ_ONLY, .Compute),
        tgpu.storageBufferBinding("nextFishData", ModelData, fish_count, .READ_WRITE, .Compute),
        tgpu.uniformBinding("mouseRay", Line3, line3_uniform_record(), .Compute),
        tgpu.uniformBinding("timePassed", float32, .Compute),
        tgpu.uniformBinding("fishBehavior", Fish_Behavior, fish_behavior_uniform_record(), .Compute),
    ]);
}
