// WGSL bodies for the point-light example. The uniform structs and bindings are generated from the
// shared layouts, and `VertexInput` from the mesh and instance streams; these strings only hold the
// arithmetic.
//
// `SHADOW_FAR` and `PCF_SAMPLES` are required `override`s supplied per pipeline, so the far plane
// and tap count stay the same Jai values that drive the face projection and the CPU sample disk.
// Each string is one shader module, so every entry point is `main`.

// Shadow pass: rebuild the model from its columns, project into the current cube face and store
// the radial distance to the light as fragment depth.
POINT_LIGHT_SHADOW_VERTEX_WGSL :: #string WGSL
struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) world_position: vec3f,
};

@vertex
fn main(input: VertexInput) -> ShadowOutput {
    var output: ShadowOutput;
    let model = mat4x4f(input.column1, input.column2, input.column3, input.column4);
    let world_position = (model * vec4f(input.position, 1.0)).xyz;

    output.position = camera.view_projection * vec4f(world_position, 1.0);
    output.world_position = world_position;
    return output;
}
WGSL

POINT_LIGHT_SHADOW_FRAGMENT_WGSL :: #string WGSL
override SHADOW_FAR: f32;

struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) world_position: vec3f,
};

@fragment
fn main(input: ShadowOutput) -> @builtin(frag_depth) f32 {
    return length(input.world_position - light.position) / SHADOW_FAR;
}
WGSL

// Main pass: world position and normal, then a normal-biased cube lookup with a golden-angle disk.
POINT_LIGHT_SCENE_VERTEX_WGSL :: #string WGSL
struct SceneOutput {
    @builtin(position) position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) normal: vec3f,
};

@vertex
fn main(input: VertexInput) -> SceneOutput {
    var output: SceneOutput;
    let model = mat4x4f(input.column1, input.column2, input.column3, input.column4);
    let world_position = (model * vec4f(input.position, 1.0)).xyz;

    output.position = camera.view_projection * vec4f(world_position, 1.0);
    output.world_position = world_position;
    output.normal = normalize((model * vec4f(input.normal, 0.0)).xyz);
    return output;
}
WGSL

POINT_LIGHT_SCENE_FRAGMENT_WGSL :: #string WGSL
override SHADOW_FAR: f32;
override PCF_SAMPLES: u32;

// The reference's ambient lift; the rest of the lighting is `ndotl * visibility`.
const AMBIENT_STRENGTH: f32 = 0.1;

struct SceneOutput {
    @builtin(position) position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) normal: vec3f,
};

@fragment
fn main(input: SceneOutput) -> @location(0) vec4f {
    let light_position = light.position;
    let to_light = light_position - input.world_position;
    let distance = length(to_light);
    let light_direction = to_light / distance;
    let ndotl = max(dot(input.normal, light_direction), 0.0);

    // Offset the sample point along the normal: grazing surfaces get a larger bias.
    let normal_bias_world = shadow_params.normal_bias_base +
                            shadow_params.normal_bias_slope * (1.0 - ndotl);
    let biased_position = input.world_position + input.normal * normal_bias_world;
    let to_light_biased = biased_position - light_position;
    let distance_biased = length(to_light_biased);
    // x is flipped to match the reference's cube-face orientation.
    let direction = (to_light_biased / distance_biased) * vec3f(-1.0, 1.0, 1.0);
    let depth_reference = distance_biased / SHADOW_FAR;

    // Tangent basis on the unit sphere, for spreading the PCF samples.
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(direction.y) < 0.9999);
    let right = normalize(cross(up, direction));
    let real_up = cross(direction, right);

    var visibility_sum = 0.0;
    for (var index = 0u; index < PCF_SAMPLES; index += 1u) {
        let offset = samples.items[index].xy * shadow_params.disk_radius;
        let sample_direction = direction + right * offset.x + real_up * offset.y;
        visibility_sum += textureSampleCompare(shadow_depth_cube, shadow_sampler,
                                               sample_direction, depth_reference);
    }

    // Back-facing samples sit behind the light and must not contribute.
    let raw_ndotl = dot(input.normal, light_direction);
    var visibility = visibility_sum / f32(PCF_SAMPLES);
    if (raw_ndotl < 0.0) {
        visibility = 0.0;
    }

    let base_color = vec3f(1.0, 0.5, 0.31);
    return vec4f(base_color * (ndotl * visibility + AMBIENT_STRENGTH), 1.0);
}
WGSL

// A small cube marking the light's position.
POINT_LIGHT_MARKER_VERTEX_WGSL :: #string WGSL
@vertex
fn main(input: VertexInput) -> @builtin(position) vec4f {
    let world_position = input.position * 0.15 + light.position;

    return camera.view_projection * vec4f(world_position, 1.0);
}
WGSL

POINT_LIGHT_MARKER_FRAGMENT_WGSL :: #string WGSL
@fragment
fn main() -> @location(0) vec4f {
    return vec4f(1.0, 1.0, 0.5, 1.0);
}
WGSL
