// Inline WGSL, translated from shaders.ts.
//
// The split reference samples `perlin2d` from `@typegpu/noise` through a static 16x16 gradient
// cache. That source is not available locally, so this uses the hashed value-noise stand-in from
// `ts-reference/render-bundles.ts`: same [-1, 1] range, four octaves and weights, different height
// field. Its `sin`-based hash amplifies f32 precision differences, so the lattice hash here is an
// integer mix instead: the same value-noise shape, and identical on CPU and GPU. Binding
// declarations are generated from the shared layouts per stage in `scene.jai`.

NOISE_WGSL :: #string WGSL
const LOW_COLOR = vec3f(0.28, 0.52, 0.3);
const MID_COLOR = vec3f(0.76, 0.7, 0.5);
const HIGH_COLOR = vec3f(0.95, 0.95, 0.97);

fn hash21(p: vec2f) -> f32 {
    let cell = vec2u(bitcast<u32>(i32(p.x)), bitcast<u32>(i32(p.y)));
    var h = (cell.x * 0x1f1f1f1fu) ^ (cell.y * 0x85ebca6bu);
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return f32(h) / 4294967295.0;
}

fn value_noise(p: vec2f) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * (vec2f(3.0) - f * 2.0);

    let a = hash21(cell);
    let b = hash21(cell + vec2f(1.0, 0.0));
    let c = hash21(cell + vec2f(0.0, 1.0));
    let corner = hash21(cell + vec2f(1.0, 1.0));

    let bottom = mix(a, b, u.x);
    let top = mix(c, corner, u.x);
    return mix(bottom, top, u.y) * 2.0 - 1.0;
}

fn fbm(p: vec2f) -> f32 {
    var value = value_noise(p) * 0.5;
    value += value_noise(p * 2.0) * 0.25;
    value += value_noise(p * 4.0) * 0.125;
    value += value_noise(p * 8.0) * 0.0625;
    return value;
}

fn height_color(t: f32) -> vec3f {
    let clamped = clamp(t, 0.0, 1.0);
    let low_to_mid = mix(LOW_COLOR, MID_COLOR, smoothstep(0.0, 0.4, clamped));
    return mix(low_to_mid, HIGH_COLOR, smoothstep(0.4, 1.0, clamped));
}
WGSL

CUBE_VERTEX_WGSL :: #string WGSL
struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) worldNormal: vec3f,
    @location(1) color: vec3f,
    @location(2) worldPos: vec3f,
};

@vertex
fn vs(in: VertexInput, @builtin(instance_index) instanceIndex: u32) -> VsOut {
    let cube = cubes[instanceIndex];
    let cam = camera;
    let params = terrain;

    let world_pos = cube.model * vec4f(in.position, 1.0);

    let cube_center = cube.model[3];
    let noise_coord = cube_center.xz * params.noiseScale;
    let height = fbm(noise_coord) * params.terrainHeight;

    let displaced = vec4f(world_pos.x, world_pos.y + height, world_pos.z, 1.0);
    let world_normal = normalize((cube.model * vec4f(in.normal, 0.0)).xyz);

    let t = height / params.terrainHeight + 0.5;

    var out: VsOut;
    out.pos = cam.viewProjection * displaced;
    out.worldNormal = world_normal;
    out.color = height_color(t);
    out.worldPos = displaced.xyz;
    return out;
}
WGSL

CUBE_FRAGMENT_WGSL :: #string WGSL
struct FsIn {
    @location(0) worldNormal: vec3f,
    @location(1) color: vec3f,
    @location(2) worldPos: vec3f,
};

@fragment
fn fs(in: FsIn) -> @location(0) vec4f {
    let cam = camera;
    let light_dir = normalize(vec3f(0.4, 1.0, 0.3));

    let diffuse = max(0.0, dot(in.worldNormal, light_dir));
    let ambient = 0.55;

    let view_dir = normalize(cam.position.xyz - in.worldPos);
    let half_dir = normalize(light_dir + view_dir);
    let specular = pow(max(0.0, dot(in.worldNormal, half_dir)), 32.0);

    let lit = in.color * (ambient + diffuse * 0.85) + specular * 0.3;
    return vec4f(lit, 1.0);
}
WGSL
