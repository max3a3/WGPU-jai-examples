// Shared confetti setup for the windowed and smoke entry points.
//
// Each particle has static geometry (colour, tilt, angle) fetched as one instanced vertex stream,
// and live data (position, velocity, seed) in a mutable storage allocation. A compute pass
// advances the positions in that allocation; the render pipeline fetches the same allocation as a
// second instance stream, using the encoded storage stride rather than the host record stride.
#import "Basic";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";

PARTICLE_AMOUNT :: 200;
CONFETTI_CLEAR_R :: 0.02;
CONFETTI_CLEAR_G :: 0.02;
CONFETTI_CLEAR_B :: 0.03;

// Values that never change per particle.
ParticleGeometry :: struct {
    color: [4] float32;
    tilt: float32;
    angle: float32;
}

// Values the compute pass advances every frame. The host record is 20 bytes; the storage layout is
// 24 bytes because of WGSL alignment and trailing padding.
ParticleData :: struct {
    position: [2] float32;
    velocity: [2] float32;
    seed: float32;
}

// The upstream palette, as eight-bit channels so the rendered pixels round-trip exactly.
Palette_Color :: struct {
    r, g, b: u8;
}

COLOR_PALETTE :: Palette_Color.[
    .{255, 190,  11},
    .{251,  86,   7},
    .{255,   0, 110},
    .{131,  56, 236},
    .{ 58, 134, 255},
];

// A plain update function: the module generates the compute entry point and its invocation guard.
COMPUTE_WGSL :: #string WGSL
fn update(index: u32) {
    let phase = time / 300.0 + particles[index].seed;
    particles[index].position +=
        (particles[index].velocity * delta_time) / 20.0 +
        vec2f(sin(phase) / 600.0, cos(phase) / 500.0);
}
WGSL

RENDER_VERTEX_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
};

@vertex
fn main(input: VertexInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let width = input.tilt / 350.0;
    let height = width / 2.0;

    var corners = array<vec2f, 4>(
        vec2f(0.0, 0.0), vec2f(width, 0.0), vec2f(0.0, height), vec2f(width, height),
    );

    let local = corners[vertex_index];
    let c = cos(input.angle);
    let s = sin(input.angle);
    var pos = vec2f(local.x * c - local.y * s, local.x * s + local.y * c) + input.center;

    // Stretch the field so it covers the whole drawable at any aspect.
    if (aspect < 1.0) {
        pos = vec2f(pos.x / aspect, pos.y);
    } else {
        pos = vec2f(pos.x, pos.y * aspect);
    }

    var output: VertexOutput;
    output.position = vec4f(pos, 0.0, 1.0);
    output.color = input.color;
    return output;
}
WGSL

RENDER_FRAGMENT_WGSL :: #string WGSL
@fragment
fn main(@location(0) color: vec4f) -> @location(0) vec4f {
    return color;
}
WGSL

// A deterministic xorshift sequence keeps the windowed and smoke runs reproducible.
Confetti_Random :: struct {
    state: u32 = 0x9E37_79B9;
}

confetti_random :: (random: *Confetti_Random) -> float32 {
    state := random.state;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    random.state = state;

    return cast(float32) (state & 0x00FF_FFFF) / cast(float32) 0x00FF_FFFF;
}

confetti_random_scaled :: (random: *Confetti_Random, scale: float32) -> float32 {
    return confetti_random(random) * scale;
}

Confetti :: struct {
    geometry_buffer: tgpu.Buffer;
    particles: tgpu.Mutable(ParticleData);
    aspect: tgpu.Typed_Uniform(float32);
    time: tgpu.Typed_Uniform(float32);
    delta_time: tgpu.Typed_Uniform(float32);
    compute_pipeline: tgpu.Guarded_Compute_Pipeline;
    draw_state: tgpu.Draw_State;
    random: Confetti_Random;
}

// Creates the geometry and storage allocations, the uniforms and both pipelines. The compute
// pipeline is a small native fixture; the module has no compute factory yet. Everything else is
// root-owned.
create_confetti :: (root: *tgpu.Root, format: WGPUTextureFormat, seed: u32) -> confetti: Confetti, success: bool {
    confetti.random.state = seed | 1;

    geometry: [PARTICLE_AMOUNT] ParticleGeometry;

    for index: 0..PARTICLE_AMOUNT - 1 {
        palette := COLOR_PALETTE[cast(s32) confetti_random_scaled(*confetti.random, 5.0)];
        geometry[index].color = float32.[
            cast(float32) palette.r / 255.0,
            cast(float32) palette.g / 255.0,
            cast(float32) palette.b / 255.0,
            1.0,
        ];
        geometry[index].tilt = confetti_random_scaled(*confetti.random, 10.0) - 20.0;
        geometry[index].angle = confetti_random_scaled(*confetti.random, 50.0) - 10.0;
    }

    confetti.geometry_buffer, success = tgpu.createVertexBuffer(root, geometry);

    if !success return .{}, false;

    confetti.particles, success = tgpu.createMutable(root, ParticleData, PARTICLE_AMOUNT, extra_usage = .Vertex);

    if !success return .{}, false;

    confetti.aspect, success = tgpu.createUniform(root, float32, 1.0);

    if !success return .{}, false;

    confetti.time, success = tgpu.createUniform(root, float32, 0.0);

    if !success return .{}, false;

    confetti.delta_time, success = tgpu.createUniform(root, float32, 0.0);

    if !success return .{}, false;

    if !randomize_positions(*confetti, root) return .{}, false;

    if !create_compute_stage(*confetti, root) return .{}, false;

    if !create_render_stage(*confetti, root, format) return .{}, false;

    return confetti, true;
}

// Drops a fresh batch of particles above the view, each falling with a small sideways velocity.
randomize_positions :: (confetti: *Confetti, root: *tgpu.Root) -> bool {
    values: [PARTICLE_AMOUNT] ParticleData;

    for index: 0..PARTICLE_AMOUNT - 1 {
        values[index].position = float32.[
            confetti_random(*confetti.random) * 2.0 - 1.0,
            confetti_random(*confetti.random) * 2.0 + 1.0,
        ];
        values[index].velocity = float32.[
            (confetti_random(*confetti.random) * 2.0 - 1.0) / 50.0,
            -(confetti_random(*confetti.random) / 25.0 + 0.01),
        ];
        values[index].seed = confetti_random(*confetti.random);
    }

    return tgpu.write(root, confetti.particles, values);
}

// Writes the frame timing and dispatches the particle update. Submit this before the draw.
update_confetti :: (confetti: *Confetti, root: *tgpu.Root, delta_ms, time_ms: float32) -> bool {
    if !tgpu.write(root, confetti.time, time_ms) return false;
    if !tgpu.write(root, confetti.delta_time, delta_ms) return false;

    return tgpu.dispatchThreads(confetti.compute_pipeline, PARTICLE_AMOUNT);
}

confetti_set_aspect :: (confetti: *Confetti, root: *tgpu.Root, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;

    return tgpu.write(root, confetti.aspect, cast(float32) width / cast(float32) height);
}

// One instanced triangle-strip draw of four vertices per particle.
draw_confetti :: (confetti: *Confetti, canvas: *tgpu.Canvas_Context, root: *tgpu.Root, width, height: s32) -> tgpu.Draw_Outcome {
    if !confetti_set_aspect(confetti, root, width, height) return .Failed;

    target := tgpu.withColorAttachment(confetti.draw_state, .{
        context = canvas,
        clear_value = .{ CONFETTI_CLEAR_R, CONFETTI_CLEAR_G, CONFETTI_CLEAR_B, 1.0 },
    });

    return tgpu.draw(target, 4, PARTICLE_AMOUNT);
}

// --- Compute stage ------------------------------------------------------------------------------

create_compute_stage :: (confetti: *Confetti, root: *tgpu.Root) -> bool {
    pipeline, success := tgpu.createGuardedComputePipeline(root, COMPUTE_WGSL, "update", confetti);

    if !success return false;

    confetti.compute_pipeline = pipeline;

    return true;
}

// --- Render stage -------------------------------------------------------------------------------

create_render_stage :: (confetti: *Confetti, root: *tgpu.Root, format: WGPUTextureFormat) -> bool {
    geometry := tgpu.vertexLayout(ParticleGeometry, .Instance);
    data := tgpu.storageVertexLayout(ParticleData, .Instance);

    pipeline, pipeline_ok := tgpu.createRenderPipeline(root, .{
        inputs = .[tgpu.attribs(geometry), tgpu.attrib(data, "position", as_name = "center")],
        vertex = tgpu.vertexFn(RENDER_VERTEX_WGSL, uniforms = .[tgpu.capture("aspect", confetti.aspect)]),
        fragment = tgpu.fragmentFn(RENDER_FRAGMENT_WGSL),
        targets = .{ format = format },
        topology = .TriangleStrip,
    });

    if !pipeline_ok return false;

    state, bound := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
        .{ layout = geometry, buffer = confetti.geometry_buffer },
        .{ layout = data, buffer = confetti.particles.buffer },
    ]);

    if !bound return false;

    confetti.draw_state = state;

    return true;
}
