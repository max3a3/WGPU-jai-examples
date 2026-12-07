// Shared triangle setup for the windowed and smoke entry points.
#import "Basic";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";

// The pipeline prepends a generated `VertexInput` struct derived from the `Vertex` declaration
// below, so this stage only names the fields it reads.
VERTEX_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec3f,
};

@vertex
fn main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let fit = min(aspect, 1.0);
    let corrected = vec2f((input.position.x / aspect) * fit, input.position.y * fit);
    output.position = vec4f(corrected, 0.0, 1.0);
    output.color = input.color;
    return output;
}

WGSL

// The same vertex stage without the captured aspect uniform, for the plain createRenderPipeline
// compatibility check in the smoke test.
COMPAT_VERTEX_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec3f,
};

@vertex
fn main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = vec4f(input.position, 0.0, 1.0);
    output.color = input.color;
    return output;
}
WGSL

// `tint` is supplied by the captured vec4 uniform, so no declaration is written here.
FRAGMENT_WGSL :: #string WGSL
@fragment
fn main(@location(0) color: vec3f) -> @location(0) vec4f {
    return vec4f(color, 1.0) * tint;
}
WGSL

// A tint-free fragment stage for the no-capture compatibility check in the smoke test.
COMPAT_FRAGMENT_WGSL :: #string WGSL
@fragment
fn main(@location(0) color: vec3f) -> @location(0) vec4f {
    return vec4f(color, 1.0);
}
WGSL

// Two position components then three colour components: a 20 byte vertex. The pipeline derives
// the stride, offsets and shader locations from this one declaration.
Vertex :: struct {
    position: [2] float32;
    color: [3] float32;
}

CLEAR_RED :: 0.02;
CLEAR_GREEN :: 0.02;
CLEAR_BLUE :: 0.03;

Triangle :: struct {
    vertex_buffer: tgpu.Buffer;
    tint: tgpu.Typed_Uniform([4] float32);
    aspect: tgpu.Typed_Uniform(float32);
    pipeline: tgpu.Bound_Render_Pipeline;
    draw_state: tgpu.Draw_State;
    aspect_size: [2] s32;
    aspect_valid: bool;
}

render_triangle_frame :: (root: *tgpu.Root, triangle: *Triangle, canvas: *tgpu.Canvas_Context, width, height: s32) -> tgpu.Draw_Outcome {
    if !ensure_aspect(root, triangle, width, height) return .Failed;

    target := tgpu.withColorAttachment(triangle.draw_state, .{
        context = canvas,
        clear_value = .{ CLEAR_RED, CLEAR_GREEN, CLEAR_BLUE, 1.0 },
    });

    return tgpu.draw(target, 3);
}

// --- Drawing ------------------------------------------------------------------------------------

create_triangle_checked :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root, format: WGPUTextureFormat) -> triangle: Triangle, success: bool {
    // Catch shader, layout and pipeline validation failures before the first frame.
    wgpuDevicePushErrorScope(device, .Validation);

    triangle, success = create_triangle(root, format);

    error_type, message := webgpu_pop_error_scope(instance, device);

    if error_type != .NoError {
        log_error("WebGPU % error while creating the triangle: %", error_type, message);
        return .{}, false;
    }

    if !success {
        return .{}, false;
    }

    return triangle, true;
}

create_triangle :: (root: *tgpu.Root, format: WGPUTextureFormat) -> triangle: Triangle, success: bool {
    vertices: [3] Vertex = Vertex.[
        .{ position = float32.[ 0.0,  0.6], color = float32.[1.0, 0.0, 0.0] },
        .{ position = float32.[-0.6, -0.6], color = float32.[0.0, 1.0, 0.0] },
        .{ position = float32.[ 0.6, -0.6], color = float32.[0.0, 0.0, 1.0] },
    ];

    triangle.vertex_buffer, success = tgpu.createVertexBuffer(root, vertices);

    if !success return .{}, false;

    triangle.tint, success = tgpu.createUniform(root, [4] float32, float32.[1.0, 1.0, 1.0, 1.0]);

    if !success {
        return .{}, false;
    }

    triangle.aspect, success = tgpu.createUniform(root, float32, 1.0);

    if !success {
        return .{}, false;
    }

    vertex := tgpu.vertexFn(VERTEX_WGSL,
                             uniforms = .[tgpu.capture("aspect", triangle.aspect)]);
    fragment := tgpu.fragmentFn(FRAGMENT_WGSL,
                                uniforms = .[tgpu.capture("tint", triangle.tint)]);

    triangle.pipeline, success = tgpu.createRenderPipeline(root, .{
        vertex_buffer = triangle.vertex_buffer,
        vertex = vertex,
        fragment = fragment,
        targets = .{ format = format },
    });

    if !success {
        log_error("triangle: could not create the bound render pipeline");
        return .{}, false;
    }

    triangle.draw_state = tgpu.withVertexBuffer(triangle.pipeline, 0, triangle.vertex_buffer);

    if !triangle.draw_state.pipeline.pipeline {
        log_error("triangle: could not prepare the draw state");
        return .{}, false;
    }

    return triangle, true;
}

// Writes the framebuffer aspect ratio when the drawable size changes. Reusing the same buffer
// means the pipeline, bind group and uniform handle stay valid across resizes.
ensure_aspect :: (root: *tgpu.Root, triangle: *Triangle, width, height: s32) -> bool {
    if width <= 0 || height <= 0 {
        log_error("triangle: cannot write an aspect for % x %", width, height);
        return false;
    }

    if triangle.aspect_valid && triangle.aspect_size[0] == width && triangle.aspect_size[1] == height return true;

    value := cast(float32) width / cast(float32) height;

    if !tgpu.write(root, triangle.aspect, value) {
        log_error("triangle: could not write the aspect uniform");
        return false;
    }

    triangle.aspect_size = .[width, height];
    triangle.aspect_valid = true;

    return true;
}

