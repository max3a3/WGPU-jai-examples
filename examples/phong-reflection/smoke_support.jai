// Offscreen targets, readback, pixel helpers and the overlapping-triangle depth fixture for the
// phong-reflection smoke test. Loaded after `phong.jai`.
#import "Basic";
#import "Extensions/WebGPU";

SMOKE_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

// One readable colour target and its matching one-sample depth target.
Phong_Frame :: struct {
    color: tgpu.Texture;
    depth: Phong_Depth;
    width: s32;
    height: s32;
}

make_phong_frame :: (root: *tgpu.Root, width, height: s32) -> frame: Phong_Frame, success: bool {
    frame.width = width;
    frame.height = height;

    frame.color, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = SMOKE_FORMAT,
        usage = .RenderAttachment | .CopySrc,
        label = "phong smoke colour",
    });

    if !success return .{}, false;

    frame.depth, success = create_phong_depth(root, width, height);

    if !success return .{}, false;

    return frame, true;
}

release_phong_frame :: (frame: *Phong_Frame) {
    release_phong_depth(*frame.depth);
    tgpu.release(*frame.color);

    frame.width = 0;
    frame.height = 0;
}

// Draws one full-lighting frame offscreen and reads it back as tightly packed RGBA rows.
phong_smoke_render :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                       scene: *Phong_Scene, frame: *Phong_Frame) -> [] u8 {
    if draw_phong(scene, *frame.depth, frame.color.native_view) != .Drawn {
        log_error("phong smoke: draw failed");
        return .[];
    }

    return webgpu_read_texture(instance, device, root.queue, frame.color.native_texture,
                               frame.width, frame.height);
}

// --- Overlapping-triangle depth fixture --------------------------------------------------------

// The near triangle is drawn first and the far one second; a depth test must keep the near colour
// in the overlap. Without depth state the far triangle replaces it.
PHONG_FIXTURE_CLEAR :: WGPUColor.{ 0, 0, 0, 1 };

PHONG_FIXTURE_NEAR_Z :: 0.25;
PHONG_FIXTURE_FAR_Z :: 0.75;

Phong_Fixture_Vertex :: struct {
    position: [3] float32;
    color: [4] float32;
}

// Three vertices for the near (red) triangle and three for the far (green) one. The two triangles
// cover most of the target and overlap in the middle.
create_phong_fixture_vertices :: () -> [6] Phong_Fixture_Vertex {
    vertices: [6] Phong_Fixture_Vertex;
    vertices = .[
        Phong_Fixture_Vertex.{
            position = float32.[-0.8, -0.8, PHONG_FIXTURE_NEAR_Z],
            color = float32.[1, 0, 0, 1],
        },
        Phong_Fixture_Vertex.{
            position = float32.[0.8, -0.8, PHONG_FIXTURE_NEAR_Z],
            color = float32.[1, 0, 0, 1],
        },
        Phong_Fixture_Vertex.{
            position = float32.[0, 0.8, PHONG_FIXTURE_NEAR_Z],
            color = float32.[1, 0, 0, 1],
        },
        Phong_Fixture_Vertex.{
            position = float32.[-0.8, -0.8, PHONG_FIXTURE_FAR_Z],
            color = float32.[0, 1, 0, 1],
        },
        Phong_Fixture_Vertex.{
            position = float32.[0.8, -0.8, PHONG_FIXTURE_FAR_Z],
            color = float32.[0, 1, 0, 1],
        },
        Phong_Fixture_Vertex.{
            position = float32.[0, 0.8, PHONG_FIXTURE_FAR_Z],
            color = float32.[0, 1, 0, 1],
        },
    ];

    return vertices;
}

PHONG_FIXTURE_VERTEX_WGSL :: #string WGSL
struct FixtureOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
};

@vertex
fn main(input: VertexInput) -> FixtureOutput {
    var output: FixtureOutput;
    output.position = vec4f(input.position, 1.0);
    output.color = input.color;
    return output;
}
WGSL

PHONG_FIXTURE_FRAGMENT_WGSL :: #string WGSL
@fragment
fn main(@location(0) color: vec4f) -> @location(0) vec4f {
    return color;
}
WGSL

// A clip-space triangle pipeline. `depth` selects the `.Less` depth state; the no-depth form is the
// negative control for the fixture.
create_phong_fixture_pipeline :: (root: *tgpu.Root, format: WGPUTextureFormat, depth: bool) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    vertex := tgpu.vertexFn(PHONG_FIXTURE_VERTEX_WGSL);
    fragment := tgpu.fragmentFn(PHONG_FIXTURE_FRAGMENT_WGSL);

    options := tgpu.RenderPipelineOptions.{
        inputs = .[tgpu.attribs(tgpu.vertexLayout(Phong_Fixture_Vertex))],
        vertex = vertex,
        fragment = fragment,
        targets = .{ format = format },
    };

    if depth options.depth_stencil = .{ format = PHONG_DEPTH_FORMAT };

    return tgpu.createRenderPipeline(root, options);
}

// Draws the near triangle and then the far one as two passes of one frame. The first pass clears
// colour and depth, the second loads both.
draw_phong_fixture :: (root: *tgpu.Root, pipeline: tgpu.Bound_Render_Pipeline, buffer: tgpu.Buffer,
                       depth: *Phong_Depth, color_view: WGPUTextureView,
                       depth_test: bool) -> tgpu.Draw_Outcome {
    state, bound := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
        .{
            layout = tgpu.vertexLayout(Phong_Fixture_Vertex),
            buffer = buffer,
        },
    ]);

    if !bound {
        log_error("phong smoke: could not bind the fixture vertices");
        return .Failed;
    }

    attach: tgpu.Color_Attachment;
    attach.view = color_view;
    attach.format = pipeline.color_format;
    attach.clear_value = PHONG_FIXTURE_CLEAR;

    depth_attach: tgpu.Depth_Attachment;
    depth_attach.view = depth.texture.native_view;

    near_target := tgpu.withColorAttachment(state, attach);

    if depth_test near_target = tgpu.withDepthAttachment(near_target, depth_attach);

    near_draw := tgpu.frameDraw(near_target, 3, 1, 0, 0);

    attach.load_op = .Load;
    depth_attach.load_op = .Load;

    far_target := tgpu.withColorAttachment(state, attach);

    if depth_test far_target = tgpu.withDepthAttachment(far_target, depth_attach);

    far_draw := tgpu.frameDraw(far_target, 3, 1, 3, 0);

    draws: [2] tgpu.Frame_Draw = .[near_draw, far_draw];

    return tgpu.drawMany(array_view(draws, 0, 2));
}

// --- Readback helpers --------------------------------------------------------------------------

pixel_at :: (pixels: [] u8, width: s64, x: s64, y: s64) -> [4] s32 {
    base := (y * width + x) * 4;

    return .[cast(s32) pixels[base], cast(s32) pixels[base + 1], cast(s32) pixels[base + 2],
             cast(s32) pixels[base + 3]];
}

pixel_matches :: (pixel: [4] s32, rgb: [3] s32, tolerance: s32) -> bool {
    return abs(pixel[0] - rgb[0]) <= tolerance &&
           abs(pixel[1] - rgb[1]) <= tolerance &&
           abs(pixel[2] - rgb[2]) <= tolerance &&
           abs(pixel[3] - 255) <= tolerance;
}

pixel_near :: (pixels: [] u8, base: s64, rgb: [3] s32, tolerance: s32) -> bool {
    return near(cast(s32) pixels[base], rgb[0], tolerance) &&
           near(cast(s32) pixels[base + 1], rgb[1], tolerance) &&
           near(cast(s32) pixels[base + 2], rgb[2], tolerance) &&
           near(cast(s32) pixels[base + 3], 255, tolerance);
}

near :: (value, expected, tolerance: s64) -> bool {
    return abs(value - expected) <= tolerance;
}
