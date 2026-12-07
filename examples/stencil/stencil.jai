// Shared stencil scene: WGSL stages, one shared vertex layout with an identity group for the mask
// writer and an animated group for the colour draw, and the two-pass frame.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";

STENCIL_FORMAT :: WGPUTextureFormat.Stencil8;

// The shared layout prepends `var<uniform> rotation: vec4f`.
STENCIL_VERTEX_WGSL :: #string WGSL
const VERTICES = array<vec2f, 3>(
    vec2f(0.0, 0.5),
    vec2f(-0.5, -0.5),
    vec2f(0.5, -0.5),
);

const UVS = array<vec2f, 3>(
    vec2f(0.5, 1.0),
    vec2f(0.0, 0.0),
    vec2f(1.0, 0.0),
);

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var output: VertexOutput;
    let matrix = mat2x2f(rotation.xy, rotation.zw);
    output.position = vec4f(matrix * VERTICES[vertex_index], 0.0, 1.0);
    output.uv = UVS[vertex_index];
    return output;
}
WGSL

STENCIL_FRAGMENT_WGSL :: #string WGSL
@fragment
fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
    return vec4f(uv, 0.0, 1.0);
}
WGSL

// The drawable clears to opaque black.
STENCIL_CLEAR :: WGPUColor.{ 0.0, 0.0, 0.0, 1.0 };

Stencil_Scene :: struct {
    width: s32;
    height: s32;
    format: WGPUTextureFormat;
    stencil: tgpu.Texture;
    mask_pending: bool;
    identity: tgpu.Typed_Uniform([4] float32);
    rotation: tgpu.Typed_Uniform([4] float32);
    layout: tgpu.Shared_Bind_Group_Layout;
    identity_group: tgpu.BindGroup;
    rotation_group: tgpu.BindGroup;
    writer_pipeline: tgpu.Bound_Render_Pipeline;
    color_pipeline: tgpu.Bound_Render_Pipeline;
    writer_state: tgpu.Draw_State;
    color_state: tgpu.Draw_State;
}

// Both rotation columns in one vec4f, in column order: (cos, -sin, sin, cos).
stencil_rotation_columns :: (angle: float) -> [4] float32 {
    cosine := cos(angle);
    sine := sin(angle);
    return .[cosine, -sine, sine, cosine];
}

// Builds the uniforms, shared layout, groups and both pipelines. No texture is allocated until a
// positive drawable extent is known.
stencil_create :: (root: *tgpu.Root, format: WGPUTextureFormat) -> scene: Stencil_Scene, success: bool {
    scene.format = format;

    scene.identity, success = tgpu.createUniform(root, [4] float32, float32.[1.0, 0.0, 0.0, 1.0]);
    if !success { stencil_release(*scene); return .{}, false; }

    scene.rotation, success = tgpu.createUniform(root, [4] float32, float32.[1.0, 0.0, 0.0, 1.0]);
    if !success { stencil_release(*scene); return .{}, false; }

    scene.layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.uniformBinding("rotation", [4] float32, .Vertex),
    ]);
    if !success { stencil_release(*scene); return .{}, false; }

    scene.identity_group, success = tgpu.createBindGroup(root, scene.layout,
        tgpu.Named_Entry.[tgpu.namedEntry("rotation", scene.identity)]);
    if !success { stencil_release(*scene); return .{}, false; }

    // Two buffer identities keep the batched draws from observing one final upload.
    scene.rotation_group, success = tgpu.createBindGroup(root, scene.layout,
        tgpu.Named_Entry.[tgpu.namedEntry("rotation", scene.rotation)]);
    if !success { stencil_release(*scene); return .{}, false; }

    scene.writer_pipeline, success = tgpu.createRenderPipeline(root, .{
        vertex = tgpu.vertexFn(STENCIL_VERTEX_WGSL),
        stencil_only = true,
        depth_stencil = .{
            format = STENCIL_FORMAT,
            stencil_front = .{ pass_op = .Replace },
        },
        shared_layout = *scene.layout,
    });
    if !success { stencil_release(*scene); return .{}, false; }

    scene.writer_state = tgpu.withStencilReference(
        tgpu.withPipelineGroup(scene.writer_pipeline, scene.identity_group), 1);
    if !scene.writer_state.pipeline.pipeline {
        log_error("stencil: could not prepare the mask writer state");
        stencil_release(*scene);
        return .{}, false;
    }

    if !stencil_build_color_pipeline(root, *scene, format) {
        stencil_release(*scene);
        return .{}, false;
    }

    return scene, true;
}

// Builds the stencil-tested colour pipeline and its draw state. A surface-format change rebuilds
// only this pipeline; the mask writer and the two uniforms survive.
stencil_build_color_pipeline :: (root: *tgpu.Root, scene: *Stencil_Scene, format: WGPUTextureFormat) -> bool {
    success: bool;

    scene.color_pipeline, success = tgpu.createRenderPipeline(root, .{
        vertex = tgpu.vertexFn(STENCIL_VERTEX_WGSL),
        fragment = tgpu.fragmentFn(STENCIL_FRAGMENT_WGSL),
        targets = .{ format = format },
        depth_stencil = .{
            format = STENCIL_FORMAT,
            stencil_front = .{ compare = .Equal },
        },
        shared_layout = *scene.layout,
    });

    if !success return false;

    scene.color_state = tgpu.withStencilReference(
        tgpu.withPipelineGroup(scene.color_pipeline, scene.rotation_group), 1);

    if !scene.color_state.pipeline.pipeline {
        log_error("stencil: could not prepare the colour draw state");
        return false;
    }

    scene.format = format;
    return true;
}

stencil_rebuild_color_pipeline :: (root: *tgpu.Root, scene: *Stencil_Scene, format: WGPUTextureFormat) -> bool {
    tgpu.release(*scene.color_pipeline);
    return stencil_build_color_pipeline(root, scene, format);
}

// Replaces the mask for a new drawable extent. The replacement starts pending, so the next frame
// writes it before testing it.
stencil_resize :: (root: *tgpu.Root, scene: *Stencil_Scene, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;

    next, next_ok := tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = STENCIL_FORMAT,
        usage = .RenderAttachment,
        label = "stencil mask",
    });
    if !next_ok return false;

    tgpu.release(*scene.stencil);
    scene.stencil = next;
    scene.width = width;
    scene.height = height;
    scene.mask_pending = true;

    return true;
}

stencil_write_angle :: (root: *tgpu.Root, scene: *Stencil_Scene, angle: float) -> bool {
    return tgpu.write(root, scene.rotation, stencil_rotation_columns(angle));
}

// Records the pending mask writer and the colour test as one frame. The writer clears and stores
// the stencil value 1; the colour pass loads it and shades only where it compares equal.
stencil_render :: (scene: *Stencil_Scene, color: tgpu.Color_Attachment,
                   width, height: s32) -> tgpu.Draw_Outcome {
    if width <= 0 || height <= 0 return .Skipped;

    if !scene.stencil.root {
        log_error("stencil: the mask texture has not been allocated");
        return .Failed;
    }

    side := cast(float32) min(width, height);

    writer_state := tgpu.withCenteredViewport(scene.writer_state, cast(float32) width,
                                              cast(float32) height, side, side);
    writer_target := tgpu.withStencilOnlyTarget(writer_state, .{
        texture = scene.stencil,
        clear_value = 0,
        load_op = .Clear,
        store_op = .Store,
    });

    if !writer_target.state.pipeline.pipeline {
        log_error("stencil: could not prepare the mask writer target");
        return .Failed;
    }

    color_state := tgpu.withCenteredViewport(scene.color_state, cast(float32) width,
                                             cast(float32) height, side, side);
    color_target := tgpu.withColorAttachment(color_state, color);

    if !color_target.state.pipeline.pipeline {
        log_error("stencil: could not prepare the colour target");
        return .Failed;
    }

    test_target := tgpu.withStencilAttachment(color_target, .{
        texture = scene.stencil,
        load_op = .Load,
        store_op = .Store,
    });

    if !test_target.state.pipeline.pipeline {
        log_error("stencil: could not attach the stencil mask");
        return .Failed;
    }

    outcome: tgpu.Draw_Outcome;

    if scene.mask_pending {
        draws: [2] tgpu.Frame_Draw = .[
            tgpu.frameDraw(writer_target, 3),
            tgpu.frameDraw(test_target, 3),
        ];
        outcome = tgpu.drawMany(draws);
    } else {
        draws: [1] tgpu.Frame_Draw = .[tgpu.frameDraw(test_target, 3)];
        outcome = tgpu.drawMany(draws);
    }

    // A skipped surface frame keeps the pending write for the next successful one.
    if outcome == .Drawn && scene.mask_pending scene.mask_pending = false;

    return outcome;
}

stencil_release :: (scene: *Stencil_Scene) {
    tgpu.release(*scene.color_pipeline);
    tgpu.release(*scene.writer_pipeline);
    tgpu.release(*scene.identity_group);
    tgpu.release(*scene.rotation_group);
    tgpu.release(*scene.identity);
    tgpu.release(*scene.rotation);
    tgpu.release(*scene.layout);
    tgpu.release(*scene.stencil);

    scene.* = .{};
}
