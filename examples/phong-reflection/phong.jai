// Shared scene for the windowed and offscreen phong-reflection entry points.
//
// The section order follows `ts-reference/phong-reflection.ts`: schemas, parameters, model loading,
// camera state, shaders, then the pipeline and frame. The model OBJ is loaded and uploaded once; the
// camera and lighting uniforms, the shared bind group layout and its one group live for the whole
// scene. A per-size depth texture is created and recreated by the entry points.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
#import "WGPU_Matrix";
#load "model.jai";
#load "camera.jai";

// Background and depth state, as in the reference.
PHONG_CLEAR :: WGPUColor.{ 28.0 / 255.0, 28.0 / 255.0, 28.0 / 255.0, 1.0 };

PHONG_DEPTH_FORMAT :: WGPUTextureFormat.Depth24Plus;

PHONG_INITIAL_EYE :: xyz(-10, 4, -8);
PHONG_TARGET :: xyz(0, 1, 0);

// Data Structures

// The reference's five named values. The three vec3s align to 16; ambient strength occupies the
// fourth word of the last vector and the record rounds to 64 bytes.
Light_Data :: struct {
    light_color: [3] float32 #align 16;
    light_direction: [3] float32 #align 16;
    ambient_color: [3] float32 #align 16;
    ambient_strength: float32;
    specular_exponent: float32;
}

light_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("ExampleControls", 64, .[
        tgpu.uniformVec3f("light_color", 0),
        tgpu.uniformVec3f("light_direction", 16),
        tgpu.uniformVec3f("ambient_color", 32),
        tgpu.uniformF32("ambient_strength", 44),
        tgpu.uniformF32("specular_exponent", 48),
    ]);
}

// The reference defaults, in TypeScript field order.
initial_lighting :: () -> Light_Data {
    light: Light_Data;
    light.light_color = float32.[0.8, 0.8, 0.8];
    light.light_direction = float32.[0.0, 7.0, -7.0];
    light.ambient_color = float32.[1.0, 0.7, 0.0];
    light.ambient_strength = 0.5;
    light.specular_exponent = 8.0;

    return light;
}

// Scene

Phong_Scene :: struct {
    camera: tgpu.Typed_Uniform(Phong_Camera_Data);
    lighting: tgpu.Typed_Uniform(Light_Data);
    camera_control: Phong_Camera;
    mesh: tgpu.Buffer;
    vertex_count: u32;
    vertex_layout: tgpu.Vertex_Input_Layout;
    layout: tgpu.Shared_Bind_Group_Layout;
    group: tgpu.BindGroup;
    pipeline: tgpu.Bound_Render_Pipeline;
    state: tgpu.Draw_State;
    format: WGPUTextureFormat;
}

create_phong_scene :: (root: *tgpu.Root, format: WGPUTextureFormat, path := PHONG_MODEL_PATH) -> scene: Phong_Scene, success: bool {
    if !root || root.closed {
        log_error("phong: create_phong_scene needs a live root");
        return .{}, false;
    }

    mesh, loaded := load_phong_object(path);

    if !loaded return .{}, false;

    // The GPU upload happens in `createVertexBuffer`; the CPU copy is not needed afterwards.
    defer array_free(mesh.vertices);

    if mesh.vertices.count == 0 || mesh.vertices.count % 3 != 0 {
        log_error("phong: the loaded mesh has % vertices, not whole triangles", mesh.vertices.count);
        return .{}, false;
    }

    print("phong: model % vertices, % triangles from %\n",
          mesh.vertices.count, mesh.triangle_count, path);

    scene.format = format;
    scene.vertex_count = cast(u32) mesh.vertices.count;
    scene.vertex_layout = tgpu.vertexLayout(Phong_Vertex);
    scene.camera_control = phong_camera_start(PHONG_INITIAL_EYE, PHONG_TARGET, 1);

    scene.mesh, success = tgpu.createVertexBuffer(root, mesh.vertices);

    if !success return .{}, false;

    scene.camera, success = tgpu.createUniform(root, Phong_Camera_Data, phong_camera_data(scene.camera_control),
                                               phong_camera_record());

    if !success return .{}, false;

    scene.lighting, success = tgpu.createUniform(root, Light_Data, initial_lighting(), light_record());

    if !success return .{}, false;

    // One shared layout: the camera is read by both stages for the view direction, the lighting
    // only by the fragment stage.
    bindings: [2] tgpu.Uniform_Binding = .[
        tgpu.uniformBinding("camera", Phong_Camera_Data, phong_camera_record(), .Vertex | .Fragment),
        tgpu.uniformBinding("lighting", Light_Data, light_record(), .Fragment),
    ];

    scene.layout, success = tgpu.bindGroupLayout(root, bindings);

    if !success return .{}, false;

    entries: [2] tgpu.Named_Entry = .[
        tgpu.namedEntry("camera", scene.camera),
        tgpu.namedEntry("lighting", scene.lighting),
    ];

    scene.group, success = tgpu.createBindGroup(root, scene.layout, entries);

    if !success return .{}, false;

    return scene, true;
}

write_phong_lighting :: (root: *tgpu.Root, scene: *Phong_Scene, light: Light_Data) -> bool {
    return tgpu.write(root, scene.lighting, light);
}

// Reuses the cached projection unless the drawable aspect changed.
write_phong_camera :: (root: *tgpu.Root, scene: *Phong_Scene, aspect: float) -> bool {
    phong_camera_support.orbit_set_aspect(*scene.camera_control, aspect);

    return tgpu.write(root, scene.camera, phong_camera_data(scene.camera_control));
}

// Shaders

// The uniform structs and bindings are generated from the shared layout, and `VertexInput` from the
// mesh; this stage only contains the arithmetic. The model transform is the identity, so the input
// position is already the world position.
PHONG_VERTEX_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) canvas_position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) world_normal: vec3f,
};

@vertex
fn main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.canvas_position = camera.view_projection * vec4f(input.modelPosition, 1.0);
    output.world_position = input.modelPosition;
    output.world_normal = input.modelNormal;
    return output;
}
WGSL

// Ambient, diffuse and specular in the reference order, with the interpolated normal.
PHONG_FRAGMENT_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) canvas_position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) world_normal: vec3f,
};

@fragment
fn main(input: VertexOutput) -> @location(0) vec4f {
    let light_color = normalize(lighting.light_color);
    let light_direction = normalize(lighting.light_direction);
    let ambient_color = lighting.ambient_color;
    let ambient_strength = lighting.ambient_strength;
    let specular_exponent = lighting.specular_exponent;

    // Ambient: constant base light, independent of the surface orientation.
    let ambient = ambient_color * ambient_strength;

    // Diffuse: light scattered by the surface, scaled by the cosine to the light.
    let cos_theta = dot(input.world_normal, light_direction);
    let diffuse = light_color * max(0.0, cos_theta);

    // Specular: the mirror direction's alignment with the eye, raised to a power.
    let reflection_direction = reflect(light_direction * -1.0, input.world_normal);
    let view_direction = normalize(camera.position.xyz - input.world_position);
    let specular = light_color * pow(max(0.0, dot(reflection_direction, view_direction)), specular_exponent);

    return vec4f(ambient + diffuse + specular, 1.0);
}
WGSL

// The same scene with only the ambient term, used by the smoke test to isolate the contribution of
// the directional light.
PHONG_AMBIENT_FRAGMENT_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) canvas_position: vec4f,
    @location(0) world_position: vec3f,
    @location(1) world_normal: vec3f,
};

@fragment
fn main(input: VertexOutput) -> @location(0) vec4f {
    return vec4f(lighting.ambient_color * lighting.ambient_strength, 1.0);
}
WGSL

// Pipeline

create_phong_pipeline :: (root: *tgpu.Root, scene: *Phong_Scene) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    return phong_build_pipeline(root, scene, PHONG_FRAGMENT_WGSL);
}

create_phong_ambient_pipeline :: (root: *tgpu.Root, scene: *Phong_Scene) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    return phong_build_pipeline(root, scene, PHONG_AMBIENT_FRAGMENT_WGSL);
}

// Rebinds the model mesh and the one camera/lighting group, making `pipeline` the scene pipeline.
// Used for initial setup and a surface-format rebuild.
use_phong_pipeline :: (scene: *Phong_Scene, pipeline: tgpu.Bound_Render_Pipeline) -> bool {
    state, bound := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
        .{
            layout = scene.vertex_layout,
            buffer = scene.mesh,
        },
    ]);

    if !bound {
        log_error("phong: could not bind the model mesh");
        return false;
    }

    state = tgpu.withBindGroup(state, 0, scene.group);

    if !state.pipeline.pipeline {
        log_error("phong: could not prepare the draw state");
        return false;
    }

    scene.state = state;
    scene.pipeline = pipeline;

    return true;
}

// Depth attachment

Phong_Depth :: struct {
    texture: tgpu.Texture;
    width: s32;
    height: s32;
}

create_phong_depth :: (root: *tgpu.Root, width, height: s32) -> depth: Phong_Depth, success: bool {
    depth.width = width;
    depth.height = height;

    depth.texture, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = PHONG_DEPTH_FORMAT,
        label = "phong depth",
    });

    if !success return .{}, false;

    return depth, true;
}

release_phong_depth :: (depth: *Phong_Depth) {
    tgpu.release(*depth.texture);

    depth.width = 0;
    depth.height = 0;
}

// Recreates the depth texture for a new drawable size, releasing the old one first. Returns true
// when the depth target already matches the size.
recreate_phong_depth :: (root: *tgpu.Root, depth: *Phong_Depth, width, height: s32) -> bool {
    if depth.texture.root && depth.width == width && depth.height == height return true;

    release_phong_depth(depth);

    created, success := create_phong_depth(root, width, height);

    if !success return false;

    depth.* = created;

    return true;
}

// Frame

// One phong pass. A canvas is drawn into directly (the pipeline is single-sample); an offscreen
// frame names a readable colour view. The depth attachment clears to 1 and stores the result.
draw_phong :: (scene: *Phong_Scene, depth: *Phong_Depth, color_view: WGPUTextureView = null,
               canvas: *tgpu.Canvas_Context = null) -> tgpu.Draw_Outcome {
    attachment: tgpu.Color_Attachment;
    attachment.clear_value = PHONG_CLEAR;
    attachment.format = scene.format;

    if canvas attachment.context = canvas;
    else if color_view attachment.view = color_view;
    else {
        log_error("phong: a draw needs a colour view or a canvas context");
        return .Failed;
    }

    if !depth.texture.native_view {
        log_error("phong: a phong draw needs a depth texture");
        return .Failed;
    }

    depth_attachment: tgpu.Depth_Attachment;
    depth_attachment.view = depth.texture.native_view;

    target := tgpu.withColorAttachment(scene.state, attachment);
    target = tgpu.withDepthAttachment(target, depth_attachment);

    if !target.state.pipeline.pipeline {
        log_error("phong: could not prepare the colour and depth attachments");
        return .Failed;
    }

    return tgpu.draw(target, scene.vertex_count);
}

#scope_file

// Shared pipeline creation for the full and ambient-only fragment stages. Pipeline preparation
// prepends the shared layout's stage-visible declarations to both bodies.
phong_build_pipeline :: (root: *tgpu.Root, scene: *Phong_Scene, fragment_wgsl: string) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    vertex := tgpu.vertexFn(PHONG_VERTEX_WGSL);
    fragment := tgpu.fragmentFn(fragment_wgsl);

    options := tgpu.RenderPipelineOptions.{
        inputs = .[tgpu.attribs(scene.vertex_layout)],
        vertex = vertex,
        fragment = fragment,
        targets = .{ format = scene.format },
        shared_layout = *scene.layout,
    };

    options.depth_stencil = .{ format = PHONG_DEPTH_FORMAT };

    return tgpu.createRenderPipeline(root, options);
}

#scope_file

tgpu :: #import "T_WGPU";
