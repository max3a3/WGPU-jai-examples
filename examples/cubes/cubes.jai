// Shared cubes example for the windowed and offscreen entry points.
// Section order follows ts-reference/cubes.ts. The entry points own initialization and the frame loop.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";
#import "WGPU_Matrix";

// Data Structures

// position: vec4f, color: vec4f. Both are supported by the reflected vertex layout.
Cubes_Vertex :: struct {
    position: [4] float32;
    color: [4] float32;
}

// Two mat4x4f back to back: 128 bytes, 16-aligned. `Mat4` is column-major, so it uploads as-is.
Camera_Data :: struct {
    view: Mat4;
    projection: Mat4;
}

// The WGSL struct and member offsets for the camera record. The host fields say nothing about
// being matrices; this record does, and the shared layout emits the same struct.
camera_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Camera", 128, .[
        tgpu.uniformMat4x4f("view", 0),
        tgpu.uniformMat4x4f("projection", 64),
    ]);
}

CUBES_OBJECT_COUNT :: 3;

// An indexed cube: four corners per face (24 vertices) and thirty-six indices.
CUBE_VERTEX_COUNT :: 24;

CUBE_INDEX_COUNT :: 36;

CUBES_CUBE_COUNT :: 2;

PLANE_VERTEX_COUNT :: 6;

// Instance records follow the scene object order: two cubes, then the plane.
INSTANCE_CUBE_ONE :: 0;
INSTANCE_CUBE_TWO :: 1;
INSTANCE_PLANE :: 2;

// One instance record: the model matrix as four column vectors, then the tint. 80 bytes; the
// matrix columns are exactly `Mat4.values[0..15]`, so translation is in `model_col3`.
Cube_Instance :: struct {
    model_col0: [4] float32;
    model_col1: [4] float32;
    model_col2: [4] float32;
    model_col3: [4] float32;
    tint: [4] float32;
}

// One instance record from a column-major model matrix.
cube_instance :: (model: Mat4, tint: [4] float32) -> Cube_Instance {
    instance: Cube_Instance;
    instance.model_col0 = .[model.values[0], model.values[1], model.values[2], model.values[3]];
    instance.model_col1 = .[model.values[4], model.values[5], model.values[6], model.values[7]];
    instance.model_col2 = .[model.values[8], model.values[9], model.values[10], model.values[11]];
    instance.model_col3 = .[model.values[12], model.values[13], model.values[14], model.values[15]];
    instance.tint = tint;

    return instance;
}

Cubes_Scene :: struct {
    camera: tgpu.Typed_Uniform(Camera_Data);
    camera_control: cubes_support.Orbit_Camera;
    cube_mesh: tgpu.Buffer;
    plane_mesh: tgpu.Buffer;
    index_buffer: tgpu.Buffer;
    instance_buffer: tgpu.Buffer;
    instances: [CUBES_OBJECT_COUNT] Cube_Instance;
    cube_state: tgpu.Draw_State;
    plane_state: tgpu.Draw_State;
    camera_group: tgpu.BindGroup;
    layout: tgpu.Shared_Bind_Group_Layout;
    pipeline: tgpu.Bound_Render_Pipeline;
    format: WGPUTextureFormat;
    sample_count: u32;
    cube_translations: [CUBES_CUBE_COUNT] Vector3;
    cube_rotations: [CUBES_CUBE_COUNT] Mat4;
}

// Scene Setup

// The cached projection. `cubes_support.orbit_set_aspect` recomputes it when the drawable aspect changes.
camera_projection :: (camera: cubes_support.Orbit_Camera) -> Mat4 {
    return camera.projection;
}

camera_data :: (camera: cubes_support.Orbit_Camera) -> Camera_Data {
    data: Camera_Data;
    data.view = cubes_support.orbit_view(camera);
    data.projection = camera_projection(camera);

    return data;
}

// Geometry Creation

// One face's six vertices, in the order the positions are listed. Colour is assigned per emitted
// vertex, so repeated positions on the two triangles still receive different colours.
create_face :: (positions: [] [4] float32, rng: *u32, flat: bool, color: [4] float32) -> [6] Cubes_Vertex {
    vertices: [6] Cubes_Vertex;

    if positions.count != 6 {
        log_error("cubes: create_face needs six positions, got %", positions.count);
        return vertices;
    }

    for position: positions {
        vertex: Cubes_Vertex;
        vertex.position = position;
        vertex.color = color;
        if !flat vertex.color = random_color(rng);
        vertices[it_index] = vertex;
    }

    return vertices;
}

// Four corners per face, in the upstream `CUBE_FACES` order (front, back, right, left, top,
// bottom) and winding. Faces do not share vertices, so a face keeps its own colours; positions are
// repeated the way the upstream sample repeats them.
cube_positions :: () -> [CUBE_VERTEX_COUNT][4] float32 {
    positions: [CUBE_VERTEX_COUNT][4] float32;
    positions = .[
        float32.[-1, -1,  1, 1], float32.[ 1, -1,  1, 1],   // front
        float32.[ 1,  1,  1, 1], float32.[-1,  1,  1, 1],
        float32.[ 1, -1, -1, 1], float32.[-1, -1, -1, 1],   // back
        float32.[-1,  1, -1, 1], float32.[ 1,  1, -1, 1],
        float32.[ 1, -1,  1, 1], float32.[ 1, -1, -1, 1],   // right
        float32.[ 1,  1, -1, 1], float32.[ 1,  1,  1, 1],
        float32.[-1, -1, -1, 1], float32.[-1, -1,  1, 1],   // left
        float32.[-1,  1,  1, 1], float32.[-1,  1, -1, 1],
        float32.[-1,  1,  1, 1], float32.[ 1,  1,  1, 1],   // top
        float32.[ 1,  1, -1, 1], float32.[-1,  1, -1, 1],
        float32.[-1, -1, -1, 1], float32.[ 1, -1, -1, 1],   // bottom
        float32.[ 1, -1,  1, 1], float32.[-1, -1,  1, 1],
    ];

    return positions;
}

// Each face is the upstream `base, base + 1, base + 2, base, base + 2, base + 3`.
create_cube_indices :: () -> [CUBE_INDEX_COUNT] u16 {
    indices: [CUBE_INDEX_COUNT] u16;
    indices = u16.[
        0,  1,  2,   0,  2,  3,   // front
        4,  5,  6,   4,  6,  7,   // back
        8,  9, 10,   8, 10, 11,   // right
       12, 13, 14,  12, 14, 15,   // left
       16, 17, 18,  16, 18, 19,   // top
       20, 21, 22,  20, 22, 23,   // bottom
    ];

    return indices;
}

create_cube :: (rng: *u32, flat: bool, color: [4] float32) -> [CUBE_VERTEX_COUNT] Cubes_Vertex {
    vertices: [CUBE_VERTEX_COUNT] Cubes_Vertex;
    positions := cube_positions();

    for position: positions {
        vertices[it_index].position = position;
        vertices[it_index].color = color;
        if !flat vertices[it_index].color = random_color(rng);
    }

    return vertices;
}

create_plane :: (rng: *u32, flat: bool, color: [4] float32) -> [6] Cubes_Vertex {
    positions: [6][4] float32;
    positions = .[
        float32.[-1, 0,  1, 1],
        float32.[ 1, 0,  1, 1],
        float32.[ 1, 0, -1, 1],
        float32.[-1, 0,  1, 1],
        float32.[ 1, 0, -1, 1],
        float32.[-1, 0, -1, 1],
    ];

    return create_face(positions, rng, flat, color);
}

// Seeded deterministic random number in [0, 1).
next_random :: (state: *u32) -> float32 {
    state.* = cast(u32) ((cast(u64) state.* * 1_664_525 + 1_013_904_223) & 0xFFFF_FFFF);

    return cast(float32) (state.* >> 8) * (1.0 / 16_777_216.0);
}

random_color :: (rng: *u32) -> [4] float32 {
    return .[next_random(rng), next_random(rng), next_random(rng), 1.0];
}

// Transform Helpers

// Translation then rotation, as in `getCubeTransform`.
cube_model :: (offset: Vector3, rotation: Mat4) -> Mat4 {
    return multiply(translation(offset), rotation);
}

// Translation then scale, as in `getPlaneTransform`.
plane_model :: (offset, extent: Vector3) -> Mat4 {
    return multiply(translation(offset), scaling(extent));
}

// Buffers and Bind Groups

// Creates the camera, one shared cube mesh, the plane mesh, the shared index buffer, one instance
// buffer holding all three object records, and the camera-only layout and group. The pipeline and
// draw states are created later, after the render targets.
create_cubes_scene :: (root: *tgpu.Root, format: WGPUTextureFormat, flat_colors := false, seed: u32 = 1) -> scene: Cubes_Scene, success: bool {
    if !root || root.closed {
        log_error("cubes: create_cubes_scene needs a live root");
        return .{}, false;
    }

    scene.format = format;
    scene.sample_count = CUBES_SAMPLE_COUNT;
    scene.camera_control = cubes_support.orbit_start(xyz(12, 5, 12), xyz(0, 0, 0), 1);

    scene.camera, success = tgpu.createUniform(root, Camera_Data, camera_data(scene.camera_control),
                                               camera_record());

    if !success return .{}, false;

    // Flat smoke: white geometry with one red, green and blue tint per object. Windowed: one seeded
    // per-vertex pattern on each mesh, distinct cube tints and a neutral plane tint.
    tints: [CUBES_OBJECT_COUNT][4] float32;
    tints = .[
        float32.[1, 0, 0, 1],
        float32.[0, 1, 0, 1],
        float32.[0, 0, 1, 1],
    ];

    if !flat_colors {
        tints = .[
            float32.[1.0, 0.85, 0.7, 1.0],
            float32.[0.7, 0.9, 1.0, 1.0],
            float32.[1, 1, 1, 1],
        ];
    }

    white := float32.[1, 1, 1, 1];
    rng := seed;

    // One 24-vertex cube mesh for both cubes, one plane mesh, and the shared cube index list.
    cube_vertices := create_cube(*rng, flat_colors, white);
    cube_indices := create_cube_indices();
    plane_vertices := create_plane(*rng, flat_colors, white);

    scene.cube_mesh, success = tgpu.createVertexBuffer(root, cube_vertices);
    if !success return .{}, false;

    scene.plane_mesh, success = tgpu.createVertexBuffer(root, plane_vertices);
    if !success return .{}, false;

    scene.index_buffer, success = tgpu.createIndexBuffer(root, cube_indices);
    if !success return .{}, false;

    // One instance stream in object order: cube 1, cube 2, plane.
    scene.cube_translations[INSTANCE_CUBE_ONE] = xyz(-2, 0, 0);
    scene.cube_translations[INSTANCE_CUBE_TWO] = xyz(2, 0, 0);
    scene.cube_rotations[INSTANCE_CUBE_ONE] = IDENTITY;
    scene.cube_rotations[INSTANCE_CUBE_TWO] = IDENTITY;

    scene.instances[INSTANCE_CUBE_ONE] = cube_instance(
        cube_model(scene.cube_translations[INSTANCE_CUBE_ONE], scene.cube_rotations[INSTANCE_CUBE_ONE]),
        tints[INSTANCE_CUBE_ONE]);
    scene.instances[INSTANCE_CUBE_TWO] = cube_instance(
        cube_model(scene.cube_translations[INSTANCE_CUBE_TWO], scene.cube_rotations[INSTANCE_CUBE_TWO]),
        tints[INSTANCE_CUBE_TWO]);
    scene.instances[INSTANCE_PLANE] = cube_instance(plane_model(xyz(0, -2, 0), xyz(5, 1, 5)),
                                                    tints[INSTANCE_PLANE]);

    scene.instance_buffer, success = tgpu.createVertexBuffer(root, scene.instances);
    if !success return .{}, false;

    // One camera-only layout and one group, reused by both draw states.
    bindings: [1] tgpu.Uniform_Binding = .[
        tgpu.uniformBinding("camera", Camera_Data, camera_record()),
    ];

    scene.layout, success = tgpu.bindGroupLayout(root, bindings);

    if !success return .{}, false;

    entries: [1] tgpu.Named_Entry = .[tgpu.namedEntry("camera", scene.camera)];

    scene.camera_group, success = tgpu.createBindGroup(root, scene.layout, entries);

    if !success return .{}, false;

    return scene, true;
}

// Textures

CUBES_SAMPLE_COUNT :: 4;

CUBES_DEPTH_FORMAT :: WGPUTextureFormat.Depth24Plus;

// The per-size attachments: a 4x multisampled colour target and a matching depth target.
Cubes_Targets :: struct {
    depth: tgpu.Texture;
    msaa: tgpu.Texture;
    width: s32;
    height: s32;
}

create_cubes_targets :: (root: *tgpu.Root, width, height: s32, format: WGPUTextureFormat) -> targets: Cubes_Targets, success: bool {
    targets.width = width;
    targets.height = height;

    targets.depth, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = CUBES_DEPTH_FORMAT,
        sample_count = CUBES_SAMPLE_COUNT,
        label = "cubes depth",
    });

    if !success return .{}, false;

    targets.msaa, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = format,
        sample_count = CUBES_SAMPLE_COUNT,
        label = "cubes msaa",
    });

    if !success return .{}, false;

    return targets, true;
}

release_cubes_targets :: (targets: *Cubes_Targets) {
    tgpu.release(*targets.msaa);
    tgpu.release(*targets.depth);

    targets.width = 0;
    targets.height = 0;
}

// Recreates the depth and colour targets when the drawable size changed. Returns true when the
// targets already match the size.
recreate_cubes_targets :: (root: *tgpu.Root, targets: *Cubes_Targets, width, height: s32, format: WGPUTextureFormat) -> bool {
    if targets.msaa.root && targets.width == width && targets.height == height return true;

    release_cubes_targets(targets);

    created, success := create_cubes_targets(root, width, height, format);

    if !success return false;

    targets.* = created;

    return true;
}

// Shaders and Pipeline

// The uniform struct and bindings are generated from the shared layout, and `VertexInput` from the
// mesh and instance streams; this stage only contains the arithmetic.
CUBES_VERTEX_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
};

@vertex
fn main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let model = mat4x4f(input.model_col0, input.model_col1, input.model_col2, input.model_col3);
    output.position = camera.projection * camera.view * model * input.position;
    output.color = input.color * input.tint;
    return output;
}
WGSL

CUBES_FRAGMENT_WGSL :: #string WGSL
@fragment
fn main(@location(0) color: vec4f) -> @location(0) vec4f {
    return color;
}
WGSL

// Builds the pipeline for the shared layout and the two vertex streams: the mesh stream at
// `.Vertex` and the instance record at `.Instance`.
create_cubes_pipeline :: (root: *tgpu.Root, layout: *tgpu.Shared_Bind_Group_Layout, format: WGPUTextureFormat, depth: bool, sample_count: u32) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    vertex := tgpu.vertexFn(CUBES_VERTEX_WGSL);
    fragment := tgpu.fragmentFn(CUBES_FRAGMENT_WGSL);

    mesh_layout := tgpu.vertexLayout(Cubes_Vertex);
    instance_layout := tgpu.vertexLayout(Cube_Instance, .Instance);

    options := tgpu.RenderPipelineOptions.{
        inputs = .[tgpu.attribs(mesh_layout), tgpu.attribs(instance_layout)],
        vertex = vertex,
        fragment = fragment,
        targets = .{ format = format },
        multisample_count = sample_count,
        shared_layout = layout,
    };

    if depth options.depth_stencil = .{ format = CUBES_DEPTH_FORMAT };

    return tgpu.createRenderPipeline(root, options);
}

// Rebinds the meshes, the instance stream, the camera group and the cube index buffer to
// `pipeline` and makes it the scene pipeline. Used for the initial setup, the depth-free negative
// control and a surface-format rebuild.
use_cubes_pipeline :: (scene: *Cubes_Scene, pipeline: tgpu.Bound_Render_Pipeline) -> bool {
    mesh_layout := tgpu.vertexLayout(Cubes_Vertex);
    instance_layout := tgpu.vertexLayout(Cube_Instance, .Instance);

    cube_state, cube_ok := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
        .{ layout = mesh_layout, buffer = scene.cube_mesh },
        .{ layout = instance_layout, buffer = scene.instance_buffer },
    ]);

    if !cube_ok {
        log_error("cubes: could not bind the cube mesh and instance stream");
        return false;
    }

    cube_state = tgpu.withBindGroup(cube_state, 0, scene.camera_group);
    cube_state = tgpu.withIndexBuffer(cube_state, scene.index_buffer);

    plane_state, plane_ok := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
        .{ layout = mesh_layout, buffer = scene.plane_mesh },
        .{ layout = instance_layout, buffer = scene.instance_buffer },
    ]);

    if !plane_ok {
        log_error("cubes: could not bind the plane mesh and instance stream");
        return false;
    }

    plane_state = tgpu.withBindGroup(plane_state, 0, scene.camera_group);

    if !cube_state.pipeline.pipeline || !plane_state.pipeline.pipeline {
        log_error("cubes: could not prepare the draw states");
        return false;
    }

    scene.cube_state = cube_state;
    scene.plane_state = plane_state;
    scene.pipeline = pipeline;

    return true;
}

// Render Loop

// One object pass. The cubes use the index buffer and the shared instance stream; the plane uses
// the same stream without indices. `first_instance` selects this object's record and
// `instance_count` is 2 for the batched cube pass. `clear` selects clear or load for both
// attachments.
make_instance_draw :: (scene: *Cubes_Scene, object_index: s32, instance_count: u32, first_instance: u32,
                       targets: *Cubes_Targets, clear: bool, clear_color: WGPUColor,
                       resolve_view: WGPUTextureView, resolve_context: *tgpu.Canvas_Context,
                       depth_enabled: bool) -> draw: tgpu.Frame_Draw, success: bool {
    attachment: tgpu.Color_Attachment;
    attachment.view = targets.msaa.native_view;
    attachment.resolve_view = resolve_view;
    attachment.resolve_context = resolve_context;
    attachment.format = targets.msaa.format;

    depth: tgpu.Depth_Attachment;
    depth.view = targets.depth.native_view;

    if clear {
        attachment.clear_value = clear_color;
    } else {
        attachment.load_op = .Load;
        depth.load_op = .Load;
    }

    state := scene.plane_state;
    if object_index != INSTANCE_PLANE state = scene.cube_state;

    target := tgpu.withColorAttachment(state, attachment);

    if !target.state.pipeline.pipeline {
        log_error("cubes: could not prepare the colour attachment");
        return .{}, false;
    }

    if depth_enabled target = tgpu.withDepthAttachment(target, depth);

    if object_index == INSTANCE_PLANE {
        return tgpu.frameDraw(target, PLANE_VERTEX_COUNT, instance_count, 0, first_instance), true;
    }

    return tgpu.frameDrawIndexed(target, CUBE_INDEX_COUNT, instance_count, 0, 0, first_instance), true;
}

// How one entry of `order` becomes a pass. Adjacent cube records [0, 1] coalesce into one
// two-instance pass; every other entry is one one-instance pass. `consumed` is the number of order
// entries the pass covers.
pass_span :: (order: [] s32, position: s64) -> consumed: s64, instance_count: u32 {
    if position + 1 < order.count && order[position] == INSTANCE_CUBE_ONE &&
       order[position + 1] == INSTANCE_CUBE_TWO {
        return 2, 2;
    }

    return 1, 1;
}

// The number of passes `draw_cubes` records for `order`. The window's [0, 1, 2] order is two.
cubes_pass_count :: (order: [] s32) -> s64 {
    count: s64;
    position: s64;

    while position < order.count {
        consumed, _ := pass_span(order, position);
        count += 1;
        position += consumed;
    }

    return count;
}

// Draws the objects named by `order`. The first pass clears colour to `clear` and depth to 1; later
// passes load both, which is how objects occlude each other. Adjacent cube records [0, 1] become
// one two-instance pass; any other cube entry is its own one-instance pass, with `first_instance`
// naming its record. Exactly one of `resolve_view` and `resolve_context` may be non-null; a null
// resolve target draws directly into the multisampled target (unresolved, for a clear-only check).
draw_cubes :: (scene: *Cubes_Scene, targets: *Cubes_Targets, order: [] s32, clear: WGPUColor,
               resolve_view: WGPUTextureView = null, resolve_context: *tgpu.Canvas_Context = null) -> tgpu.Draw_Outcome {
    if order.count == 0 || order.count > CUBES_OBJECT_COUNT {
        log_error("cubes: draw order has % entries", order.count);
        return .Failed;
    }

    draws: [CUBES_OBJECT_COUNT] tgpu.Frame_Draw;
    count: s64;
    position: s64;

    while position < order.count {
        object_index := order[position];

        if object_index < 0 || object_index >= CUBES_OBJECT_COUNT {
            log_error("cubes: draw order names object %", object_index);
            return .Failed;
        }

        consumed, instance_count := pass_span(order, position);

        draw, draw_ok := make_instance_draw(scene, object_index, instance_count, cast(u32) object_index,
                                            targets, count == 0, clear, resolve_view,
                                            resolve_context, scene.pipeline.has_depth);

        if !draw_ok return .Failed;

        draws[count] = draw;
        count += 1;
        position += consumed;
    }

    // One acquire, one submit and one present for the whole frame.
    return tgpu.drawMany(array_view(draws, 0, count));
}

// Interaction

// Rebuilds the two cube records from the current rotations and uploads the whole instance array.
// The plane record and every tint are left as they are.
write_cube_instances :: (root: *tgpu.Root, scene: *Cubes_Scene) -> bool {
    for index: 0..CUBES_CUBE_COUNT - 1 {
        tint := scene.instances[index].tint;
        scene.instances[index] = cube_instance(
            cube_model(scene.cube_translations[index], scene.cube_rotations[index]), tint);
    }

    return tgpu.write(root, scene.instance_buffer, scene.instances);
}

// Example Controls

// An orbit camera. `radius`, `yaw` and `pitch` describe its position around `target`; the view is
// derived on demand and the projection is cached until the aspect changes.
// The delta rotation for one drag: yaw then pitch, applied in front of the accumulated rotation.
rotation_delta :: (dx, dy: float) -> Mat4 {
    yaw := rotationY(-dx * 0.003);
    pitch := rotationX(-dy * 0.003);

    return multiply(yaw, pitch);
}

// Rotates both cubes by the same delta and uploads their instance records.
rotate_cubes :: (root: *tgpu.Root, scene: *Cubes_Scene, dx, dy: float) -> bool {
    delta := rotation_delta(dx, dy);

    for index: 0..CUBES_CUBE_COUNT - 1 {
        scene.cube_rotations[index] = delta * scene.cube_rotations[index];
    }

    return write_cube_instances(root, scene);
}

// Writes the camera block for the current orbit parameters. The projection is reused unless the
// aspect changed.
write_cubes_camera :: (root: *tgpu.Root, scene: *Cubes_Scene, aspect: float) -> bool {
    cubes_support.orbit_set_aspect(*scene.camera_control, aspect);

    return tgpu.write(root, scene.camera, camera_data(scene.camera_control));
}

PITCH_LIMIT :: PI / 2 - 0.01;

// Jai Helpers

// A rotation about a unit axis, via the wgpu-matrix `axisRotation`.
rotation_about :: (axis: Vector3, angle: float) -> Mat4 {
    return axisRotation(axis, angle);
}

#scope_file

tgpu :: #import "T_WGPU";

cubes_support :: #import "Example_Support";
