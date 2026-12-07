// Resources, pipelines and frame recording for the picking cabinet.
//
// The scene pass writes the drawable colour and a location-1 R32Uint ID texture. A completed pick
// copies one ID texel into a staging buffer; a selection draws its meshes into a mask and a
// fullscreen edge pass adds the outline. One encoder and one submit carry every pass.
#import "Basic";
#import "Math";
#import "Extensions/Assets";
#import "Extensions/WebGPU";
#import "WGPU_Matrix";

CABINET_CLEAR :: WGPUColor.{ 0.06, 0.06, 0.08, 1 };

CABINET_ID_FORMAT :: WGPUTextureFormat.R32Uint;

CABINET_DEPTH_FORMAT :: WGPUTextureFormat.Depth24Plus;

CABINET_MASK_FORMAT :: WGPUTextureFormat.RGBA8Unorm;

CABINET_VERTEX_ASSET :: "assets/picking-cabinet/cabinet-vertex.wgsl";

CABINET_FRAGMENT_ASSET :: "assets/picking-cabinet/cabinet-fragment.wgsl";

CABINET_EDGE_ASSET :: "assets/picking-cabinet/edge.wgsl";

CABINET_PICK_ASSET :: "assets/picking-cabinet/pick.wgsl";

// The reference pick compute record: two signed texel coordinates in one 8-byte uniform.
Cabinet_Pick_Pixel :: struct {
    x: s32;
    y: s32;
}

cabinet_pick_pixel_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("CabinetPickPixel", 8, .[
        tgpu.uniformI32("x", 0),
        tgpu.uniformI32("y", 4),
    ], align = 8);
}

// The object uniform is 96 bytes: world at 0, colour at 64 and the unsigned ID at 80. The host
// record's #align gives WGSL's trailing padding without an extra stored member.
Cabinet_Object_Uniform :: struct {
    world: Mat4;
    color: [4] float32;
    id: u32 #align 16;
}

Cabinet_Camera_Uniform :: struct {
    viewProjection: Mat4;
}

cabinet_object_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("CabinetObject", 96, .[
        tgpu.uniformMat4x4f("world", 0),
        tgpu.uniformVec4f("color", 64),
        tgpu.uniformU32("id", 80),
    ]);
}

cabinet_camera_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("CabinetCamera", 64, .[
        tgpu.uniformMat4x4f("viewProjection", 0),
    ]);
}

Cabinet_Object :: struct {
    uniform: tgpu.Typed_Uniform(Cabinet_Object_Uniform);
    group: tgpu.BindGroup;
}

Cabinet_Targets :: struct {
    width: s32;
    height: s32;
    ids: tgpu.Texture;
    depth: tgpu.Texture;
    pick_group: tgpu.BindGroup;
    mask: tgpu.Texture;
    mask_group: tgpu.BindGroup;
    has_mask: bool;
}

Cabinet_Renderer :: struct {
    format: WGPUTextureFormat;
    vertex_source: string;
    fragment_source: string;
    edge_source: string;
    pick_source: string;
    camera: tgpu.Typed_Uniform(Cabinet_Camera_Uniform);
    scene_layout: tgpu.Shared_Bind_Group_Layout;
    edge_layout: tgpu.Shared_Bind_Group_Layout;
    pick_layout: tgpu.Shared_Bind_Group_Layout;
    pick_pixel: tgpu.Typed_Uniform(Cabinet_Pick_Pixel);
    pick_result: tgpu.Scalar_Storage(u32);
    vertex_buffer: tgpu.Buffer;
    objects: [MAX_CABINET_MESHES] Cabinet_Object;
    object_count: s64;
    scene_pipeline: tgpu.Bound_Render_Pipeline;
    mask_pipeline: tgpu.Bound_Render_Pipeline;
    edge_pipeline: tgpu.Bound_Render_Pipeline;
    pick_pipeline: tgpu.Compute_Pipeline;
    scene_states: [MAX_CABINET_MESHES] tgpu.Draw_State;
    mask_states: [MAX_CABINET_MESHES] tgpu.Draw_State;
    edge_state: tgpu.Draw_State;
    targets: Cabinet_Targets;
    pick: *Cabinet_Pick_State;
    submits: s64;
    presents: s64;
    maps: s64;
}

Cabinet_Pick_Request :: struct {
    token: u64;
    generation: u64;
    x: u32;
    y: u32;
}

// Lives at a stable address for the whole run. The map callback writes only this record.
Cabinet_Pick_State :: struct {
    buffer: WGPUBuffer;
    status: WGPUMapAsyncStatus;
    done: bool;
    pending: bool;
    token: u64;
    generation: u64;
}

cabinet_pick_mapped :: (status: WGPUMapAsyncStatus, message: WGPUStringView, userdata1: *void, userdata2: *void) #c_call {
    state := cast(*Cabinet_Pick_State) userdata1;
    if !state return;

    state.status = status;
    state.done = true;
}

cabinet_load_shader :: (path, kind: string) -> source: string, success: bool {
    bytes, loaded := load_asset(path);

    if !loaded || bytes.count == 0 {
        if loaded array_free(bytes);
        log_error("picking cabinet: missing or empty % shader '%'", kind, path);
        return "", false;
    }

    source = copy_string(cast(string) bytes);
    array_free(bytes);
    return source, true;
}

// Loads the staged WGSL and builds the geometry, uniforms, layouts, groups and all three pipelines.
cabinet_create_renderer :: (root: *tgpu.Root, scene: Cabinet_Scene, format: WGPUTextureFormat,
                            edge_path := CABINET_EDGE_ASSET) -> renderer: Cabinet_Renderer, success: bool {
    renderer.format = format;

    shader_ok: bool;
    renderer.vertex_source, shader_ok = cabinet_load_shader(CABINET_VERTEX_ASSET, "vertex");
    if !shader_ok { cabinet_release_renderer(*renderer); return .{}, false; }
    renderer.fragment_source, shader_ok = cabinet_load_shader(CABINET_FRAGMENT_ASSET, "fragment");
    if !shader_ok { cabinet_release_renderer(*renderer); return .{}, false; }
    renderer.edge_source, shader_ok = cabinet_load_shader(edge_path, "edge");
    if !shader_ok { cabinet_release_renderer(*renderer); return .{}, false; }
    renderer.pick_source, shader_ok = cabinet_load_shader(CABINET_PICK_ASSET, "pick");
    if !shader_ok { cabinet_release_renderer(*renderer); return .{}, false; }

    schema := tgpu.Schema.{ stride = CABINET_CUBE_STRIDE, align = 4 };
    renderer.vertex_buffer, success = tgpu.createBuffer(root, schema, scene.vertices, .Vertex | .CopyDst);
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    camera_value: Cabinet_Camera_Uniform;
    camera_value.viewProjection = identity();

    renderer.camera, success = tgpu.createUniform(root, Cabinet_Camera_Uniform, camera_value,
                                                  cabinet_camera_record());
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    renderer.scene_layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.uniformBinding("obj", Cabinet_Object_Uniform, cabinet_object_record(), .Vertex | .Fragment),
        tgpu.uniformBinding("camera", Cabinet_Camera_Uniform, cabinet_camera_record(), .Vertex),
    ]);
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    renderer.edge_layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.texture2DBinding("mask", .Fragment),
    ]);
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    renderer.pick_layout, success = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.texture2DBinding("ids", .Uint, CABINET_ID_FORMAT, .Compute),
        tgpu.uniformBinding("pixel", Cabinet_Pick_Pixel, cabinet_pick_pixel_record(), .Compute),
        tgpu.storageBufferBinding("result", u32, 1, .READ_WRITE, .Compute),
    ]);
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    pixel_value: Cabinet_Pick_Pixel;

    renderer.pick_pixel, success = tgpu.createUniform(root, Cabinet_Pick_Pixel, pixel_value,
                                                      cabinet_pick_pixel_record());
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    renderer.pick_result, success = tgpu.createScalarStorage(root, u32, 1);
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    renderer.pick_pipeline, success = tgpu.createComputePipeline(root, renderer.pick_source,
                                                                 *renderer.pick_layout);
    if !success { cabinet_release_renderer(*renderer); return .{}, false; }

    renderer.object_count = scene.mesh_count;
    object_record := cabinet_object_record();

    for index: 0..renderer.object_count - 1 {
        value := cabinet_object_value(scene, cast(s32) index);

        renderer.objects[index].uniform, success = tgpu.createUniform(root, Cabinet_Object_Uniform,
                                                                      value, object_record);
        if !success { cabinet_release_renderer(*renderer); return .{}, false; }

        renderer.objects[index].group, success = tgpu.createBindGroup(root, renderer.scene_layout,
            tgpu.Named_Entry.[
                tgpu.namedEntry("obj", renderer.objects[index].uniform),
                tgpu.namedEntry("camera", renderer.camera),
            ]);
        if !success { cabinet_release_renderer(*renderer); return .{}, false; }
    }

    if !cabinet_create_color_pipelines(root, *renderer) { cabinet_release_renderer(*renderer); return .{}, false; }

    return renderer, true;
}

cabinet_object_value :: (scene: Cabinet_Scene, mesh_index: s32) -> Cabinet_Object_Uniform {
    mesh := scene.meshes[mesh_index];
    value: Cabinet_Object_Uniform;
    value.world = scene.world[mesh.node];
    value.color = mesh.tint;
    value.id = cast(u32) (mesh_index + 1);
    return value;
}

// Creates the drawable-dependent scene and edge pipelines. The mask pipeline writes a fixed
// RGBA8Unorm target and survives a surface-format rebuild.
cabinet_create_color_pipelines :: (root: *tgpu.Root, renderer: *Cabinet_Renderer) -> bool {
    attributes: [2] WGPUVertexAttribute = .[
        .{ format = .Float32x3, offset = 0, shaderLocation = 0 },
        .{ format = .Unorm8x4, offset = 12, shaderLocation = 1 },
    ];

    options := tgpu.RenderPipelineOptions.{
        attribs = .{ schema = .{ stride = CABINET_CUBE_STRIDE, align = 4 }, attributes = attributes },
        vertex = tgpu.vertexFn(renderer.vertex_source),
        fragment = tgpu.fragmentFn(renderer.fragment_source),
        targets = .{ format = renderer.format, id_format = CABINET_ID_FORMAT },
        cull_mode = .Back,
        depth_stencil = .{ format = CABINET_DEPTH_FORMAT },
        shared_layout = *renderer.scene_layout,
    };

    success: bool;
    renderer.scene_pipeline, success = tgpu.createRenderPipeline(root, options);
    if !success return false;

    if !renderer.mask_pipeline.pipeline {
        mask_options := tgpu.RenderPipelineOptions.{
            attribs = .{ schema = .{ stride = CABINET_CUBE_STRIDE, align = 4 }, attributes = attributes },
            vertex = tgpu.vertexFn(renderer.vertex_source),
            fragment = tgpu.fragmentFn(renderer.fragment_source, "mask"),
            targets = .{ format = CABINET_MASK_FORMAT },
            cull_mode = .Back,
            depth_stencil = .{
                format = CABINET_DEPTH_FORMAT,
                depth_write_enabled = false,
                compare = .LessEqual,
            },
            shared_layout = *renderer.scene_layout,
        };

        renderer.mask_pipeline, success = tgpu.createRenderPipeline(root, mask_options);
        if !success return false;
    }

    edge_options := tgpu.RenderPipelineOptions.{
        vertex = tgpu.fullScreenTriangle(),
        fragment = tgpu.fragmentFn(renderer.edge_source),
        targets = .{ format = renderer.format },
        shared_layout = *renderer.edge_layout,
    };

    renderer.edge_pipeline, success = tgpu.createRenderPipeline(root, edge_options);
    if !success return false;

    return cabinet_bind_states(renderer);
}

// Rebinds the per-mesh states to the current pipelines. Object groups and IDs stay fixed.
cabinet_bind_states :: (renderer: *Cabinet_Renderer) -> bool {
    for index: 0..renderer.object_count - 1 {
        scene_state := tgpu.withVertexBuffer(renderer.scene_pipeline, 0, renderer.vertex_buffer);
        scene_state = tgpu.withBindGroup(scene_state, 0, renderer.objects[index].group);

        mask_state := tgpu.withVertexBuffer(renderer.mask_pipeline, 0, renderer.vertex_buffer);
        mask_state = tgpu.withBindGroup(mask_state, 0, renderer.objects[index].group);

        if !scene_state.pipeline.pipeline || !mask_state.pipeline.pipeline {
            log_error("picking cabinet: could not prepare mesh % state", index);
            return false;
        }

        renderer.scene_states[index] = scene_state;
        renderer.mask_states[index] = mask_state;
    }

    return cabinet_update_edge_state(renderer);
}

cabinet_update_edge_state :: (renderer: *Cabinet_Renderer) -> bool {
    if !renderer.targets.has_mask {
        renderer.edge_state = .{};
        return true;
    }

    renderer.edge_state = tgpu.withPipelineGroup(renderer.edge_pipeline, renderer.targets.mask_group);

    if !renderer.edge_state.pipeline.pipeline {
        log_error("picking cabinet: could not prepare the edge draw state");
        return false;
    }

    return true;
}

cabinet_write_objects :: (root: *tgpu.Root, renderer: *Cabinet_Renderer, scene: Cabinet_Scene) -> bool {
    for index: 0..renderer.object_count - 1 {
        if !tgpu.write(root, renderer.objects[index].uniform, cabinet_object_value(scene, cast(s32) index)) {
            return false;
        }
    }

    return true;
}

cabinet_write_camera :: (root: *tgpu.Root, renderer: *Cabinet_Renderer, view_projection: Mat4) -> bool {
    value: Cabinet_Camera_Uniform;
    value.viewProjection = view_projection;

    return tgpu.write(root, renderer.camera, value);
}

// Replaces every size-dependent attachment. An existing mask and its group are recreated first so
// the old group is released before the view and texture it borrows.
cabinet_recreate_targets :: (root: *tgpu.Root, renderer: *Cabinet_Renderer, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;

    old := renderer.targets;
    next: Cabinet_Targets;
    next.width = width;
    next.height = height;
    success: bool;

    next.ids, success = tgpu.createTexture(root, .{
        width = width, height = height, format = CABINET_ID_FORMAT,
        usage = .RenderAttachment | .TextureBinding, label = "picking cabinet ids",
    });
    if !success return false;

    // The sampled ID view and the pick uniforms change with the texture, so this group is rebuilt.
    next.pick_group, success = tgpu.createBindGroup(root, renderer.pick_layout, tgpu.Named_Entry.[
        tgpu.namedTexture2DEntry("ids", next.ids),
        tgpu.namedEntry("pixel", renderer.pick_pixel),
        tgpu.namedStorageEntry("result", renderer.pick_result),
    ]);

    if !success {
        tgpu.release(*next.ids);
        return false;
    }

    next.depth, success = tgpu.createTexture(root, .{
        width = width, height = height, format = CABINET_DEPTH_FORMAT,
        usage = .RenderAttachment, label = "picking cabinet depth",
    });
    if !success {
        tgpu.release(*next.pick_group);
        tgpu.release(*next.ids);
        return false;
    }

    if old.has_mask {
        next.mask, success = tgpu.createTexture(root, .{
            width = width, height = height, format = CABINET_MASK_FORMAT,
            usage = .RenderAttachment | .TextureBinding, label = "picking cabinet mask",
        });

        if success {
            next.mask_group, success = tgpu.createBindGroup(root, renderer.edge_layout,
                tgpu.Named_Entry.[tgpu.namedTexture2DEntry("mask", next.mask)]);
        }

        if !success {
            tgpu.release(*next.mask);
            tgpu.release(*next.pick_group);
            tgpu.release(*next.ids);
            tgpu.release(*next.depth);
            return false;
        }

        next.has_mask = true;
    }

    if old.has_mask {
        tgpu.release(*old.mask_group);
        tgpu.release(*old.mask);
    }

    tgpu.release(*old.pick_group);
    tgpu.release(*old.ids);
    tgpu.release(*old.depth);
    renderer.targets = next;

    return cabinet_update_edge_state(renderer);
}

// Creates the mask and its group on the first selection. The group borrows the texture's default
// view, so it is released first.
cabinet_ensure_mask :: (root: *tgpu.Root, renderer: *Cabinet_Renderer) -> bool {
    targets := *renderer.targets;

    if targets.has_mask return true;

    mask, mask_ok := tgpu.createTexture(root, .{
        width = targets.width, height = targets.height, format = CABINET_MASK_FORMAT,
        usage = .RenderAttachment | .TextureBinding, label = "picking cabinet mask",
    });
    if !mask_ok return false;

    group, group_ok := tgpu.createBindGroup(root, renderer.edge_layout,
        tgpu.Named_Entry.[tgpu.namedTexture2DEntry("mask", mask)]);

    if !group_ok {
        tgpu.release(*mask);
        return false;
    }

    renderer.targets.mask = mask;
    renderer.targets.mask_group = group;
    renderer.targets.has_mask = true;

    return cabinet_update_edge_state(renderer);
}

// Releases every resource the renderer owns. Shared by normal shutdown and partial creation failure.
cabinet_release_renderer :: (renderer: *Cabinet_Renderer) {
    cabinet_release_targets(renderer);

    tgpu.release(*renderer.scene_pipeline);
    tgpu.release(*renderer.mask_pipeline);
    tgpu.release(*renderer.edge_pipeline);
    tgpu.release(*renderer.pick_pipeline);

    for index: 0..renderer.object_count - 1 {
        tgpu.release(*renderer.objects[index].group);
        tgpu.release(*renderer.objects[index].uniform);
    }

    tgpu.release(*renderer.camera);
    tgpu.release(*renderer.pick_pixel);
    tgpu.release(*renderer.pick_result);
    tgpu.release(*renderer.vertex_buffer);
    tgpu.release(*renderer.scene_layout);
    tgpu.release(*renderer.edge_layout);
    tgpu.release(*renderer.pick_layout);

    if renderer.vertex_source.count free(renderer.vertex_source);
    if renderer.fragment_source.count free(renderer.fragment_source);
    if renderer.edge_source.count free(renderer.edge_source);
    if renderer.pick_source.count free(renderer.pick_source);

    renderer.* = .{};
}

cabinet_release_targets :: (renderer: *Cabinet_Renderer) {
    if renderer.targets.has_mask {
        tgpu.release(*renderer.targets.mask_group);
        tgpu.release(*renderer.targets.mask);
    }

    tgpu.release(*renderer.targets.pick_group);
    tgpu.release(*renderer.targets.ids);
    tgpu.release(*renderer.targets.depth);
    renderer.targets = .{};
    renderer.edge_state = .{};
}

// Replaces the two drawable-dependent pipelines after a surface-format change. The mask pipeline
// and every persistent resource, group and ID assignment are kept.
cabinet_rebuild_pipelines :: (root: *tgpu.Root, renderer: *Cabinet_Renderer,
                             format: WGPUTextureFormat) -> bool {
    tgpu.release(*renderer.scene_pipeline);
    tgpu.release(*renderer.edge_pipeline);
    renderer.format = format;

    return cabinet_create_color_pipelines(root, renderer);
}

// Records the scene, optional pick copy, optional mask and optional edge pass into one encoder and
// submits once. With a pick, the 1x1 copy is mapped after submission; the callback only marks the
// pick state.
cabinet_record_frame :: (root: *tgpu.Root, renderer: *Cabinet_Renderer, scene: Cabinet_Scene,
                         colour_view: WGPUTextureView, pick: *Cabinet_Pick_Request) -> bool {
    targets := *renderer.targets;

    if !colour_view || !targets.ids.native_view || !targets.depth.native_view {
        log_error("picking cabinet: the frame needs colour, ID and depth targets");
        return false;
    }

    if scene.selected_count > 0 && !cabinet_ensure_mask(root, renderer) return false;

    if pick && (!renderer.pick || !renderer.pick.buffer) {
        log_error("picking cabinet: a pick frame needs a staging buffer");
        return false;
    }

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);

    if !encoder {
        log_error("picking cabinet: could not create a command encoder");
        return false;
    }

    scene_colors: [2] WGPURenderPassColorAttachment;
    scene_colors[0].view = colour_view;
    scene_colors[0].loadOp = .Clear;
    scene_colors[0].storeOp = .Store;
    scene_colors[0].clearValue = CABINET_CLEAR;
    scene_colors[1].view = targets.ids.native_view;
    scene_colors[1].loadOp = .Clear;
    scene_colors[1].storeOp = .Store;
    scene_colors[1].clearValue = .{ 0, 0, 0, 0 };

    if !cabinet_begin_end_passes(encoder, root, renderer, scene, colour_view, scene_colors, pick) {
        wgpuCommandEncoderRelease(encoder);
        return false;
    }

    commands := wgpuCommandEncoderFinish(encoder, null);
    wgpuCommandEncoderRelease(encoder);

    if !commands {
        log_error("picking cabinet: could not finish the frame encoder");
        return false;
    }

    wgpuQueueSubmit(root.queue, 1, *commands);
    wgpuCommandBufferRelease(commands);

    renderer.submits += 1;

    if pick cabinet_begin_map(root, renderer, pick.*);

    return true;
}

cabinet_begin_end_passes :: (encoder: WGPUCommandEncoder, root: *tgpu.Root,
                             renderer: *Cabinet_Renderer, scene: Cabinet_Scene,
                             colour_view: WGPUTextureView,
                             scene_colors: [2] WGPURenderPassColorAttachment,
                             pick: *Cabinet_Pick_Request) -> bool {
    scene_depth: WGPURenderPassDepthStencilAttachment;
    scene_depth.view = renderer.targets.depth.native_view;
    scene_depth.depthLoadOp = .Clear;
    scene_depth.depthStoreOp = .Store;
    scene_depth.depthClearValue = 1.0;

    scene_desc: WGPURenderPassDescriptor;
    scene_desc.colorAttachmentCount = 2;
    scene_desc.colorAttachments = scene_colors.data;
    scene_desc.depthStencilAttachment = *scene_depth;

    scene_pass := wgpuCommandEncoderBeginRenderPass(encoder, *scene_desc);

    if !scene_pass {
        log_error("picking cabinet: could not begin the scene pass");
        return false;
    }

    for index: 0..renderer.object_count - 1 {
        if !tgpu.drawToPass(scene_pass, renderer.scene_states[index], CABINET_CUBE_VERTICES) {
            wgpuRenderPassEncoderEnd(scene_pass);
            wgpuRenderPassEncoderRelease(scene_pass);
            return false;
        }
    }

    wgpuRenderPassEncoderEnd(scene_pass);
    wgpuRenderPassEncoderRelease(scene_pass);

    // The reference order: scene, pick compute, mask, edge.
    if pick && !cabinet_encode_pick(encoder, root, renderer, pick) return false;

    if scene.selected_count == 0 return true;

    mask_colour: WGPURenderPassColorAttachment;
    mask_colour.view = renderer.targets.mask.native_view;
    mask_colour.loadOp = .Clear;
    mask_colour.storeOp = .Store;
    mask_colour.clearValue = .{ 0, 0, 0, 0 };

    mask_depth: WGPURenderPassDepthStencilAttachment;
    mask_depth.view = renderer.targets.depth.native_view;
    mask_depth.depthLoadOp = .Load;
    mask_depth.depthStoreOp = .Store;

    mask_desc: WGPURenderPassDescriptor;
    mask_desc.colorAttachmentCount = 1;
    mask_desc.colorAttachments = *mask_colour;
    mask_desc.depthStencilAttachment = *mask_depth;

    mask_pass := wgpuCommandEncoderBeginRenderPass(encoder, *mask_desc);

    if !mask_pass {
        log_error("picking cabinet: could not begin the mask pass");
        return false;
    }

    for index: 0..scene.selected_count - 1 {
        mesh_index := scene.selected_meshes[index];

        if !tgpu.drawToPass(mask_pass, renderer.mask_states[mesh_index], CABINET_CUBE_VERTICES) {
            wgpuRenderPassEncoderEnd(mask_pass);
            wgpuRenderPassEncoderRelease(mask_pass);
            return false;
        }
    }

    wgpuRenderPassEncoderEnd(mask_pass);
    wgpuRenderPassEncoderRelease(mask_pass);

    edge_colour: WGPURenderPassColorAttachment;
    edge_colour.view = colour_view;
    edge_colour.loadOp = .Load;
    edge_colour.storeOp = .Store;

    edge_desc: WGPURenderPassDescriptor;
    edge_desc.colorAttachmentCount = 1;
    edge_desc.colorAttachments = *edge_colour;

    edge_pass := wgpuCommandEncoderBeginRenderPass(encoder, *edge_desc);

    if !edge_pass {
        log_error("picking cabinet: could not begin the edge pass");
        return false;
    }

    drawn := tgpu.drawToPass(edge_pass, renderer.edge_state, 3);
    wgpuRenderPassEncoderEnd(edge_pass);
    wgpuRenderPassEncoderRelease(edge_pass);

    return drawn;
}

// Records the reference pick sequence into the open encoder: one compute dispatch loads the ID
// texel into the scalar result buffer, then a 4-byte buffer copy reaches the staging buffer.
cabinet_encode_pick :: (encoder: WGPUCommandEncoder, root: *tgpu.Root,
                        renderer: *Cabinet_Renderer, pick: *Cabinet_Pick_Request) -> bool {
    value: Cabinet_Pick_Pixel;
    value.x = cast(s32) pick.x;
    value.y = cast(s32) pick.y;

    if !tgpu.write(root, renderer.pick_pixel, value) return false;

    dispatch, prepared := tgpu.prepareComputeDispatch(renderer.pick_pipeline,
                                                      renderer.targets.pick_group, 1);
    if !prepared return false;

    pass_desc: WGPUComputePassDescriptor;
    pass := wgpuCommandEncoderBeginComputePass(encoder, *pass_desc);

    if !pass {
        log_error("picking cabinet: could not begin the pick compute pass");
        return false;
    }

    recorded := tgpu.dispatchToPass(pass, dispatch);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);

    if !recorded return false;

    wgpuCommandEncoderCopyBufferToBuffer(encoder, renderer.pick_result.buffer.native_buffer, 0,
                                        renderer.pick.buffer, 0, 4);
    return true;
}

// Starts the non-blocking map. The staging buffer stays unavailable until the callback runs and the
// result is consumed.
cabinet_begin_map :: (root: *tgpu.Root, renderer: *Cabinet_Renderer, pick: Cabinet_Pick_Request) {
    state := renderer.pick;
    state.done = false;
    state.pending = true;
    state.token = pick.token;
    state.generation = pick.generation;

    info: WGPUBufferMapCallbackInfo;
    info.mode = .AllowProcessEvents;
    info.callback = cabinet_pick_mapped;
    info.userdata1 = state;

    wgpuBufferMapAsync(state.buffer, .Read, 0, 4, info);
    renderer.maps += 1;
}

// Reads and unmaps a completed result. The caller compares the token and generation before using
// it; a failed map reports and leaves the current selection intact.
cabinet_finish_pick :: (renderer: *Cabinet_Renderer, id: *u32) -> finished: bool, ok: bool {
    state := renderer.pick;

    if !state.done return false, false;

    state.done = false;
    state.pending = false;

    if state.status != .Success {
        log_error("picking cabinet: mapping the pick buffer failed (%)", state.status);
        return true, false;
    }

    data := wgpuBufferGetConstMappedRange(state.buffer, 0, 4);

    if !data {
        log_error("picking cabinet: the mapped pick range is null");
        wgpuBufferUnmap(state.buffer);
        return true, false;
    }

    id.* = (cast(*u32) data).*;
    wgpuBufferUnmap(state.buffer);

    return true, true;
}

cabinet_pick_current :: (pick: Cabinet_Pick_State, token, generation: u64) -> bool {
    return pick.token == token && pick.generation == generation;
}

// Teardown waits for an outstanding map so its callback cannot outlive the staging buffer.
cabinet_complete_pending_pick :: (instance: WGPUInstance, renderer: *Cabinet_Renderer) {
    state := renderer.pick;

    if !state || !state.pending return;

    for 0..1000 {
        wgpuInstanceProcessEvents(instance);
        if state.done break;
        sleep_milliseconds(1);
    }

    if state.done {
        wgpuBufferUnmap(state.buffer);
        state.done = false;
    }

    state.pending = false;
}
