// Pipelines and prepared draw states for the point-light scene. The shadow pipeline is depth-only
// and sample-count independent; the scene and marker pipelines carry the drawable colour format,
// 4x MSAA and depth state and are rebuilt when the surface format changes.
#import "Basic";
#import "Extensions/WebGPU";

POINT_LIGHT_MESH_LAYOUT :: () -> tgpu.Vertex_Input_Layout {
    return tgpu.vertexLayout(Point_Light_Vertex);
}

POINT_LIGHT_INSTANCE_LAYOUT :: () -> tgpu.Vertex_Input_Layout {
    return tgpu.vertexLayout(Point_Light_Instance, .Instance);
}

create_point_light_shadow_pipeline :: (root: *tgpu.Root, scene: *Point_Light_Scene) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    options := tgpu.RenderPipelineOptions.{
        inputs = .[tgpu.attribs(POINT_LIGHT_MESH_LAYOUT()), tgpu.attribs(POINT_LIGHT_INSTANCE_LAYOUT())],
        vertex = tgpu.vertexFn(POINT_LIGHT_SHADOW_VERTEX_WGSL),
        fragment = tgpu.fragmentFn(POINT_LIGHT_SHADOW_FRAGMENT_WGSL,
                                   constants = .[
                                       tgpu.pipelineConstantF32("SHADOW_FAR", scene.shadow_far),
                                   ]),
        depth_stencil = .{ format = POINT_LIGHT_SHADOW_FORMAT },
        depth_only = true,
        shared_layout = *scene.camera_light_layout,
    };

    return tgpu.createRenderPipeline(root, options);
}

// Creates the scene colour pipeline with one constant set. The smoke's rejection fixtures use it
// too, so they build the production pipeline shape. The option arrays stay in this frame until
// creation returns.
create_point_light_scene_pipeline :: (root: *tgpu.Root, scene: *Point_Light_Scene,
                                      constants: [] tgpu.Pipeline_Constant) -> tgpu.Bound_Render_Pipeline, success: bool {
    options := tgpu.RenderPipelineOptions.{
        inputs = .[tgpu.attribs(POINT_LIGHT_MESH_LAYOUT()), tgpu.attribs(POINT_LIGHT_INSTANCE_LAYOUT())],
        vertex = tgpu.vertexFn(POINT_LIGHT_SCENE_VERTEX_WGSL),
        fragment = tgpu.fragmentFn(POINT_LIGHT_SCENE_FRAGMENT_WGSL, constants = constants),
        targets = .{ format = scene.format },
        depth_stencil = .{ format = POINT_LIGHT_SHADOW_FORMAT },
        multisample_count = POINT_LIGHT_SAMPLE_COUNT,
        shared_layout = *scene.scene_layout,
    };

    return tgpu.createRenderPipeline(root, options);
}

create_point_light_color_pipelines :: (root: *tgpu.Root, scene: *Point_Light_Scene) -> scene_pipeline: tgpu.Bound_Render_Pipeline, marker_pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    scene_constants: [] tgpu.Pipeline_Constant = .[
        tgpu.pipelineConstantF32("SHADOW_FAR", scene.shadow_far),
        tgpu.pipelineConstantU32("PCF_SAMPLES", cast(u32) scene.pcf_samples),
    ];

    scene_pipeline, success = create_point_light_scene_pipeline(root, scene, scene_constants);
    if !success return .{}, .{}, false;

    marker_options := tgpu.RenderPipelineOptions.{
        inputs = .[tgpu.attribs(POINT_LIGHT_MESH_LAYOUT())],
        vertex = tgpu.vertexFn(POINT_LIGHT_MARKER_VERTEX_WGSL),
        fragment = tgpu.fragmentFn(POINT_LIGHT_MARKER_FRAGMENT_WGSL),
        targets = .{ format = scene.format },
        depth_stencil = .{ format = POINT_LIGHT_SHADOW_FORMAT },
        multisample_count = POINT_LIGHT_SAMPLE_COUNT,
        shared_layout = *scene.camera_light_layout,
    };

    marker_pipeline, success = tgpu.createRenderPipeline(root, marker_options);
    if !success return .{}, .{}, false;

    return scene_pipeline, marker_pipeline, true;
}

// Creates all three pipelines and the prepared states that borrow them.
create_point_light_pipelines :: (root: *tgpu.Root, scene: *Point_Light_Scene) -> bool {
    shadow, shadow_ok := create_point_light_shadow_pipeline(root, scene);
    if !shadow_ok return false;

    color, marker, color_ok := create_point_light_color_pipelines(root, scene);
    if !color_ok return false;

    scene.shadow_pipeline = shadow;
    scene.scene_pipeline = color;
    scene.marker_pipeline = marker;

    return use_point_light_pipelines(scene);
}

// Rebinds the geometry, groups and index buffer to the current pipelines. Used after creation and
// after a surface-format rebuild of the colour pipelines.
use_point_light_pipelines :: (scene: *Point_Light_Scene) -> bool {
    mesh_layout := POINT_LIGHT_MESH_LAYOUT();
    instance_layout := POINT_LIGHT_INSTANCE_LAYOUT();

    for index: 0..5 {
        state, bound := tgpu.bindVertexBuffers(scene.shadow_pipeline, tgpu.Vertex_Binding.[
            .{ layout = mesh_layout, buffer = scene.mesh },
            .{ layout = instance_layout, buffer = scene.instance_buffer },
        ]);

        if !bound {
            log_error("point light: could not bind the shadow streams");
            return false;
        }

        state = tgpu.withBindGroup(state, 0, scene.face_groups[index]);
        state = tgpu.withIndexBuffer(state, scene.index_buffer);

        if !state.pipeline.pipeline {
            log_error("point light: could not prepare shadow state %", index);
            return false;
        }

        scene.shadow_states[index] = state;
    }

    scene_state, scene_ok := tgpu.bindVertexBuffers(scene.scene_pipeline, tgpu.Vertex_Binding.[
        .{ layout = mesh_layout, buffer = scene.mesh },
        .{ layout = instance_layout, buffer = scene.instance_buffer },
    ]);

    if !scene_ok {
        log_error("point light: could not bind the scene streams");
        return false;
    }

    scene_state = tgpu.withBindGroup(scene_state, 0, scene.scene_group);
    scene_state = tgpu.withIndexBuffer(scene_state, scene.index_buffer);

    marker_state, marker_ok := tgpu.bindVertexBuffers(scene.marker_pipeline, tgpu.Vertex_Binding.[
        .{ layout = mesh_layout, buffer = scene.mesh },
    ]);

    if !marker_ok {
        log_error("point light: could not bind the marker stream");
        return false;
    }

    marker_state = tgpu.withBindGroup(marker_state, 0, scene.indicator_group);
    marker_state = tgpu.withIndexBuffer(marker_state, scene.index_buffer);

    if !scene_state.pipeline.pipeline || !marker_state.pipeline.pipeline {
        log_error("point light: could not prepare the colour states");
        return false;
    }

    scene.scene_state = scene_state;
    scene.marker_state = marker_state;

    return true;
}

#scope_file

tgpu :: #import "T_WGPU";
