// Client procedure order mirrors SceneGraph.js: init, update, handle_resize.
#import "Basic";
#import "Compiler";
#import "Extensions/Assets";
ogpu :: #import "OGPU";

SCENEGRAPH_ASSET :: "assets/ogpu/scenegraph.wgsl";
SCENEGRAPH_DEBUG :: #run get_build_options().stack_trace;
NUM_SHAPES :: 50;

Shape :: struct {
    mesh: *ogpu.Mesh;
    speed: float;
}

Scene_Graph :: struct {
    renderer: ogpu.Renderer;
    camera: ogpu.Camera;
    orbit: ogpu.Orbit;
    scene: ogpu.Transform;
    sphere, box: ogpu.Geometry;
    shader: ogpu.Shader;
    shapes: [NUM_SHAPES + 1] Shape;
    shape_count: s64;
    random_state: u32;
    suspended := true;
    updates: u64;
}

// Caller owns stable storage and calls deinit even when initialization fails.
init :: (graph: *Scene_Graph, options: ogpu.Renderer_Options, width, height: s32,
         seed: u32 = 36, shader_path := SCENEGRAPH_ASSET,
         fail_mesh_at: s64 = -1) -> bool {
    graph.* = .{};
    graph.random_state = seed;
    if !ogpu.init_renderer(*graph.renderer, options) return false;
    ogpu.renderer_set_clear_color(*graph.renderer, .{ r = 1, g = 1, b = 1, a = 1 });

    aspect := 1.0;
    if width > 0 && height > 0 aspect = cast(float) width / cast(float) height;
    ogpu.init_camera(*graph.camera, .{ aspect = aspect, fov_degrees = 35 });
    ogpu.set_position(*graph.camera.transform, .{ 0, 1, 7 });
    ogpu.look_at(*graph.camera, .{});
    ogpu.init_orbit(*graph.orbit, *graph.camera);

    ogpu.init_transform(*graph.scene);
    sphere_ok: bool;
    graph.sphere, sphere_ok = ogpu.create_sphere(*graph.renderer.gpu, .{ radius = 0.15 });
    if !sphere_ok return false;
    box_ok: bool;
    graph.box, box_ok = ogpu.create_box(*graph.renderer.gpu, .{ size = 0.3 });
    if !box_ok return false;

    bytes, loaded := load_asset(shader_path);
    defer array_free(bytes);
    if !loaded || bytes.count == 0 {
        log_error("OGPU SceneGraph: missing or empty shader '%'", shader_path);
        return false;
    }
    if !ogpu.init_shader(*graph.shader, *graph.renderer.gpu, .{
        label = "scene-graph-shader", code = cast(string) bytes,
        layouts = *graph.renderer.engine_layouts, cache = *graph.renderer.layout_cache,
    }) return false;

    root := make_mesh(graph, *graph.sphere, fail_mesh_at);
    if !root return false;
    graph.shapes[0].speed = -0.5;
    if !ogpu.set_parent(*root.transform, *graph.scene) return false;
    for index: 1..NUM_SHAPES {
        use_cube := scene_random(graph) > 0.5;
        geometry := ifx use_cube then *graph.box else *graph.sphere;
        mesh := make_mesh(graph, geometry, fail_mesh_at);
        if !mesh return false;
        // Draw random values in the same order as JS, including the parent index last.
        scaling := scene_random(graph) * 0.3 + 0.7;
        ogpu.set_scale(*mesh.transform, .{ scaling, scaling, scaling });
        position := ogpu.Vec3.{
            (scene_random(graph) - 0.5) * 3,
            (scene_random(graph) - 0.5) * 3,
            (scene_random(graph) - 0.5) * 3,
        };
        ogpu.set_position(*mesh.transform, position);
        graph.shapes[index].speed = (scene_random(graph) - 0.5) * 0.7;
        parent := cast(s64) (scene_random(graph) * cast(float) index);
        if !ogpu.set_parent(*mesh.transform, *graph.shapes[parent].mesh.transform) return false;
    }

    return handle_resize(graph, width, height);
}

// Only successful renders consume an animation/orbit step. Suspended frames retain input/inertia.
update :: (graph: *Scene_Graph, target: *ogpu.Offscreen_Target = null) -> ogpu.Render_Status {
    if graph.suspended return .SUSPENDED;
    previous: [NUM_SHAPES + 1] ogpu.Euler_Angles;
    for shape, index: graph.shapes {
        if !shape.mesh continue;
        previous[index] = shape.mesh.rotation;
        shape.mesh.rotation.y += 0.03 * shape.speed;
        shape.mesh.rotation.x += 0.04 * shape.speed;
        shape.mesh.rotation.z += 0.01 * shape.speed;
    }

    status: ogpu.Render_Status;
    if target {
        status = ogpu.renderer_render_scene(*graph.renderer, *graph.scene, *graph.camera, target);
    } else {
        status = ogpu.renderer_frame(*graph.renderer, *graph.scene, *graph.camera);
    }
    if status != .DRAWN {
        for shape, index: graph.shapes {
            if shape.mesh ogpu.set_rotation(*shape.mesh.transform, previous[index]);
        }
        return status;
    }
    if graph.renderer.pipelines.failures != 0 return .FAILED;
    ogpu.update_orbit(*graph.orbit);
    graph.updates += 1;
    return .DRAWN;
}

// Main refreshes the surface before passing its current physical dimensions here.
handle_resize :: (graph: *Scene_Graph, width, height: s32) -> bool {
    graph.suspended = width <= 0 || height <= 0;
    if graph.suspended return true;
    graph.camera.aspect = cast(float) width / cast(float) height;
    ogpu.update_projection_matrix(*graph.camera);
    return ogpu.renderer_resize(*graph.renderer, width, height);
}

deinit :: (graph: *Scene_Graph) {
    index := graph.shape_count;
    while index > 0 {
        index -= 1;
        ogpu.destroy_mesh(graph.shapes[index].mesh);
    }
    ogpu.deinit_transform(*graph.scene);
    ogpu.deinit_camera(*graph.camera);
    // Drop cached pipelines before the shader and layouts they were built from.
    ogpu.clear_pipeline_registry(*graph.renderer.pipelines);
    ogpu.destroy_shader(*graph.shader);
    ogpu.destroy_geometry(*graph.box);
    ogpu.destroy_geometry(*graph.sphere);
    ogpu.destroy_renderer(*graph.renderer);
    graph.* = .{};
}

#scope_file

make_mesh :: (graph: *Scene_Graph, geometry: *ogpu.Geometry, fail_mesh_at: s64) -> *ogpu.Mesh {
    #if SCENEGRAPH_DEBUG {
        if graph.shape_count == fail_mesh_at return null;
    }
    mesh, created := ogpu.create_mesh(.{
        label = tprint("shape-%", graph.shape_count), geometry = geometry, shader = *graph.shader,
    });
    if !created return null;
    graph.shapes[graph.shape_count].mesh = mesh;
    graph.shape_count += 1;
    return mesh;
}

// A reproducible local distribution; Math.random has no portable seed contract.
scene_random :: (graph: *Scene_Graph) -> float {
    graph.random_state = cast(u32) ((cast(u64) graph.random_state * 1_664_525 + 1_013_904_223) & 0xffff_ffff);
    return cast(float) (graph.random_state >> 8) / 16_777_216.0;
}
