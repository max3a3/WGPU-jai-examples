#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "File";
#import "System";
#import "String";
#import "Extensions/WebGPU";
#import "Extensions/Image";
support :: #import "Example_Support";
#load "scenegraph.jai";
#load "smoke_renderer.jai";
#load "smoke_checks.jai";
#load "smoke_fixture.jai";

checks, failures: s64;

main :: () {
    ok := run_smoke();
    report := make_leak_report();
    count, bytes: s64;
    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }
    if count != 0 log_leak_report(report);
    print("ogpu scenegraph smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if !ok || count != 0 exit(1);
}

run_smoke :: () -> bool {
    if !run_renderer_smoke() return false;
    instance := wgpuCreateInstance(null);
    if !instance return false;
    defer wgpuInstanceRelease(instance);
    adapter := webgpu_request_adapter(instance);
    if !adapter return false;
    defer wgpuAdapterRelease(adapter);
    device := support.request_device(instance, adapter);
    if !device return false;
    defer wgpuDeviceRelease(device);
    queue := wgpuDeviceGetQueue(device);
    defer wgpuQueueRelease(queue);

    wgpuDevicePushErrorScope(device, .Validation);
    scene_ok := run_scene_checks(instance, device, queue);
    error_type, message := webgpu_pop_error_scope(instance, device);
    sgcheck(error_type == .NoError, "scene validation: %: %", error_type, message);
    print("ogpu scenegraph smoke: % checks, % failed\n", checks, failures);
    return scene_ok && failures == 0;
}

run_scene_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    graph: Scene_Graph;
    defer deinit(*graph);
    if !sgcheck(init(*graph, .{ device = device, queue = queue, format = .RGBA8Unorm },
                     320, 240), "scene init failed") return false;
    check_topology(*graph);
    target, target_ok := ogpu.create_offscreen_target(*graph.renderer.gpu, .{ width = 320, height = 240 });
    if !sgcheck(target_ok, "offscreen target failed") return false;
    defer ogpu.destroy_offscreen_target(*target);
    if !check_per_draw_growth(*graph.renderer.gpu) return false;
    sgcheck(update(*graph, *target) == .DRAWN, "first scene frame failed");
    if !sgcheck(graph.renderer.prepared.count > 0 && graph.renderer.pipelines.failures == 0,
                "scene produced no draws or failed a pipeline") return false;
    if !check_owners_and_retirement(*graph, *target) return false;
    first := webgpu_read_texture(instance, device, queue, target.texture, 320, 240);
    defer array_free(first);
    check_image(first, 320, 240);
    // Retain an artifact for visual inspection, outside interactive frame loops.
    image := Image.{ width = 320, height = 240, format = .RGBA8, pixels = first };
    png := encode_png(image);
    defer free(png.data);
    sgcheck(write_entire_file(scene_smoke_path("ogpu_scenegraph_smoke.png"), png.data, png.count), "could not write scene preview");

    pipelines := graph.renderer.pipelines.entries.count;
    buffer_version := graph.renderer.per_draw.buffer_version;
    group_rebuilds := graph.renderer.engine_groups.rebuilds;
    sphere_buffer := graph.sphere.buffers[0];
    box_buffer := graph.box.buffers[0];
    for step: 1..12 {
        ogpu.renderer_set_time(*graph.renderer, cast(float) step / 60, 1.0 / 60);
        sgcheck(update(*graph, *target) == .DRAWN, "animation step % failed", step);
    }
    later := webgpu_read_texture(instance, device, queue, target.texture, 320, 240);
    defer array_free(later);
    changed: s64;
    if first.count == later.count {
        for pixel: 0..first.count / 4 - 1 {
            offset := pixel * 4;
            if abs(cast(s32) first[offset + 1] - cast(s32) later[offset + 1]) > 8 changed += 1;
        }
    }
    sgcheck(changed > 150, "animation moved only % pixels", changed);
    check_world_matrices(*graph);
    sgcheck(abs(graph.shapes[0].mesh.rotation.x - (-0.02 * 13)) < 1.0e-6 &&
            abs(graph.shapes[0].mesh.rotation.y - (-0.015 * 13)) < 1.0e-6 &&
            abs(graph.shapes[0].mesh.rotation.z - (-0.005 * 13)) < 1.0e-6,
            "per-update Euler increments changed");

    dimensions: [3][2] s32 = .[s32.[480, 180], s32.[180, 360], s32.[320, 240]];
    for size: dimensions {
        resized, created := ogpu.create_offscreen_target(*graph.renderer.gpu, .{ width = size[0], height = size[1] });
        if !sgcheck(created, "resize target failed") return false;
        defer ogpu.destroy_offscreen_target(*resized);
        sgcheck(handle_resize(*graph, size[0], size[1]) && update(*graph, *resized) == .DRAWN,
                "first resized frame failed");
        sgcheck(abs(graph.camera.aspect - cast(float) size[0] / cast(float) size[1]) < 1.0e-6 &&
                graph.renderer.depth_width == size[0] && graph.renderer.depth_height == size[1],
                "resize used stale aspect or depth");
        pixels := webgpu_read_texture(instance, device, queue, resized.texture, size[0], size[1]);
        check_image(pixels, size[0], size[1]);
        array_free(pixels);
        check_topology(*graph);
    }
    sgcheck(graph.renderer.pipelines.entries.count == pipelines &&
            graph.renderer.per_draw.buffer_version == buffer_version &&
            graph.renderer.engine_groups.rebuilds == group_rebuilds &&
            graph.sphere.buffers[0] == sphere_buffer && graph.box.buffers[0] == box_buffer,
            "warm frames/resize rebuilt persistent resources");
    sgcheck(graph.renderer.passes == 16 && graph.renderer.submits == 16 && graph.renderer.presents == 0,
            "expected one pass/submit per offscreen update, zero presents");
    projection := graph.camera.projection_matrix;
    rotation := graph.shapes[0].mesh.rotation;
    sgcheck(handle_resize(*graph, 0, 0) && update(*graph, *target) == .SUSPENDED && graph.updates == 16,
            "zero size consumed a step");
    sgcheck(graph.camera.projection_matrix.values[0] == projection.values[0] &&
            graph.shapes[0].mesh.rotation.x == rotation.x, "suspension changed projection or animation");
    sgcheck(handle_resize(*graph, 320, 240), "restore failed");
    zero := target;
    zero.width = 0;
    sgcheck(update(*graph, *zero) == .SUSPENDED && graph.shapes[0].mesh.rotation.x == rotation.x,
            "skipped acquisition consumed animation");

    leaf := graph.shapes[NUM_SHAPES].mesh;
    sgcheck(leaf.children.count == 0, "last created shape is not a leaf");
    ogpu.destroy_mesh(leaf);
    graph.shapes[NUM_SHAPES].mesh = null;
    sgcheck(update(*graph, *target) == .DRAWN && graph.renderer.prepared.count > 0,
            "siblings failed after leaf removal");
    if !check_lighting_fixture(*graph, *target, instance, device, queue) return false;

    partial: Scene_Graph;
    defer deinit(*partial);
    sgcheck(!init(*partial, .{ device = device, queue = queue, format = .RGBA8Unorm }, 64, 48,
                  shader_path = "assets/ogpu/does-not-exist.wgsl"), "missing shader succeeded");
    deinit(*partial);
    #if SCENEGRAPH_DEBUG {
        sgcheck(!init(*partial, .{ device = device, queue = queue, format = .RGBA8Unorm }, 64, 48,
                      fail_mesh_at = 17) && partial.shape_count == 17, "partial mesh failure was not injected");
    }
    return true;
}
