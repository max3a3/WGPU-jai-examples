// Intentional rejection fixtures for blur validation and dispatch lifetime rules.

#import "Basic";
#import "Extensions/WebGPU";

// The same I/O record with an explicit sampled view for the different-view alias fixture.
Blur_View_IO_Resources :: struct {
    flip: tgpu.Typed_Uniform(u32);
    inTexture: tgpu.Texture_View;
    outTexture: tgpu.Texture;
}

smoke_blur_rejections :: (device: WGPUDevice, root: *tgpu.Root,
                          checks: *s64, failures: *s64) -> bool {
    print("blur smoke: the next errors are expected validation rejections\n");

    #if tgpu.LEDGER_DEBUG {
        before_invalid := tgpu.rootLiveCount(root);
    }

    _, zero_ok := create_blur_scene(root, BLUR_SMOKE_FORMAT, 8, 5, 0, 1);
    _, too_wide_ok := create_blur_scene(root, BLUR_SMOKE_FORMAT, 8, 5, 129, 1);
    check(checks, failures, !zero_ok && !too_wide_ok, "bad filter widths were accepted");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == before_invalid,
              "invalid filter widths changed the ledger");
    }

    scene, created := create_blur_scene(root, BLUR_SMOKE_FORMAT, 16, 9, 12, 1);
    check(checks, failures, created, "could not create the rejection scene");
    if !created return false;

    extra_view, view_ok := tgpu.createTextureView(root, scene.texture_a);
    check(checks, failures, view_ok, "could not create the alias fixture view");
    if !view_ok return false;

    // The input and output group views alias the same backing texture.
    same_alias_group, same_alias_ok := tgpu.createBindGroup(root, scene.io_layout,
        Blur_IO_Resources.{ flip = scene.flip_zero, inTexture = scene.texture_a, outTexture = scene.texture_a });
    check(checks, failures, same_alias_ok, "could not create the same-view alias group");
    if same_alias_ok {
        _, dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, same_alias_group, 1, 1);
        check(checks, failures, !dispatch_ok, "same-view sampled/storage aliasing was accepted");
        tgpu.release(*same_alias_group);
    }

    view_alias_group, view_alias_ok := tgpu.createBindGroup(root, scene.io_layout,
        Blur_View_IO_Resources.{ flip = scene.flip_zero, inTexture = extra_view, outTexture = scene.texture_a });
    check(checks, failures, view_alias_ok, "could not create the different-view alias group");
    if view_alias_ok {
        _, dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, view_alias_group, 1, 1);
        check(checks, failures, !dispatch_ok, "different-view sampled/storage aliasing was accepted");
    }

    wrong_texture, wrong_usage_ok := tgpu.createTexture(root, .{
        width = 16, height = 9, format = .RGBA8Unorm, usage = .TextureBinding,
    });
    check(checks, failures, wrong_usage_ok, "could not create the wrong-usage texture");
    if wrong_usage_ok {
        _, wrong_group_ok := tgpu.createBindGroup(root, scene.io_layout,
            Blur_IO_Resources.{ flip = scene.flip_zero, inTexture = scene.texture_a, outTexture = wrong_texture });
        check(checks, failures, !wrong_group_ok, "a storage binding accepted a texture without StorageBinding");
        tgpu.release(*wrong_texture);
    }

    // A comparison sampler cannot be the captured filtering sampler.
    comparison, comparison_ok := tgpu.createComparisonSampler(root);
    check(checks, failures, comparison_ok, "could not create the wrong-kind sampler");
    if comparison_ok {
        bad_resources := Blur_Compute_Resources.{ settings = scene.settings, blur_sampler = comparison };
        _, pipeline_ok := tgpu.createComputePipeline(root, BLUR_COMPUTE_WGSL, *scene.io_layout, *bad_resources);
        check(checks, failures, !pipeline_ok, "a comparison sampler was captured as the filtering sampler");
        tgpu.release(*comparison);
    }

    alternate_layout, alternate_ok := tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.uniformBinding("flip", u32, .Compute | .Fragment),
        tgpu.texture2DBinding("inTexture", .Compute),
        tgpu.storageTexture2DBinding("outTexture", .Compute),
    ]);
    check(checks, failures, alternate_ok, "could not create the alternate I/O layout");
    if alternate_ok {
        alternate_group, group_ok := tgpu.createBindGroup(root, alternate_layout,
            Blur_IO_Resources.{ flip = scene.flip_zero, inTexture = scene.source, outTexture = scene.texture_a });
        check(checks, failures, group_ok, "could not create the alternate-layout group");
        if group_ok {
            _, dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, alternate_group, 1, 1);
            check(checks, failures, !dispatch_ok, "a group with another layout was dispatched");
            tgpu.release(*alternate_group);
        }
        tgpu.release(*alternate_layout);
    }

    limits: WGPULimits;
    if wgpuDeviceGetLimits(device, *limits) == .Success {
        _, dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[0],
                                                       limits.maxComputeWorkgroupsPerDimension + 1, 1);
        check(checks, failures, !dispatch_ok, "an over-limit workgroup count was accepted");
    }

    // A captured resource that is released after pipeline creation stops the dispatch.
    released_settings := scene.settings;
    tgpu.release(*released_settings);
    replacement, replacement_ok := tgpu.createUniform(root, Blur_Settings, Blur_Settings.{});
    defer tgpu.release(*replacement);
    check(checks, failures, replacement_ok, "settings replacement could not reuse a ledger slot");
    _, settings_dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[0], 1, 1);
    check(checks, failures, !settings_dispatch_ok, "a group with a released settings uniform was dispatched");

    released_sampler := scene.sampler;
    tgpu.release(*released_sampler);
    _, sampler_dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, scene.compute_groups[0], 1, 1);
    check(checks, failures, !sampler_dispatch_ok, "a group with a released sampler was dispatched");

    released_group := scene.compute_groups[0];
    tgpu.release(*released_group);
    _, group_dispatch_ok := tgpu.prepareComputeDispatch(scene.compute_pipeline, released_group, 1, 1);
    check(checks, failures, !group_dispatch_ok, "a released group was dispatched");
    check(checks, failures, !run_blur(*scene), "blur compute succeeded after a group release");

    released_pipeline := scene.compute_pipeline;
    tgpu.release(*released_pipeline);
    _, pipeline_dispatch_ok := tgpu.prepareComputeDispatch(released_pipeline, scene.compute_groups[1], 1, 1);
    check(checks, failures, !pipeline_dispatch_ok, "a released pipeline was dispatched");

    // The presentation pipeline captures texture B; releasing it fails the draw, not the rebuild.
    released_result := scene.texture_b;
    tgpu.release(*released_result);
    check(checks, failures, draw_blur(*scene, color_view = extra_view.native_view) != .Drawn,
          "a presentation draw accepted a released result texture");

    tgpu.release(*extra_view);
    return true;
}
