// Host-side rejection fixtures for the Game of Life resource contract.

// Resource records used to exercise the structural checks of the record-based group creation.
GOL_Smoke_Missing_Sampler :: struct {
    current: tgpu.Texture;
    next: tgpu.Texture;
}

GOL_Smoke_Extra_Member :: struct {
    current: tgpu.Texture;
    next: tgpu.Texture;
    sampler: tgpu.Sampler;
    extra: tgpu.Sampler;
}

GOL_Smoke_Wrong_Role :: struct {
    current: tgpu.Texture;
    next: tgpu.Texture;
    sampler: tgpu.Texture;
}

// A name that is both a group-0 binding and a resource member.
GOL_Smoke_Ambiguous :: struct {
    current: tgpu.Typed_Uniform(u32);
}

// A resource referenced only from inside a helper function.
GOL_HELPER_CAPTURE_WGSL :: #string WGSL
fn helperSize() -> u32 {
    return game_size;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let value = helperSize();
}
WGSL

// A local declaration that shadows a resource name.
GOL_MASKED_CAPTURE_WGSL :: #string WGSL
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let seed = 1u;
    let value = seed;
}
WGSL

// A group-0 name used by a source that also has a resource with that name.
GOL_AMBIGUOUS_CAPTURE_WGSL :: #string WGSL
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let value = current;
}
WGSL

gol_smoke_api_rejections :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                             scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    live := gol_smoke_live_count(root);

    _, zero_ok := create_game_of_life_scene(root, scene.format, 0, fixture = true, initialize = false);
    check(checks, failures, !zero_ok, "a zero logical width was accepted");
    _, narrow_ok := create_game_of_life_scene(root, scene.format, 31, fixture = true, initialize = false);
    check(checks, failures, !narrow_ok, "a non-multiple-of-32 logical width was accepted");
    check(checks, failures, gol_smoke_live_count(root) == live, "size rejection changed the ledger");

    if !gol_smoke_capture_checks(root, scene, checks, failures) return false;
    if !gol_smoke_group_rejections(device, root, scene, live, checks, failures) return false;

    // The handle write overload obtains its root from the handle; released and destroyed handles fail.
    write_root, write_root_ok := tgpu.initFromDevice(device);
    require(checks, failures, write_root_ok, "could not create the write-lifecycle root");
    released_handle, released_handle_ok := tgpu.createUniform(*write_root, u32, 1);
    destroyed_handle, destroyed_handle_ok := tgpu.createUniform(*write_root, u32, 1);
    require(checks, failures, released_handle_ok && destroyed_handle_ok,
            "could not create the write-lifecycle uniforms");
    check(checks, failures, tgpu.write(released_handle, 2) && tgpu.write(destroyed_handle, 2),
          "a uniform handle write failed");
    tgpu.release(*released_handle);
    check(checks, failures, !tgpu.write(released_handle, 3), "a released uniform handle write was accepted");
    tgpu.destroy(*write_root);
    check(checks, failures, !tgpu.write(destroyed_handle, 4),
          "a destroyed-root uniform handle write was accepted");

    // An immediate dispatch with no retained description revalidates the resources.
    released_uniform := scene.uniforms.seed;
    tgpu.release(*released_uniform);
    check(checks, failures, !tgpu.dispatchWorkgroups(scene.paint_pipeline, scene.compute_groups[1], 1, 1),
          "an immediate dispatch after releasing a captured uniform was accepted");

    // A failed step submission must not publish the tentative parity.
    failed_scene := scene.*;
    failed_pipeline := failed_scene.step_pipeline;
    tgpu.release(*failed_pipeline);
    failed_scene.step_pipeline = failed_pipeline;
    parity_before := failed_scene.even;
    check(checks, failures, !gol_step_seed(*failed_scene, 7), "a released step pipeline still submitted");
    check(checks, failures, failed_scene.even == parity_before, "failed step published new parity");

    released_group := scene.compute_groups[0];
    tgpu.release(*released_group);
    _, released_group_dispatch_ok := tgpu.prepareComputeDispatch(scene.step_pipeline, released_group, 1, 1);
    check(checks, failures, !released_group_dispatch_ok, "a released compute group was accepted");

    released_texture := scene.textures[0];
    tgpu.release(*released_texture);
    _, released_texture_dispatch_ok := tgpu.prepareComputeDispatch(scene.step_pipeline, scene.compute_groups[1], 1, 1);
    check(checks, failures, !released_texture_dispatch_ok, "a dispatch using a released texture was accepted");

    released_pipeline := scene.step_pipeline;
    tgpu.release(*released_pipeline);
    _, released_pipeline_dispatch_ok := tgpu.prepareComputeDispatch(released_pipeline, scene.compute_groups[1], 1, 1);
    check(checks, failures, !released_pipeline_dispatch_ok, "a released compute pipeline was accepted");

    released_layout := scene.compute_layout;
    tgpu.release(*released_layout);
    _, released_layout_group_ok := tgpu.createBindGroup(root, released_layout, .[]);
    check(checks, failures, !released_layout_group_ok, "a released shared layout was accepted");
    return failures.* == 0;
}

// The exact binding sets each stage needs, in record declaration order.
gol_smoke_capture_checks :: (root: *tgpu.Root, scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    init_names, init_names_ok := tgpu.captureResourceNames(GOL_INIT_SOURCE, "randomInit", GOL_Uniforms,
                                                            *scene.compute_layout, .Compute);
    defer array_free(init_names);
    check(checks, failures, init_names_ok && gol_smoke_names_are(init_names, string.["game_size", "seed"]),
          "init does not capture exactly game_size and seed");

    step_names, step_names_ok := tgpu.captureResourceNames(GOL_STEP_SOURCE, "bitpackedStep", GOL_Uniforms,
                                                            *scene.compute_layout, .Compute);
    defer array_free(step_names);
    check(checks, failures, step_names_ok && gol_smoke_names_are(step_names, string.["game_size"]),
          "step does not capture exactly game_size");

    paint_names, paint_names_ok := tgpu.captureResourceNames(GOL_PAINT_SOURCE, "paintStroke", GOL_Uniforms,
                                                              *scene.compute_layout, .Compute);
    defer array_free(paint_names);
    check(checks, failures, paint_names_ok &&
                           gol_smoke_names_are(paint_names, string.["game_size", "seed", "stroke"]),
          "paint does not capture exactly game_size, seed and stroke");

    display_names, display_names_ok := tgpu.captureResourceNames(GOL_DISPLAY_SOURCE, "main", GOL_Uniforms,
                                                                  *scene.display_layout, .Fragment);
    defer array_free(display_names);
    check(checks, failures, display_names_ok &&
                           gol_smoke_names_are(display_names, string.["game_size", "zoom"]),
          "display does not capture exactly game_size and zoom");

    // A reference only inside a helper is still found; a local with the same name is not.
    helper_names, helper_names_ok := tgpu.captureResourceNames(GOL_HELPER_CAPTURE_WGSL, "main", GOL_Uniforms);
    defer array_free(helper_names);
    check(checks, failures, helper_names_ok && gol_smoke_names_are(helper_names, string.["game_size"]),
          "a resource referenced only inside a helper was not captured");

    masked_names, masked_names_ok := tgpu.captureResourceNames(GOL_MASKED_CAPTURE_WGSL, "main", GOL_Uniforms);
    defer array_free(masked_names);
    check(checks, failures, masked_names_ok && masked_names.count == 0,
          "a local declaration did not mask the resource name");

    _, ambiguous_ok := tgpu.captureResourceNames(GOL_AMBIGUOUS_CAPTURE_WGSL, "main", GOL_Smoke_Ambiguous,
                                                 *scene.compute_layout, .Compute);
    check(checks, failures, !ambiguous_ok, "a shared binding name was also captured as a resource");

    // A helper-only capture must produce a working pipeline: without the generated declaration the
    // shader would not compile.
    helper_pipeline, helper_pipeline_ok := tgpu.createComputePipeline(root, GOL_HELPER_CAPTURE_WGSL,
                                                                      *scene.compute_layout, *scene.uniforms);
    check(checks, failures, helper_pipeline_ok && helper_pipeline.pipeline != null,
          "a helper-only captured uniform did not build a pipeline");
    if helper_pipeline_ok tgpu.release(*helper_pipeline);

    return failures.* == 0;
}

// Layout declarations, resource records and dependencies reject invalid shapes before native
// creation, and leave the persistent ledger unchanged.
gol_smoke_group_rejections :: (device: WGPUDevice, root: *tgpu.Root, scene: *GOL_Scene, live: s64,
                               checks: *s64, failures: *s64) -> bool {
    invalid_access: [1] tgpu.Uniform_Binding = .[
        tgpu.storageTexture2DBinding("source", .R32Uint, .ReadWrite, .Compute),
    ];
    _, access_ok := tgpu.bindGroupLayout(root, invalid_access);
    check(checks, failures, !access_ok, "read-write storage texture access was accepted");

    vertex_storage: [1] tgpu.Uniform_Binding = .[
        tgpu.storageTexture2DBinding("source", .R32Uint, .ReadOnly, .Vertex),
    ];
    _, vertex_ok := tgpu.bindGroupLayout(root, vertex_storage);
    check(checks, failures, !vertex_ok, "vertex-visible storage texture access was accepted");

    wrong_format, wrong_format_ok := tgpu.createTexture(root, .{
        width = cast(s32) scene.packed_width, height = cast(s32) scene.game_size,
        format = .RGBA8Unorm, usage = .TextureBinding | .StorageBinding,
    });
    require(checks, failures, wrong_format_ok, "could not create the wrong-format fixture");
    defer tgpu.release(*wrong_format);
    _, wrong_format_group_ok := tgpu.createBindGroup(root, scene.compute_layout, .[
        tgpu.namedTexture2DEntry("current", wrong_format),
        tgpu.namedStorageTexture2DEntry("next", scene.textures[1]),
        tgpu.namedNonFilteringSamplerEntry("sampler", scene.sampler),
    ]);
    check(checks, failures, !wrong_format_group_ok, "an RGBA8 view was accepted for an R32Uint binding");

    missing_usage, missing_usage_ok := tgpu.createTexture(root, .{
        width = cast(s32) scene.packed_width, height = cast(s32) scene.game_size,
        format = .R32Uint, usage = .TextureBinding,
    });
    require(checks, failures, missing_usage_ok, "could not create the missing-usage fixture");
    defer tgpu.release(*missing_usage);
    _, missing_usage_group_ok := tgpu.createBindGroup(root, scene.compute_layout, .[
        tgpu.namedTexture2DEntry("current", scene.textures[0]),
        tgpu.namedStorageTexture2DEntry("next", missing_usage),
        tgpu.namedNonFilteringSamplerEntry("sampler", scene.sampler),
    ]);
    check(checks, failures, !missing_usage_group_ok, "a storage binding accepted a texture without StorageBinding");

    filtering, filtering_ok := tgpu.createFilteringSampler(root);
    require(checks, failures, filtering_ok, "could not create the filtering sampler fixture");
    defer tgpu.release(*filtering);
    _, wrong_sampler_ok := tgpu.createBindGroup(root, scene.compute_layout, .[
        tgpu.namedTexture2DEntry("current", scene.textures[0]),
        tgpu.namedStorageTexture2DEntry("next", scene.textures[1]),
        tgpu.namedNonFilteringSamplerEntry("sampler", filtering),
    ]);
    check(checks, failures, !wrong_sampler_ok, "a filtering sampler was accepted by a non-filtering binding");

    // Resource records: a member per binding, matched by name and checked by role.
    missing_sampler := GOL_Smoke_Missing_Sampler.{ current = scene.textures[0], next = scene.textures[1] };
    _, missing_sampler_ok := tgpu.createBindGroup(root, scene.compute_layout, missing_sampler);
    check(checks, failures, !missing_sampler_ok, "a resource record without the sampler member was accepted");

    extra_member := GOL_Smoke_Extra_Member.{
        current = scene.textures[0],
        next = scene.textures[1],
        sampler = scene.sampler,
        extra = filtering,
    };
    _, extra_member_ok := tgpu.createBindGroup(root, scene.compute_layout, extra_member);
    check(checks, failures, !extra_member_ok, "a resource record with an extra member was accepted");

    wrong_role := GOL_Smoke_Wrong_Role.{
        current = scene.textures[0],
        next = scene.textures[1],
        sampler = scene.textures[0],
    };
    _, wrong_role_ok := tgpu.createBindGroup(root, scene.compute_layout, wrong_role);
    check(checks, failures, !wrong_role_ok, "a texture was accepted where the layout declares a sampler");

    released_texture_record := GOL_Compute_Resources.{
        current = scene.textures[0],
        next = missing_usage,
        sampler = scene.sampler,
    };
    _, released_texture_record_ok := tgpu.createBindGroup(root, scene.compute_layout, released_texture_record);
    check(checks, failures, !released_texture_record_ok,
          "a resource record naming a texture without the required usage was accepted");

    extra_view, extra_view_ok := tgpu.createTextureView(root, scene.textures[0]);
    require(checks, failures, extra_view_ok, "could not create the alias view fixture");
    alias_group, alias_group_ok := tgpu.createBindGroup(root, scene.compute_layout, .[
        tgpu.namedTexture2DEntry("current", scene.textures[0]),
        tgpu.namedStorageTexture2DEntry("next", extra_view),
        tgpu.namedNonFilteringSamplerEntry("sampler", scene.sampler),
    ]);
    require(checks, failures, alias_group_ok, "could not create the alias group fixture");
    _, alias_dispatch_ok := tgpu.prepareComputeDispatch(scene.step_pipeline, alias_group, 1, 1);
    check(checks, failures, !alias_dispatch_ok, "same-texture read/write alias through another view was accepted");
    tgpu.release(*alias_group);

    released_view := extra_view;
    tgpu.release(*released_view);
    _, released_view_group_ok := tgpu.createBindGroup(root, scene.compute_layout, .[
        tgpu.namedTexture2DEntry("current", scene.textures[0]),
        tgpu.namedStorageTexture2DEntry("next", released_view),
        tgpu.namedNonFilteringSamplerEntry("sampler", scene.sampler),
    ]);
    check(checks, failures, !released_view_group_ok, "a released texture view was accepted");

    other_root, other_root_ok := tgpu.initFromDevice(device);
    require(checks, failures, other_root_ok, "could not create the foreign root");
    defer tgpu.destroy(*other_root);
    foreign, foreign_ok := tgpu.createUniform(*other_root, u32, scene.game_size);
    require(checks, failures, foreign_ok, "could not create the foreign capture");
    before_foreign := gol_smoke_live_count(root);
    _, foreign_pipeline_ok := tgpu.createComputePipeline(root, GOL_STEP_SOURCE, *scene.compute_layout,
        .[tgpu.capture("game_size", foreign)], "bitpackedStep");
    check(checks, failures, !foreign_pipeline_ok, "a foreign-root capture was accepted");
    check(checks, failures, gol_smoke_live_count(root) == before_foreign, "foreign capture rejection leaked records");

    tgpu.release(*wrong_format);
    tgpu.release(*missing_usage);
    tgpu.release(*filtering);
    check(checks, failures, gol_smoke_live_count(root) == live, "host-side rejection changed the persistent ledger");

    return failures.* == 0;
}

#scope_file

// True when `names` matches `expected` element for element.
gol_smoke_names_are :: (names, expected: [] string) -> bool {
    if names.count != expected.count return false;

    for index: 0..names.count - 1 {
        if names[index] != expected[index] return false;
    }

    return true;
}
