#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "File";
System :: #import "System";
#import "Extensions/WebGPU";
#load "scene.jai";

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
    print("cubemap reflection smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if !ok || count != 0 exit(1);
}

run_smoke :: () -> bool {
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
    ok := run_checks(instance, device, queue);
    error_type, message := webgpu_pop_error_scope(instance, device);
    check(error_type == .NoError, "WebGPU validation: %: %", error_type, message);
    print("cubemap reflection smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    check_cube_binding(instance, device, queue);
    if !check_cubemap_failures(instance, device, queue) return false;
    if !check_icosphere(instance, device, queue) return false;
    if !check_scene(instance, device, queue) return false;
    return true;
}

// --- CPU packed reference and scene checks ---------------------------------------------------

Cpu_Vertex :: struct {
    position: Vector4;
    normal: Vector4;
}

quantize :: (value: Vector4) -> Vector4 {
    xy := unpack_half2(pack_half2(value.x, value.y));
    zw := unpack_half2(pack_half2(value.z, value.w));
    return .{ xy.x, xy.y, zw.x, zw.y };
}

cpu_base_icosphere :: (smooth: bool) -> vertices: [..]Cpu_Vertex {
    golden_ratio := (1.0 + sqrt(5.0)) * 0.5;
    positions: [12]Vector3 = .[
        .{ -1, golden_ratio, 0 }, .{ 1, golden_ratio, 0 },
        .{ -1, -golden_ratio, 0 }, .{ 1, -golden_ratio, 0 },
        .{ 0, -1, golden_ratio }, .{ 0, 1, golden_ratio },
        .{ 0, -1, -golden_ratio }, .{ 0, 1, -golden_ratio },
        .{ golden_ratio, 0, -1 }, .{ golden_ratio, 0, 1 },
        .{ -golden_ratio, 0, -1 }, .{ -golden_ratio, 0, 1 },
    ];
    for *position: positions position.* = unit_vector(position.*);

    faces: [20][3] s32 = .[
        .[0, 11, 5], .[0, 5, 1], .[0, 1, 7], .[0, 7, 10], .[0, 10, 11],
        .[1, 5, 9], .[5, 11, 4], .[11, 10, 2], .[10, 7, 6], .[7, 1, 8],
        .[3, 9, 4], .[3, 4, 2], .[3, 2, 6], .[3, 6, 8], .[3, 8, 9],
        .[4, 9, 5], .[2, 4, 11], .[6, 2, 10], .[8, 6, 7], .[9, 8, 1],
    ];

    for face: faces {
        a := positions[face[0]];
        b := positions[face[1]];
        c := positions[face[2]];
        normal := unit_vector(cross_product(b - a, c - a));

        for index: face {
            vertex := positions[index];
            position := quantize(.{ vertex.x, vertex.y, vertex.z, 1 });
            value := position;
            if !smooth value = quantize(.{ normal.x, normal.y, normal.z, 0 });
            array_add(*vertices, Cpu_Vertex.{ position = position, normal = value });
        }
    }
    return vertices;
}

// GPU-equivalent edge midpoint: average, normalize, then quantize to half floats.
mid_vertex :: (a, b: Vector4) -> Vector4 {
    middle := unit_vector((a.xyz + b.xyz) * 0.5);
    return quantize(.{ middle.x, middle.y, middle.z, 1 });
}

cpu_next_icosphere :: (previous: [] Cpu_Vertex, smooth: bool) -> vertices: [..]Cpu_Vertex {
    for triangle: 0..previous.count / 3 - 1 {
        p1 := previous[triangle * 3 + 0].position;
        p2 := previous[triangle * 3 + 1].position;
        p3 := previous[triangle * 3 + 2].position;

        v12 := mid_vertex(p1, p2);
        v23 := mid_vertex(p2, p3);
        v31 := mid_vertex(p3, p1);

        append_triangle(*vertices, p1, v12, v31, smooth);
        append_triangle(*vertices, p2, v23, v12, smooth);
        append_triangle(*vertices, p3, v31, v23, smooth);
        append_triangle(*vertices, v12, v23, v31, smooth);
    }
    return vertices;
}

append_triangle :: (vertices: *[..]Cpu_Vertex, a, b, c: Vector4, smooth: bool) {
    edge1 := b.xyz - a.xyz;
    edge2 := c.xyz - a.xyz;
    flat := quantize(.{ normalize(cross_product(edge1, edge2)).x,
                         normalize(cross_product(edge1, edge2)).y,
                         normalize(cross_product(edge1, edge2)).z, 0 });
    corners: [3] Vector4 = .[a, b, c];
    for vertex: corners {
        normal := flat;
        if smooth normal = vertex;
        array_add(vertices, Cpu_Vertex.{ position = vertex, normal = normal });
    }
}

check_icosphere :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    root, root_ok := tgpu.initFromDevice(device);
    defer tgpu.destroy(*root);
    if !check(root_ok, "icosphere root failed") return false;

    limits: WGPULimits;
    wgpuDeviceGetLimits(device, *limits);
    max_bytes := min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);

    generator: Icosphere_Generator;
    defer destroy_icosphere_generator(*generator);
    if !check(init_icosphere_generator(*generator, *root, instance, max_bytes), "generator failed") return false;

    wg_max := generator.max_workgroups_x;
    check(effective_icosphere_level(10, icosphere_byte_size(9) - 1, wg_max) == 8,
          "level clamping below level 9");
    check(effective_icosphere_level(10, icosphere_byte_size(10), 1_000_000) == 10,
          "level clamping above level 10");
    check(effective_icosphere_level(11, 1 << 40, 1_000_000) == 10,
          "level clamping at the supported maximum");
    check(effective_icosphere_level(10, 1 << 40, wg_max) == 9,
          "the device's dispatch row limit clamps level 10");
    check(effective_icosphere_level(10, 1 << 40, cast(u32) (icosphere_workgroups(10) - 1)) == 9,
          "level clamping below the dispatch row limit");
    check(icosphere_workgroups(9) == 20480, "level 9 workgroups");

    expected_counts: [3] s64 = .[60, 240, 960];
    cpu: [..]Cpu_Vertex;
    defer array_free(cpu);

    smooth_modes: [2] bool = .[false, true];
    for level: 0..2 {
        for smooth: smooth_modes {
            vertices, effective, generated := icosphere_generate(*generator, level, smooth);
            if !check(generated && effective == level, "level % (%) generation failed", level, smooth) return false;
            check(vertices.count == expected_counts[level], "level % (%) count differs", level, smooth);

            records, read_ok := read_buffer(instance, device, queue, vertices.buffer.native_buffer,
                                            vertices.buffer.byte_size);
            defer array_free(records);
            if !check(read_ok, "icosphere readback failed") return false;

            cpu_reference := cpu_base_icosphere(smooth);
            for step: 1..level {
                next_reference := cpu_next_icosphere(cpu_reference, smooth);
                array_free(cpu_reference);
                cpu_reference = next_reference;
            }

            samples: [4] s64 = .[0, 1, 2, vertices.count - 1];
            for index: samples {
                actual := gpu_vertex(records, index);
                expected := cpu_reference[index];
                check_close(actual.position.x, expected.position.x, 0.01,
                            tprint("level % (%) vertex % x", level, smooth, index));
                check_close(actual.position.y, expected.position.y, 0.01,
                            tprint("level % (%) vertex % y", level, smooth, index));
                check_close(actual.position.z, expected.position.z, 0.01,
                            tprint("level % (%) vertex % z", level, smooth, index));
                check_close(actual.normal.x, expected.normal.x, 0.01,
                            tprint("level % (%) normal % x", level, smooth, index));
                check_close(actual.normal.y, expected.normal.y, 0.01,
                            tprint("level % (%) normal % y", level, smooth, index));
                check_close(actual.normal.z, expected.normal.z, 0.01,
                            tprint("level % (%) normal % z", level, smooth, index));
            }

            // Positions sit on the unit sphere.
            check_close(length(actual_position(records, vertices.count - 1)), 1.0, 0.01,
                        "icosphere radius");
            array_free(cpu_reference);
        }
    }

    dispatches := generator.dispatches;
    _, _, cached := icosphere_generate(*generator, 2, false);
    check(cached && generator.dispatches == dispatches, "a cached level dispatched again");

    return true;
}

gpu_vertex :: (bytes: [] u8, index: s64) -> Cpu_Vertex {
    base := index * 16;
    position: Vector4;
    normal: Vector4;
    xy := unpack_half2(read_u32(bytes, base));
    zw := unpack_half2(read_u32(bytes, base + 4));
    position = .{ xy.x, xy.y, zw.x, zw.y };
    xy = unpack_half2(read_u32(bytes, base + 8));
    zw = unpack_half2(read_u32(bytes, base + 12));
    normal = .{ xy.x, xy.y, zw.x, zw.y };
    return .{ position = position, normal = normal };
}

actual_position :: (bytes: [] u8, index: s64) -> Vector3 {
    vertex := gpu_vertex(bytes, index);
    return .{ vertex.position.x, vertex.position.y, vertex.position.z };
}

read_u32 :: (bytes: [] u8, offset: s64) -> u32 {
    value: u32;
    memcpy(*value, bytes.data + offset, 4);
    return value;
}

// --- cube view and layer upload --------------------------------------------------------------

// Resolves the staged asset directory next to the executable, which is where a run from another
// working directory still finds its files.
assets_root :: () -> root: string {
    return tprint("%1%2", String.path_strip_filename(System.get_path_of_running_executable()),
                  "assets/cubemap-reflection");
}

// Writes five valid faces of an environment whose sixth face is absent. Leaves the staged assets
// tree intact on disk; the files are staged afresh by the test runner.
ensure_incomplete_environment :: () -> dir: string, success: bool {
    root := assets_root();
    dir = tprint("%/incomplete", root);
    if !make_directory_if_it_does_not_exist(dir, recursive = true) return dir, false;

    for index: 0..CUBEMAP_LAYER_COUNT - 2 {
        target := tprint("%/%.jpg", dir, CUBEMAP_FACES[index]);
        existing, found := read_entire_file(target, log_errors = false);

        if found {
            free(existing);
            continue;
        }

        source_path := tprint("%/city/%.jpg", root, CUBEMAP_FACES[index]);
        source, source_ok := read_entire_file(source_path, log_errors = false);

        if !source_ok return dir, false;

        wrote := write_entire_file(target, source.data, source.count);
        free(source);

        if !wrote return dir, false;
    }

    return dir, true;
}

check_cubemap_failures :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    root, root_ok := tgpu.initFromDevice(device);
    defer tgpu.destroy(*root);
    if !check(root_ok, "failure root failed") return false;

    layout, layout_ok := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[
        tgpu.textureCubeBinding("cubemap", .Fragment),
        tgpu.filteringSamplerBinding("texSampler", .Fragment),
    ]);
    defer tgpu.release(*layout);
    if !check(layout_ok, "failure layout failed") return false;

    sampler, sampler_ok := tgpu.createSampler(*root, .{
        mag_filter = .Linear, min_filter = .Linear, mipmap_filter = .Linear,
    });
    defer tgpu.release(*sampler);
    if !check(sampler_ok, "failure sampler failed") return false;

    #if tgpu.LEDGER_DEBUG {
        textures := tgpu.rootLiveCount(*root, .TEXTURE);
        views := tgpu.rootLiveCount(*root, .TEXTURE_VIEW);
        groups := tgpu.rootLiveCount(*root, .BIND_GROUP);
    }

    for attempt: 0..2 {
        _, loaded := load_cubemap(*root, *layout, sampler, "missing");
        check(!loaded, tprint("missing first face loaded (% attempt)", attempt));
    }

    #if tgpu.LEDGER_DEBUG {
        check(tgpu.rootLiveCount(*root, .TEXTURE) == textures,
              "a failed first face retained its texture");
        check(tgpu.rootLiveCount(*root, .TEXTURE_VIEW) == views,
              "a failed first face retained its view");
        check(tgpu.rootLiveCount(*root, .BIND_GROUP) == groups,
              "a failed first face retained its group");
    }

    _, fixture_ok := ensure_incomplete_environment();
    if check(fixture_ok, "could not stage the incomplete environment") {
        _, loaded := load_cubemap(*root, *layout, sampler, "incomplete");
        check(!loaded, "an incomplete environment loaded");
        #if tgpu.LEDGER_DEBUG {
            check(tgpu.rootLiveCount(*root, .TEXTURE) == textures,
                  "a late face failure retained its texture");
            check(tgpu.rootLiveCount(*root, .TEXTURE_VIEW) == views,
                  "a late face failure retained its view");
            check(tgpu.rootLiveCount(*root, .BIND_GROUP) == groups,
                  "a late face failure retained its group");
        }
    }

    return true;
}

check_cube_binding :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) {
    root, root_ok := tgpu.initFromDevice(device);
    defer tgpu.destroy(*root);
    if !check(root_ok, "cube root failed") return;

    layout, layout_ok := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[
        tgpu.textureCubeBinding("cubemap", .Fragment),
        tgpu.filteringSamplerBinding("texSampler", .Fragment),
    ]);
    defer tgpu.release(*layout);
    if !check(layout_ok, "cube layout failed") return;

    sampler, sampler_ok := tgpu.createSampler(*root, .{
        mag_filter = .Linear, min_filter = .Linear, mipmap_filter = .Linear,
    });
    defer tgpu.release(*sampler);
    if !check(sampler_ok, "cube sampler failed") return;

    colors: [6] Vector4 = .[
        .{ 1, 0, 0, 1 }, .{ 0, 1, 0, 1 }, .{ 0, 0.2, 1, 1 },
        .{ 1, 1, 0, 1 }, .{ 0.9, 0.1, 0.9, 1 }, .{ 0.1, 0.9, 0.9, 1 },
    ];

    cubemap, cube_ok := create_solid_cubemap(*root, layout, sampler, colors);
    defer release_cubemap(*cubemap);
    if !check(cube_ok, "solid cubemap failed") return;

    group, group_ok := tgpu.createBindGroup(*root, layout, .[
        tgpu.namedTextureCubeEntry("cubemap", cubemap.view),
        tgpu.namedFilteringSamplerEntry("texSampler", sampler),
    ]);
    defer tgpu.release(*group);
    check(group_ok, "cube bind group failed");

    // Rejected uploads and views.
    small_texture, small_ok := tgpu.createTexture(*root, .{
        width = 4, height = 4, format = .RGBA8Unorm, usage = .TextureBinding | .CopyDst,
        layers = 6, label = "cube rejection texture",
    });
    defer tgpu.release(*small_texture);
    if check(small_ok, "rejection texture failed") {
        pixels: [4 * 4 * 4] u8;
        short_pixels: [] u8;
        short_pixels.data = pixels.data;
        short_pixels.count = 3;
        check(!tgpu.writeTextureLayer(*root, small_texture, short_pixels, 0),
              "a short face upload was accepted");
        check(!tgpu.writeTextureLayer(*root, small_texture, pixels, 6),
              "an out-of-range layer was accepted");
        check(!tgpu.writeTexture(*root, small_texture, pixels),
              "a layered texture accepted the single-layer upload");

        array_view, view_ok := tgpu.createTextureView(*root, small_texture);
        if check(view_ok, "array view failed") {
            check(cube_bind_fails(*root, layout, array_view, sampler),
                  "a 2D array view was accepted as a cube");
            tgpu.release(*array_view);
        }
    }

    bgra_texture, bgra_ok := tgpu.createTexture(*root, .{
        width = 4, height = 4, format = .BGRA8Unorm, usage = .TextureBinding | .CopyDst,
        layers = 6, label = "bgra cube texture",
    });
    defer tgpu.release(*bgra_texture);
    if check(bgra_ok, "BGRA cube texture failed") {
        desc: WGPUTextureViewDescriptor;
        desc.dimension = .Cube;
        desc.baseMipLevel = 0;
        desc.mipLevelCount = 1;
        desc.baseArrayLayer = 0;
        desc.arrayLayerCount = 6;
        bgra_view, bgra_view_ok := tgpu.createTextureView(*root, bgra_texture, *desc);
        if check(bgra_view_ok, "BGRA cube view failed") {
            check(cube_bind_fails(*root, layout, bgra_view, sampler),
                  "a BGRA cube view was accepted");
            tgpu.release(*bgra_view);
        }
    }

    released_desc: WGPUTextureViewDescriptor;
    released_desc.dimension = .Cube;
    released_desc.mipLevelCount = 1;
    released_desc.arrayLayerCount = 6;
    released_view, released_view_ok := tgpu.createTextureView(*root, small_texture, *released_desc);
    if check(released_view_ok, "released cube view failed") {
        tgpu.release(*released_view);
        check(cube_bind_fails(*root, layout, released_view, sampler),
              "a released cube view was accepted");
    }

    copy_only, copy_only_ok := tgpu.createTexture(*root, .{
        width = 4, height = 4, format = .RGBA8Unorm, usage = .CopyDst,
        layers = 6, label = "copy-only cube texture",
    });
    defer tgpu.release(*copy_only);
    if check(copy_only_ok, "copy-only cube texture failed") {
        copy_only_view, copy_only_view_ok := tgpu.createTextureView(*root, copy_only, *released_desc);
        if check(copy_only_view_ok, "copy-only cube view failed") {
            check(cube_bind_fails(*root, layout, copy_only_view, sampler),
                  "a cube view without texture-binding usage was accepted");
            tgpu.release(*copy_only_view);
        }
    }

    foreign_root, foreign_ok := tgpu.initFromDevice(device);
    defer tgpu.destroy(*foreign_root);
    if check(foreign_ok, "foreign root failed") {
        foreign_texture, foreign_texture_ok := tgpu.createTexture(*foreign_root, .{
            width = 4, height = 4, format = .RGBA8Unorm, usage = .TextureBinding | .CopyDst,
            layers = 6, label = "foreign cube texture",
        });
        defer tgpu.release(*foreign_texture);
        if check(foreign_texture_ok, "foreign cube texture failed") {
            foreign_view, foreign_view_ok := tgpu.createTextureView(*foreign_root, foreign_texture,
                                                                    *released_desc);
            if check(foreign_view_ok, "foreign cube view failed") {
                check(cube_bind_fails(*root, layout, foreign_view, sampler),
                      "a foreign cube view was accepted");
                tgpu.release(*foreign_view);
            }
        }
    }
}

// Bytes held by cached levels other than the active one.
inactive_cache_bytes :: (scene: *Scene) -> u64 {
    bytes: u64;

    for level: scene.generator.levels {
        if level.level == scene.effective_level && level.smooth == scene.smooth continue;
        bytes += level.vertices.buffer.byte_size;
    }

    return bytes;
}

check_scene :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    scene: Scene;
    defer deinit(*scene);
    if !check(init_root(*scene, instance, device), "scene root failed") return false;
    if !check(init_resources(*scene, .{ environment = "city" }, .RGBA8Unorm, 4.0 / 3.0),
              "scene init failed") return false;

    settings: support.Orbit_Settings = .{ min_radius = 3, max_radius = 100, far = 10000 };
    scene.camera = support.orbit_start(xyz(0, 0, 5), xyz(0, 0, 0), 4.0 / 3.0, settings);

    small_colors: [6] Vector4 = .[
        .{ 0.9, 0.9, 0.1, 1 }, .{ 0.1, 0.9, 0.1, 1 }, .{ 0.9, 0.1, 0.9, 1 },
        .{ 0.9, 0.9, 0.9, 1 }, .{ 0.9, 0.1, 0.1, 1 }, .{ 0.1, 0.2, 0.9, 1 },
    ];

    small, small_ok := create_solid_cubemap(*scene.root, scene.texture_layout, scene.sampler,
                                            small_colors);
    if !check(small_ok, "scene small cubemap failed") return false;
    if !check(publish_cubemap(*scene, small), "scene cubemap publish failed") return false;

    target, target_ok := create_target(*scene.root, 160, 120);
    defer tgpu.release(*target);
    if !check(target_ok, "scene target failed") return false;

    // Face order and orientation through the production skybox pipeline, with the sphere hidden.
    sphere_count := scene.sphere_count;
    scene.sphere_count = 0;
    eyes: [6] Vector3 = .[
        xyz(-5, 0, 0), xyz(5, 0, 0), xyz(0, -5, 0),
        xyz(0, 5, 0), xyz(0, 0, -5), xyz(0, 0, 5),
    ];
    for eye, layer: eyes {
        scene.camera = support.orbit_start(eye, xyz(0, 0, 0), 4.0 / 3.0, settings);
        if !check(render_frame(*scene, target.native_view, 160, 120),
                  "cubemap face frame failed") return false;
        face_pixels := read_texture(instance, device, queue, target, 160, 120);
        check(close_enough(pixel_at(face_pixels, 160, 80, 60), small_colors[layer]),
              tprint("the cubemap layer % does not match its face", layer));
        array_free(face_pixels);
    }

    scene.sphere_count = sphere_count;
    scene.camera = support.orbit_start(xyz(0, 0, 5), xyz(0, 0, 0), 4.0 / 3.0, settings);

    material := scene.material;
    material.reflectivity = 1.0;
    check(set_material(*scene, material), "reflectivity write failed");

    check(render_frame(*scene, target.native_view, 160, 120), "reflective frame failed");
    pixels := read_texture(instance, device, queue, target, 160, 120);
    defer array_free(pixels);
    centre := pixel_at(pixels, 160, 80, 60);
    background := pixel_at(pixels, 160, 80, 20);
    check(centre[0] > 150 && centre[0] > centre[2] + 50, "the sphere does not reflect +Z red");
    check(background[2] > 120 && background[2] > background[0], "the skybox is not -Z blue");
    check(background[3] == 255, "the background is not opaque");

    material.reflectivity = 0.0;
    check(set_material(*scene, material), "reflectivity clear failed");
    check(render_frame(*scene, target.native_view, 160, 120), "direct-lighting frame failed");
    direct_pixels := read_texture(instance, device, queue, target, 160, 120);
    defer array_free(direct_pixels);
    direct_centre := pixel_at(direct_pixels, 160, 80, 60);
    check(direct_centre[0] != centre[0], "reflectivity did not change the sphere");
    check(is_blue(pixel_at(direct_pixels, 160, 80, 20)), "the skybox changed with reflectivity");

    material.reflectivity = 1.0;
    check(set_material(*scene, material), "reflectivity restore failed");

    support.orbit_drag(*scene.camera, 200, 0);
    check(render_frame(*scene, target.native_view, 160, 120), "orbit frame failed");
    orbit_pixels := read_texture(instance, device, queue, target, 160, 120);
    defer array_free(orbit_pixels);
    check(pixel_at(orbit_pixels, 160, 80, 20)[2] != background[2], "orbiting kept the skybox");

    uploads := scene.face_uploads;
    if !check(set_environment(*scene, "beach"), "beach switch failed") return false;
    check(scene.face_uploads == uploads + 6, "the beach switch did not upload six faces");
    check(scene.skybox_state.bind_groups[1].group.native_group == scene.cubemap.group.native_group &&
          scene.sphere_state.bind_groups[1].group.native_group == scene.cubemap.group.native_group,
          "both draws do not share the new cube group");
    check(render_frame(*scene, target.native_view, 160, 120), "beach frame failed");

    missing, missing_ok := load_cubemap(*scene.root, *scene.texture_layout, scene.sampler, "missing");
    check(!missing_ok, "a missing environment loaded");
    if missing_ok release_cubemap(*missing);
    check(scene.cubemap.name == "beach", "a failed load replaced the active environment");
    check(render_frame(*scene, target.native_view, 160, 120), "scene after a failed load failed");

    // Incremental live switch: coalesced requests, cancellation and a cached reselect.
    uploads = scene.face_uploads;
    material_writes := scene.material_writes;
    camera_writes_before := scene.camera_writes;
    #if tgpu.LEDGER_DEBUG textures := tgpu.rootLiveCount(*scene.root, .TEXTURE);
    check(request_environment(*scene, "beach"), "requesting the active set failed");
    check(advance_environment_load(*scene), "advancing an active-set request failed");
    check(scene.face_uploads == uploads && !scene.has_pending_environment,
          "requesting the active set uploaded or started a load");

    check(request_environment(*scene, "beach"), "rapid beach request failed");
    check(request_environment(*scene, "chapel"), "rapid chapel request failed");
    check(advance_environment_load(*scene), "beginning the chapel load failed");
    check(scene.has_pending_environment &&
          scene.pending_environment.cubemap.name == "chapel",
          "the latest environment request was not retained");

    check(request_environment(*scene, "city"), "superseding request failed");
    check(advance_environment_load(*scene), "superseding the chapel load failed");
    check(scene.has_pending_environment && scene.pending_environment.cubemap.name == "city",
          "the superseding environment did not start");
    #if tgpu.LEDGER_DEBUG check(tgpu.rootLiveCount(*scene.root, .TEXTURE) == textures + 1,
                                "a superseded candidate was not released");

    slowest_step_ms: float;
    for step: 0..8 {
        if !scene.has_pending_environment break;
        started_ns, started_ok := to_nanoseconds(current_time_monotonic());
        check(advance_environment_load(*scene), "advancing the city load failed");
        ended_ns, ended_ok := to_nanoseconds(current_time_monotonic());
        if started_ok && ended_ok
            slowest_step_ms = max(slowest_step_ms, cast(float) (ended_ns - started_ns) / 1.0e6);
    }
    print("cubemap reflection incremental load: slowest step % ms
", slowest_step_ms);
    check(!scene.has_pending_environment && scene.cubemap.name == "city",
          "the incremental environment did not publish");
    check(scene.face_uploads == uploads + 6, "the incremental switch did not upload six faces");
    check(scene.skybox_state.bind_groups[1].group.native_group == scene.cubemap.group.native_group &&
          scene.sphere_state.bind_groups[1].group.native_group == scene.cubemap.group.native_group,
          "the incremental switch did not share its group with both draws");
    check(scene.material_writes == material_writes && scene.camera_writes == camera_writes_before,
          "the live switch rewrote material or camera uniforms");
    check(render_frame(*scene, target.native_view, 160, 120), "city frame after the live switch failed");

    // Cache budget: a cached reselect prunes inactive levels without dispatching.
    check(set_subdivisions(*scene, 1), "level 1 selection failed");
    check(set_smooth(*scene, true), "smooth level 1 selection failed");
    scene.generator.cache_limit = 2000;
    dispatches := scene.generator.dispatches;
    check(set_subdivisions(*scene, 0), "smooth level 0 reselect failed");
    check(scene.generator.dispatches == dispatches, "a cached level dispatched again");
    check(inactive_cache_bytes(*scene) <= scene.generator.cache_limit,
          "the inactive cache exceeded its budget");
    check(scene.sphere.buffer.native_buffer != null, "the active cache buffer was evicted");

    check(set_smooth(*scene, false), "flat level 0 reselect failed");
    check(scene.generator.dispatches == dispatches, "a cached flat level dispatched again");
    check(inactive_cache_bytes(*scene) <= scene.generator.cache_limit,
          "the second cached reselect exceeded the cache budget");
    check(scene.sphere.buffer.native_buffer != null, "the second active buffer was evicted");
    check(render_frame(*scene, target.native_view, 160, 120), "cached reselect frame failed");
    scene.generator.cache_limit = ICOSPHERE_CACHE_LIMIT;

    dispatches = scene.generator.dispatches;
    uploads = scene.face_uploads;
    pipeline := scene.sphere_pipeline.pipeline;
    resized, resized_ok := create_target(*scene.root, 200, 140);
    defer tgpu.release(*resized);
    if !check(resized_ok, "resized target failed") return false;

    camera_writes := scene.camera_writes;
    check(handle_resize(*scene, 200, 140), "scene resize failed");
    check(render_frame(*scene, resized.native_view, 200, 140), "resize frame failed");
    check(scene.camera_writes == camera_writes + 1,
          "an aspect change did not write the camera");
    camera_writes = scene.camera_writes;
    check(render_frame(*scene, resized.native_view, 200, 140), "idle frame failed");
    check(scene.camera_writes == camera_writes, "an identical frame rewrote the camera");
    check(scene.generator.dispatches == dispatches && scene.face_uploads == uploads,
          "a resize or idle frame rebuilt resources");
    check(scene.sphere_pipeline.pipeline == pipeline, "a resize rebuilt the sphere pipeline");

    sphere_handle := scene.sphere.buffer.native_buffer;
    check(!set_subdivisions(*scene, 11), "an unsupported subdivision was accepted");
    check(scene.sphere.buffer.native_buffer == sphere_handle,
          "a failed subdivision change replaced the live mesh");

    // Marker orientation through the +Z face, with the sphere hidden so only the skybox shows.
    scene.sphere_count = 0;
    marker, marker_ok := create_marker_cubemap(*scene.root, scene.texture_layout, scene.sampler);
    if !check(marker_ok, "marker cubemap failed") return false;
    check(publish_cubemap(*scene, marker), "marker publish failed");
    scene.camera = support.orbit_start(xyz(0, 0, -5), xyz(0, 0, 0), 4.0 / 3.0, settings);
    check(render_frame(*scene, target.native_view, 160, 120), "marker frame failed");
    marker_pixels := read_texture(instance, device, queue, target, 160, 120);
    // The +Z face is seen from -Z, so the texture's top half stays up while u mirrors.
    check(marker_quadrant(pixel_at(marker_pixels, 160, 60, 40), false, true, false),
          "the +Z marker top-left is not green");
    check(marker_quadrant(pixel_at(marker_pixels, 160, 100, 40), true, false, false),
          "the +Z marker top-right is not red");
    check(marker_quadrant(pixel_at(marker_pixels, 160, 60, 80), true, true, false),
          "the +Z marker bottom-left is not yellow");
    check(marker_quadrant(pixel_at(marker_pixels, 160, 100, 80), false, false, true),
          "the +Z marker bottom-right is not blue");
    array_free(marker_pixels);

    // Injected candidate failure through the incremental path: corrupt one staged face, then restore.
    assets := assets_root();
    broken_path := tprint("%/campsite/negz.jpg", assets);
    original, original_ok := read_entire_file(broken_path, log_errors = false);
    defer free(original);

    if check(original_ok, "could not read the face to corrupt") {
        garbage := "not a jpeg";
        corrupt_ok := write_entire_file(broken_path, garbage.data, garbage.count);
        if check(corrupt_ok, "could not corrupt the staged face") {
            active := scene.cubemap.name;
            #if tgpu.LEDGER_DEBUG textures := tgpu.rootLiveCount(*scene.root, .TEXTURE);
            uploads := scene.face_uploads;

            check(request_environment(*scene, "campsite"), "the corrupt environment request failed");
            failed := false;
            for step: 0..8 {
                if !advance_environment_load(*scene) {
                    failed = true;
                    break;
                }
                if !scene.has_pending_environment break;
            }

            check(write_entire_file(broken_path, original.data, original.count),
                  "could not restore the staged face");
            check(failed, "a corrupt face loaded");
            check(scene.cubemap.name == active,
                  "a failed incremental switch replaced the active environment");
            #if tgpu.LEDGER_DEBUG check(tgpu.rootLiveCount(*scene.root, .TEXTURE) == textures,
                                        "a failed incremental switch retained its texture");
            check(scene.face_uploads == uploads,
                  "a failed incremental switch published face uploads");
            check(render_frame(*scene, target.native_view, 160, 120),
                  "the active scene stopped drawing after a failed switch");
        }
    }

    return true;
}

create_target :: (root: *tgpu.Root, width, height: s32) -> texture: tgpu.Texture, success: bool {
    return tgpu.createTexture(root, .{
        width = width, height = height, format = .RGBA8Unorm,
        usage = .RenderAttachment | .CopySrc, label = "cubemap smoke target",
    });
}

read_texture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, texture: tgpu.Texture,
                 width, height: s32) -> [] u8 {
    return webgpu_read_texture(instance, device, queue, texture.native_texture, width, height);
}

pixel_at :: (pixels: [] u8, width, x, y: s32) -> *u8 {
    return pixels.data + (y * width + x) * 4;
}

is_blue :: (pixel: *u8) -> bool {
    return cast(s32) pixel[2] > 120 && cast(s32) pixel[2] > cast(s32) pixel[0];
}

close_enough :: (pixel: *u8, color: Vector4) -> bool {
    expected: [3] float = .[color.x, color.y, color.z];
    for channel: 0..2 if abs(cast(s32) pixel[channel] - cast(s32) (expected[channel] * 255)) > 20
        return false;
    return true;
}

// Channel presence for a marker quadrant.
marker_quadrant :: (pixel: *u8, red, green, blue: bool) -> bool {
    return (cast(s32) pixel[0] > 150) == red &&
           (cast(s32) pixel[1] > 150) == green &&
           (cast(s32) pixel[2] > 150) == blue;
}

cube_bind_fails :: (root: *tgpu.Root, layout: tgpu.Shared_Bind_Group_Layout,
                     view: tgpu.Texture_View, sampler: tgpu.Sampler) -> bool {
    group, ok := tgpu.createBindGroup(root, layout, .[
        tgpu.namedTextureCubeEntry("cubemap", view),
        tgpu.namedFilteringSamplerEntry("texSampler", sampler),
    ]);

    if ok tgpu.release(*group);
    return !ok;
}

create_solid_cubemap :: (root: *tgpu.Root, layout: tgpu.Shared_Bind_Group_Layout,
                         sampler: tgpu.Sampler, colors: [6]Vector4) -> cubemap: Cubemap, success: bool {
    texture, texture_ok := tgpu.createTexture(root, .{
        width = 4, height = 4, format = .RGBA8Unorm, usage = .TextureBinding | .CopyDst,
        layers = 6, label = "smoke solid cubemap",
    });
    if !texture_ok return .{}, false;

    cubemap.texture = texture;
    cubemap.name = "smoke-solid";
    defer { if !success release_cubemap(*cubemap); }

    for color, layer: colors {
        pixels: [4 * 4 * 4] u8;
        for texel: 0..15 {
            pixels[texel * 4 + 0] = cast(u8) (clamp(color.x, 0, 1) * 255);
            pixels[texel * 4 + 1] = cast(u8) (clamp(color.y, 0, 1) * 255);
            pixels[texel * 4 + 2] = cast(u8) (clamp(color.z, 0, 1) * 255);
            pixels[texel * 4 + 3] = 255;
        }
        if !tgpu.writeTextureLayer(root, cubemap.texture, pixels, cast(u32) layer) return .{}, false;
    }

    desc: WGPUTextureViewDescriptor;
    desc.dimension = .Cube;
    desc.mipLevelCount = 1;
    desc.arrayLayerCount = 6;

    cubemap.view, texture_ok = tgpu.createTextureView(root, cubemap.texture, *desc);
    if !texture_ok return .{}, false;

    cubemap.group, texture_ok = tgpu.createBindGroup(root, layout, .[
        tgpu.namedTextureCubeEntry("cubemap", cubemap.view),
        tgpu.namedFilteringSamplerEntry("texSampler", sampler),
    ]);
    if !texture_ok return .{}, false;

    cubemap.alive = true;
    success = true;
    return cubemap, true;
}

create_marker_cubemap :: (root: *tgpu.Root, layout: tgpu.Shared_Bind_Group_Layout,
                          sampler: tgpu.Sampler) -> cubemap: Cubemap, success: bool {
    texture, texture_ok := tgpu.createTexture(root, .{
        width = 64, height = 64, format = .RGBA8Unorm, usage = .TextureBinding | .CopyDst,
        layers = 6, label = "smoke marker cubemap",
    });
    if !texture_ok return .{}, false;

    cubemap.texture = texture;
    cubemap.name = "smoke-marker";
    defer { if !success release_cubemap(*cubemap); }

    for layer: 0..5 {
        pixels: [64 * 64 * 4] u8;
        for y: 0..63 {
            for x: 0..63 {
                offset := (y * 64 + x) * 4;
                // +Z quadrants: top-left red, top-right green, bottom-left blue, bottom-right yellow.
                if layer == 4 {
                    if y < 32 {
                        if x < 32 pixels[offset + 0] = 255;
                        else pixels[offset + 1] = 255;
                    } else {
                        if x < 32 pixels[offset + 2] = 255;
                        else {
                            pixels[offset + 0] = 255;
                            pixels[offset + 1] = 255;
                        }
                    }
                }
                pixels[offset + 3] = 255;
            }
        }
        if !tgpu.writeTextureLayer(root, cubemap.texture, pixels, cast(u32) layer) return .{}, false;
    }

    desc: WGPUTextureViewDescriptor;
    desc.dimension = .Cube;
    desc.mipLevelCount = 1;
    desc.arrayLayerCount = 6;

    cubemap.view, texture_ok = tgpu.createTextureView(root, cubemap.texture, *desc);
    if !texture_ok return .{}, false;

    cubemap.group, texture_ok = tgpu.createBindGroup(root, layout, .[
        tgpu.namedTextureCubeEntry("cubemap", cubemap.view),
        tgpu.namedFilteringSamplerEntry("texSampler", sampler),
    ]);
    if !texture_ok return .{}, false;

    cubemap.alive = true;
    success = true;
    return cubemap, true;
}

read_buffer :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, buffer: WGPUBuffer,
                byte_size: u64) -> bytes: [..] u8, success: bool {
    staging_desc: WGPUBufferDescriptor;
    staging_desc.size = byte_size;
    staging_desc.usage = .MapRead | .CopyDst;
    staging := wgpuDeviceCreateBuffer(device, *staging_desc);
    if !staging return bytes, false;
    defer wgpuBufferRelease(staging);

    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return bytes, false;
    defer wgpuCommandEncoderRelease(encoder);

    wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, staging, 0, byte_size);
    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return bytes, false;
    defer wgpuCommandBufferRelease(commands);
    wgpuQueueSubmit(queue, 1, *commands);

    if !webgpu_map_buffer(instance, staging, .Read, 0, byte_size) return bytes, false;
    mapped := wgpuBufferGetConstMappedRange(staging, 0, byte_size);
    if !mapped {
        wgpuBufferUnmap(staging);
        return bytes, false;
    }
    array_resize(*bytes, cast(s64) byte_size);
    memcpy(bytes.data, mapped, cast(s64) byte_size);
    wgpuBufferUnmap(staging);

    return bytes, true;
}

check_close :: (actual, expected, epsilon: float, message: string) -> bool {
    return check(abs(actual - expected) <= epsilon, "%: % vs %", message, actual, expected);
}

check :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: %\n", tprint(message, ..args));
    }
    return ok;
}

