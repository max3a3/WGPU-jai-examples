// GPU-subdivided icosphere generator, mirroring icosphere.ts.
//
// Level 0 is the 12-vertex golden-ratio seed expanded to 60 triangle-list vertices and packed into
// 16-byte half-float records. Each later level reads the previous level's storage and writes four
// children per triangle with one 256-thread compute pass. Buffers carry `.Vertex` usage so the final
// level is drawn directly without a CPU copy.

#import "Basic";
#import "Math";
String :: #import "String";

ICOSPHERE_WORKGROUP_SIZE :: 256;
ICOSPHERE_MAX_LEVEL :: 10;// Inactive cached levels above this total are evicted, largest first.
ICOSPHERE_CACHE_LIMIT :: 128 * 1024 * 1024;

Icosphere_Level :: struct {
    level: s64;
    smooth: bool;
    vertices: tgpu.Mutable(ComputeVertex);
}

Icosphere_Generator :: struct {
    root: *tgpu.Root;
    instance: WGPUInstance;
    pipeline: tgpu.Compute_Pipeline;
    layout: tgpu.Shared_Bind_Group_Layout;
    smooth_uniform: tgpu.Typed_Uniform(u32);
    levels: [..]Icosphere_Level;
    max_bytes: u64;
    max_workgroups_x: u32;
    cache_limit: u64 = ICOSPHERE_CACHE_LIMIT;
    dispatches: u64;
    cache_misses: u64;
    alive: bool;
}

// `max_bytes` is the smaller of the device's storage-binding and buffer limits.
init_icosphere_generator :: (generator: *Icosphere_Generator, root: *tgpu.Root,
                             instance: WGPUInstance, max_bytes: u64) -> bool {
    generator.* = .{};
    generator.root = root;
    generator.instance = instance;
    generator.max_bytes = max_bytes;

    limits: WGPULimits;
    if wgpuDeviceGetLimits(root.device, *limits) != .Success {
        log_error("cubemap-reflection: could not query the compute workgroup limit");
        return false;
    }
    generator.max_workgroups_x = limits.maxComputeWorkgroupsPerDimension;

    layout_ok: bool;
    generator.layout, layout_ok = tgpu.bindGroupLayout(root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("prevVertices", ComputeVertex, 1, .READ_ONLY, .Compute),
        tgpu.storageBufferBinding("nextVertices", ComputeVertex, 1, .READ_WRITE, .Compute),
        tgpu.uniformBinding("smoothFlag", u32, .Compute),
    ]);
    if !layout_ok return false;

    generator.smooth_uniform, layout_ok = tgpu.createUniform(root, u32, 0);
    if !layout_ok return false;

    source := String.join(HELPER_WGSL, "\n", SUBDIVIDE_WGSL);
    defer free(source);

    generator.pipeline, layout_ok = tgpu.createComputePipeline(root, source, *generator.layout,
                                                               "subdivide");
    if !layout_ok return false;

    generator.alive = true;
    return true;
}

destroy_icosphere_generator :: (generator: *Icosphere_Generator) {
    if !generator return;

    for level: generator.levels {
        tgpu.release(*level.vertices.buffer);
    }

    array_free(generator.levels);
    tgpu.release(*generator.pipeline);
    tgpu.release(*generator.smooth_uniform);
    tgpu.release(*generator.layout);
    generator.* = .{};
}

icosphere_vertex_count :: (level: s64) -> u64 {
    return 60 * (cast(u64) 1 << cast(u64) (level * 2));
}

icosphere_byte_size :: (level: s64) -> u64 {
    return icosphere_vertex_count(level) * 16;
}

// One row of 256-thread workgroups covers every triangle at this level.
icosphere_workgroups :: (level: s64) -> u64 {
    triangles := icosphere_vertex_count(level) / 3;
    return (triangles + ICOSPHERE_WORKGROUP_SIZE - 1) / ICOSPHERE_WORKGROUP_SIZE;
}

// The highest level at or below `requested` that fits the buffer bound and one dispatch row,
// clamped to the supported range.
effective_icosphere_level :: (requested: s64, max_bytes: u64, max_workgroups_x: u32) -> s64 {
    effective := min(max(requested, 0), ICOSPHERE_MAX_LEVEL);

    while effective > 0 &&
          (icosphere_byte_size(effective) > max_bytes ||
           icosphere_workgroups(effective) > cast(u64) max_workgroups_x) {
        effective -= 1;
    }

    return effective;
}

// Returns the cached or newly built level for the effective subdivision and normal mode.
icosphere_generate :: (generator: *Icosphere_Generator, requested: s64, smooth: bool) ->
        vertices: tgpu.Mutable(ComputeVertex), effective: s64, success: bool {
    if !generator.alive || !generator.root {
        log_error("cubemap-reflection: the icosphere generator is not live");
        return .{}, 0, false;
    }

    effective = effective_icosphere_level(requested, generator.max_bytes,
                                          generator.max_workgroups_x);

    for level: generator.levels {
        if level.level == effective && level.smooth == smooth return level.vertices, effective, true;
    }

    // Start from the nearest cached predecessor of the same mode, else rebuild level 0.
    start_level: s64 = -1;

    for level: generator.levels {
        if level.smooth != smooth || level.level >= effective || level.level <= start_level continue;
        start_level = level.level;
    }

    if start_level < 0 {
        base, base_ok := create_base_level(generator, smooth);
        if !base_ok return .{}, effective, false;

        if effective == 0 return base, 0, true;
        start_level = 0;
    }

    previous: tgpu.Mutable(ComputeVertex);

    for level: generator.levels {
        if level.level == start_level && level.smooth == smooth previous = level.vertices;
    }

    if !tgpu.write(generator.root, *generator.smooth_uniform, ifx smooth then 1 else 0) {
        return .{}, effective, false;
    }

    dispatches: [..]tgpu.Compute_Dispatch;
    groups: [..]tgpu.BindGroup;
    candidates: [..]Icosphere_Level;
    defer array_free(dispatches);
    defer array_free(groups);
    defer array_free(candidates);

    committed := false;

    defer {
        if !committed {
            for group: groups tgpu.release(*group);
            for level: candidates tgpu.release(*level.vertices.buffer);
        }
    }

    previous_count := icosphere_vertex_count(start_level);

    wgpuDevicePushErrorScope(generator.root.device, .Validation);
    wgpuDevicePushErrorScope(generator.root.device, .OutOfMemory);
    scopes_open := true;

    defer {
        if scopes_open {
            webgpu_pop_error_scope(generator.instance, generator.root.device);
            webgpu_pop_error_scope(generator.instance, generator.root.device);
        }
    }

    for step: 1..effective - start_level {
        level := start_level + step;
        next_ok: bool;
        next: tgpu.Mutable(ComputeVertex);
        next, next_ok = tgpu.createMutable(generator.root, ComputeVertex,
                                           cast(s64) icosphere_vertex_count(level), .Vertex);
        if !next_ok return .{}, effective, false;

        group_ok: bool;
        group: tgpu.BindGroup;
        group, group_ok = tgpu.createBindGroup(generator.root, generator.layout, .[
            tgpu.namedStorageEntry("prevVertices", previous),
            tgpu.namedStorageEntry("nextVertices", next),
            tgpu.namedEntry("smoothFlag", generator.smooth_uniform),
        ]);

        if !group_ok {
            tgpu.release(*next.buffer);
            return .{}, effective, false;
        }

        triangle_count := previous_count / 3;
        total_workgroups := (triangle_count + ICOSPHERE_WORKGROUP_SIZE - 1) / ICOSPHERE_WORKGROUP_SIZE;

        dispatch, dispatch_ok := tgpu.prepareComputeDispatch(generator.pipeline, group,
                                                             cast(u32) total_workgroups, 1, 1);
        if !dispatch_ok {
            tgpu.release(*group);
            tgpu.release(*next.buffer);
            return .{}, effective, false;
        }

        array_add(*groups, group);
        array_add(*candidates, Icosphere_Level.{ level = level, smooth = smooth, vertices = next });
        array_add(*dispatches, dispatch);

        previous = next;
        previous_count = icosphere_vertex_count(level);
    }

    submitted := tgpu.dispatchMany(dispatches);
    oom_error := WGPUErrorType.NoError;
    validation_error := WGPUErrorType.NoError;
    oom_message, validation_message: string;

    if submitted {
        oom_error, oom_message = webgpu_pop_error_scope(generator.instance, generator.root.device);
        validation_error, validation_message = webgpu_pop_error_scope(generator.instance,
                                                                      generator.root.device);
        scopes_open = false;
    }

    if !submitted || oom_error != .NoError || validation_error != .NoError {
        if !submitted {
            log_error("cubemap-reflection: could not submit the subdivision batch");
        } else {
            log_error("cubemap-reflection: subdivision submission failed: % % / % %",
                      oom_error, oom_message, validation_error, validation_message);
        }
        return .{}, effective, false;
    }

    generator.dispatches += cast(u64) dispatches.count;
    generator.cache_misses += 1;
    committed = true;

    for group: groups tgpu.release(*group);

    for level: candidates array_add(*generator.levels, level);

    for level: generator.levels {
        if level.level == effective && level.smooth == smooth return level.vertices, effective, true;
    }

    return .{}, effective, false;
}

#scope_file

SUBDIVIDE_WGSL :: #string WGSL
fn write_vertex(index: u32, position: vec4f, flat_normal: vec4f) {
    var normal = position;
    if (smoothFlag == 0u) {
        normal = flat_normal;
    }

    let packed_position = pack_vec2u(position);
    let packed_normal = pack_vec2u(normal);
    nextVertices[index].position_xy = packed_position.x;
    nextVertices[index].position_zw = packed_position.y;
    nextVertices[index].normal_xy = packed_normal.x;
    nextVertices[index].normal_zw = packed_normal.y;
}

fn write_triangle(base: u32, a: vec4f, b: vec4f, c: vec4f) {
    let normal = average_normal(a, b, c);
    write_vertex(base + 0u, a, normal);
    write_vertex(base + 1u, b, normal);
    write_vertex(base + 2u, c, normal);
}

@compute @workgroup_size(256, 1, 1)
fn subdivide(@builtin(global_invocation_id) gid: vec3u) {
    let triangle_count = u32(arrayLength(&prevVertices) / 3u);
    let triangle_index = gid.x;
    if (triangle_index >= triangle_count) {
        return;
    }

    let base = triangle_index * 3u;
    let p1 = unpack_vec2u(vec2u(prevVertices[base].position_xy, prevVertices[base].position_zw));
    let p2 = unpack_vec2u(vec2u(prevVertices[base + 1u].position_xy, prevVertices[base + 1u].position_zw));
    let p3 = unpack_vec2u(vec2u(prevVertices[base + 2u].position_xy, prevVertices[base + 2u].position_zw));

    let v12 = vec4f(normalize(calculate_midpoint(p1, p2).xyz), 1.0);
    let v23 = vec4f(normalize(calculate_midpoint(p2, p3).xyz), 1.0);
    let v31 = vec4f(normalize(calculate_midpoint(p3, p1).xyz), 1.0);

    let out = triangle_index * 12u;

    write_triangle(out + 0u, p1, v12, v31);
    write_triangle(out + 3u, p2, v23, v12);
    write_triangle(out + 6u, p3, v31, v23);
    write_triangle(out + 9u, v12, v23, v31);
}
WGSL

create_base_level :: (generator: *Icosphere_Generator, smooth: bool) -> vertices: tgpu.Mutable(ComputeVertex), success: bool {
    seeds := base_icosphere(smooth);
    defer array_free(seeds);

    vertices, success = tgpu.createMutable(generator.root, ComputeVertex, 60, .Vertex);

    if !success return .{}, false;

    if !tgpu.write(generator.root, vertices, seeds) {
        tgpu.release(*vertices.buffer);
        return .{}, false;
    }

    array_add(*generator.levels, Icosphere_Level.{ level = 0, smooth = smooth, vertices = vertices });
    generator.cache_misses += 1;

    return vertices, true;
}

base_icosphere :: (smooth: bool) -> vertices: [..]ComputeVertex {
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

            if smooth {
                array_add(*vertices, pack_vertex(vertex, .{ vertex.x, vertex.y, vertex.z, 1.0 }));
            } else {
                array_add(*vertices, pack_vertex(vertex, .{ normal.x, normal.y, normal.z, 0.0 }));
            }
        }
    }

    return vertices;
}

#scope_module

// Evicts the largest inactive levels until the inactive cache fits the byte bound.
prune_icosphere_cache :: (generator: *Icosphere_Generator, active_level: s64, smooth: bool) {
    inactive_bytes: u64;

    for level: generator.levels {
        if level.level == active_level && level.smooth == smooth continue;
        inactive_bytes += level.vertices.buffer.byte_size;
    }

    while inactive_bytes > generator.cache_limit {
        largest := -1;
        largest_bytes: u64;

        for level, index: generator.levels {
            if level.level == active_level && level.smooth == smooth continue;
            if level.vertices.buffer.byte_size > largest_bytes {
                largest = index;
                largest_bytes = level.vertices.buffer.byte_size;
            }
        }

        if largest < 0 break;

        inactive_bytes -= largest_bytes;
        tgpu.release(*generator.levels[largest].vertices.buffer);

        for index: largest..generator.levels.count - 2 {
            generator.levels[index] = generator.levels[index + 1];
        }
        array_resize(*generator.levels, generator.levels.count - 1);
    }
}
