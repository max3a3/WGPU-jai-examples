// Offscreen smoke for the fluid example: seed, CPU/GPU grid parity, display probes, the atomic
// binding contract, scheduler cadence and host leaks.
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
String :: #import "String";
#load "fluid_atomics.jai";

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
    print("fluid atomics smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if !ok || count != 0 exit(1);
}

check :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: ");
        print(message, ..args);
        print("\n");
    }
    return ok;
}

check_close :: (actual, expected, tolerance: float, message: string) -> bool {
    return check(abs(actual - expected) <= tolerance, "%: got %, expected %", message, actual,
                 expected);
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
    print("fluid atomics smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    if !check_scheduler() return false;
    if !check_atomic_binding(instance, device) return false;
    if !check_config_rejections(instance, device) return false;
    if !check_seed(instance, device) return false;
    if !check_cpu_parity(instance, device, queue) return false;
    return check_display(instance, device, queue);
}

// --- Scheduler ------------------------------------------------------------------------------

check_scheduler :: () -> bool {
    scheduler: Fluid_Scheduler;
    check(scheduler.pending, "a fresh scheduler must hold the startup tick");

    // A pending tick retains elapsed time instead of consuming it on repeated skipped attempts.
    scheduler.pending = false;
    scheduler.accumulated_ms = 0;
    fluid_scheduler_advance(*scheduler, 100.0);
    check(scheduler.pending && abs(scheduler.accumulated_ms - 75.0) < 0.001,
          "a 100 ms sample did not queue one tick and retain 75 ms");

    for attempt: 0..2 {
        fluid_scheduler_advance(*scheduler, 0.0);
        check(scheduler.pending && abs(scheduler.accumulated_ms - 75.0) < 0.001,
              "a skipped acquisition consumed the remainder");
    }

    fluid_scheduler_presented(*scheduler, true);
    check(!scheduler.pending, "a submission did not clear the pending tick");

    for tick: 0..2 {
        fluid_scheduler_advance(*scheduler, 0.0);
        check(scheduler.pending, "the retained budget did not schedule tick %", tick + 1);
        fluid_scheduler_presented(*scheduler, true);
    }
    fluid_scheduler_advance(*scheduler, 0.0);
    check(!scheduler.pending, "the scheduler scheduled a tick without budget");

    // Sub-interval, exact threshold and a delayed interval.
    scheduler.accumulated_ms = 0;
    fluid_scheduler_advance(*scheduler, 24.9);
    check(!scheduler.pending && abs(scheduler.accumulated_ms - 24.9) < 0.001,
          "a sub-interval sample scheduled a tick");

    fluid_scheduler_advance(*scheduler, 0.2);
    check(scheduler.pending && abs(scheduler.accumulated_ms - 0.1) < 0.001,
          "the exact threshold did not retain the remainder");

    fluid_scheduler_presented(*scheduler, false);
    check(scheduler.pending, "a skipped acquisition consumed the pending tick");
    fluid_scheduler_presented(*scheduler, true);
    check(!scheduler.pending, "a drawn frame did not consume the pending tick");

    scheduler.accumulated_ms = 0;
    fluid_scheduler_advance(*scheduler, 60.0);
    check(scheduler.pending && abs(scheduler.accumulated_ms - 35.0) < 0.001,
          "a delayed interval did not consume exactly one step");
    fluid_scheduler_presented(*scheduler, true);
    fluid_scheduler_advance(*scheduler, 0.0);
    check(scheduler.pending && abs(scheduler.accumulated_ms - 10.0) < 0.001,
          "the carried remainder did not schedule the next step");

    return true;
}

// --- Atomic binding -------------------------------------------------------------------------

ATOMIC_TEST_WGSL :: #string WGSL
@compute @workgroup_size(1, 1, 1)
fn main() {
    atomicAdd(&atomicValues[0], 5u);
}
WGSL

check_atomic_binding :: (instance: WGPUInstance, device: WGPUDevice) -> bool {
    root, root_ok := tgpu.initFromDevice(device);
    defer tgpu.destroy(*root);
    if !check(root_ok, "atomic root failed") return false;

    layout, layout_ok := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[
        tgpu.storageBufferBinding("values", u32, 4, .READ_ONLY, .Compute),
        tgpu.atomicU32StorageBinding("atomicValues", 4),
    ]);
    defer tgpu.release(*layout);
    if !check(layout_ok, "atomic layout failed") return false;

    declaration := tgpu.sharedLayoutWGSL(*layout, 0, .Compute);
    defer free(declaration);
    has_atomic, _ := String.contains(declaration, "array<atomic<u32>, 4>");
    check(has_atomic, "the atomic declaration is missing");
    has_scalar, _ := String.contains(declaration, "array<u32, 4>");
    check(has_scalar, "the ordinary declaration changed");

    values, values_ok := tgpu.createScalarStorage(*root, u32, 4);
    defer tgpu.release(*values);
    atomic_values, atomic_ok := tgpu.createScalarStorage(*root, u32, 4);
    defer tgpu.release(*atomic_values);
    if !check(values_ok && atomic_ok, "atomic storage failed") return false;

    seed_values: [4] u32 = .[1, 2, 3, 4];
    check(tgpu.write(*root, values, seed_values), "ordinary storage write failed");

    group, group_ok := tgpu.createBindGroup(*root, layout, .[
        tgpu.namedStorageEntry("values", values),
        tgpu.namedStorageEntry("atomicValues", atomic_values),
    ]);
    defer tgpu.release(*group);
    if !check(group_ok, "atomic bind group failed") return false;

    pipeline, pipeline_ok := tgpu.createComputePipeline(*root, ATOMIC_TEST_WGSL, *layout, "main");
    defer tgpu.release(*pipeline);
    if !check(pipeline_ok, "atomic compute pipeline failed") return false;

    dispatch, dispatch_ok := tgpu.prepareComputeDispatch(pipeline, group, 1, 1, 1);
    check(dispatch_ok && tgpu.dispatchMany(.[dispatch]), "atomic dispatch failed");

    readback: [4] u32;
    if !check(tgpu.read(instance, *root, atomic_values, readback), "atomic readback failed") return false;
    check(readback[0] == 5 && readback[1] == 0 && readback[2] == 0 && readback[3] == 0,
          "atomicAdd did not reach the buffer");

    wrong_count, wrong_count_ok := tgpu.createScalarStorage(*root, u32, 3);
    defer tgpu.release(*wrong_count);
    if check(wrong_count_ok, "wrong-count storage failed") {
        _, wrong_group := tgpu.createBindGroup(*root, layout, .[
            tgpu.namedStorageEntry("values", values),
            tgpu.namedStorageEntry("atomicValues", wrong_count),
        ]);
        check(!wrong_group, "a wrong atomic count was accepted");
    }

    aliased, aliased_ok := tgpu.createBindGroup(*root, layout, .[
        tgpu.namedStorageEntry("values", atomic_values),
        tgpu.namedStorageEntry("atomicValues", atomic_values),
    ]);
    if check(aliased_ok, "an aliased atomic group was rejected too early") {
        _, alias_dispatch := tgpu.prepareComputeDispatch(pipeline, aliased, 1, 1, 1);
        check(!alias_dispatch, "a group aliasing a read and write buffer was accepted");
        tgpu.release(*aliased);
    }

    bad := tgpu.atomicU32StorageBinding("atomicValues", 4);
    bad.host_type = type_info(s32);
    _, bad_layout := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[bad]);
    check(!bad_layout, "a non-u32 atomic binding was accepted");

    malformed_uniform := tgpu.uniformBinding("atomicUniform", u32, .Compute);
    malformed_uniform.atomic = true;
    _, malformed_layout := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[malformed_uniform]);
    check(!malformed_layout, "the atomic qualifier on a scalar uniform was accepted");

    read_only := tgpu.atomicU32StorageBinding("atomicValues", 4);
    read_only.access = .READ_ONLY;
    _, read_only_layout := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[read_only]);
    check(!read_only_layout, "a read-only atomic binding was accepted");

    fragment_visible := tgpu.atomicU32StorageBinding("atomicValues", 4);
    fragment_visible.visibility = .Fragment;
    _, fragment_layout := tgpu.bindGroupLayout(*root, tgpu.Uniform_Binding.[fragment_visible]);
    check(!fragment_layout, "a fragment-visible atomic binding was accepted");

    return true;
}

check_config_rejections :: (instance: WGPUInstance, device: WGPUDevice) -> bool {
    bad_configs: [5] Fluid_Config = .[
        .{ width = -1, height = -1 },
        .{ width = 0, height = 5 },
        .{ width = 5, height = 0 },
        .{ width = cast(s64) 0x1_0000_0000, height = 1 },
        .{ width = 65536, height = 65536 },
    ];

    for config: bad_configs {
        fluid: Fluid;
        defer deinit(*fluid);
        if !check(init_root(*fluid, instance, device), "rejection fixture root failed") return false;
        #if tgpu.LEDGER_DEBUG live := tgpu.rootLiveCount(*fluid.root);
        check(!init_resources(*fluid, config, .RGBA8Unorm),
              "an invalid grid % x % was accepted", config.width, config.height);
        #if tgpu.LEDGER_DEBUG check(tgpu.rootLiveCount(*fluid.root) == live,
                                    "a rejected grid changed the live ledger");
    }

    fluid: Fluid;
    defer deinit(*fluid);
    if !check(init_root(*fluid, instance, device), "viscosity fixture root failed") return false;
    #if tgpu.LEDGER_DEBUG live := tgpu.rootLiveCount(*fluid.root);
    check(!init_resources(*fluid, .{ width = 4, height = 4, viscosity = -1 }, .RGBA8Unorm),
          "a negative viscosity was accepted");
    #if tgpu.LEDGER_DEBUG check(tgpu.rootLiveCount(*fluid.root) == live,
                                "a rejected viscosity changed the live ledger");

    return true;
}

// --- Seed -----------------------------------------------------------------------------------

// The sample scene as a CPU grid, mirroring the production integer stamps.
cpu_sample_grid :: () -> grid: Cpu_Grid, success: bool {
    cells: [0] Fixture_Cell;
    grid, success = cpu_grid_from_cells(FLUID_DEFAULT_SIZE, FLUID_DEFAULT_SIZE, 1000, cells);
    if !success return .{}, false;

    middle: s32 = FLUID_DEFAULT_SIZE / 2;
    radius: s32 = FLUID_DEFAULT_SIZE / 8;
    cpu_stamp_disk(*grid, middle, middle, radius, CELL_WALL);

    source_y: s32 = middle + FLUID_DEFAULT_SIZE / 4;
    cpu_stamp_disk(*grid, middle, source_y, min(radius / 8, 6), CELL_SOURCE);
    cpu_stamp_line(*grid, 0, 0, FLUID_DEFAULT_SIZE - 1, 0, CELL_WALL);

    side_wall_top: s32 = FLUID_DEFAULT_SIZE / 8 - 1;
    if side_wall_top >= 0 {
        cpu_stamp_line(*grid, 0, 0, 0, side_wall_top, CELL_WALL);
        cpu_stamp_line(*grid, FLUID_DEFAULT_SIZE - 1, 0, FLUID_DEFAULT_SIZE - 1, side_wall_top,
                       CELL_WALL);
    }

    return grid, true;
}

cpu_stamp_disk :: (grid: *Cpu_Grid, cx, cy, radius: s32, kind: u32) {
    radius_squared := radius * radius;
    for y: 0..grid.height - 1 {
        for x: 0..grid.width - 1 {
            dx := x - cx;
            dy := y - cy;
            if dx * dx + dy * dy > radius_squared continue;
            grid.flags[cast(s64) y * grid.width + x] = kind;
        }
    }
}

cpu_stamp_line :: (grid: *Cpu_Grid, x0, y0, x1, y1: s32, kind: u32) {
    min_x := min(x0, x1);
    max_x := max(x0, x1);
    min_y := min(y0, y1);
    max_y := max(y0, y1);

    for y: max(0, min_y - 1)..min(grid.height - 1, max_y + 1) {
        for x: max(0, min_x - 1)..min(grid.width - 1, max_x + 1) {
            if x0 == x1 {
                if abs(x - x0) <= 0.5 && y >= min_y && y <= max_y
                    grid.flags[cast(s64) y * grid.width + x] = kind;
            } else {
                if abs(y - y0) <= 0.5 && x >= min_x && x <= max_x
                    grid.flags[cast(s64) y * grid.width + x] = kind;
            }
        }
    }
}

check_seed :: (instance: WGPUInstance, device: WGPUDevice) -> bool {
    fluid: Fluid;
    defer deinit(*fluid);
    if !check(init_root(*fluid, instance, device), "seed root failed") return false;
    if !check(init_resources(*fluid, .{}, .RGBA8Unorm), "seed init failed") return false;
    if !check(fluid_seed_sample(*fluid), "seed failed") return false;

    flags: [FLUID_DEFAULT_SIZE * FLUID_DEFAULT_SIZE] u32;
    water: [FLUID_DEFAULT_SIZE * FLUID_DEFAULT_SIZE] u32;
    next_water: [FLUID_DEFAULT_SIZE * FLUID_DEFAULT_SIZE] u32;

    if !check(tgpu.read(instance, *fluid.root, fluid.flags, flags), "flag readback failed") {
        return false;
    }
    if !check(tgpu.readPair(instance, *fluid.root, fluid.current_water, water, 0,
                            fluid.next_water, next_water, 0), "water readback failed") {
        return false;
    }

    walls: s64;
    sources: s64;
    for kind: flags {
        if kind == CELL_WALL walls += 1;
        if kind == CELL_SOURCE sources += 1;
    }

    check(walls == 87, "the seed has % wall cells, expected 87", walls);
    check(sources == 1, "the seed has % source cells, expected 1", sources);
    check(flags[24 * 32 + 16] == CELL_SOURCE, "the source is not at (16, 24)");

    zero_water := true;
    for value: water if value != 0 zero_water = false;
    for value: next_water if value != 0 zero_water = false;
    check(zero_water, "the seed uploaded nonzero water");

    target, target_ok := create_target(*fluid.root, 64, 64);
    defer tgpu.release(*target);
    if !check(target_ok, "seed target failed") return false;

    check(fluid_record_frame(*fluid, target.native_view, 64, 64, true), "startup tick failed");
    if !check(tgpu.readPair(instance, *fluid.root, fluid.current_water, water, 0,
                            fluid.next_water, next_water, 0), "post-tick readback failed") {
        return false;
    }

    source_index := 24 * 32 + 16;
    below_index := 23 * 32 + 16;
    check(water[source_index] == 20 && next_water[source_index] == 20,
          "the source did not start at 20 in both buffers (% / %)", water[source_index],
          next_water[source_index]);
    check(water[below_index] == 0, "the startup tick already moved water down");

    check(fluid_record_frame(*fluid, target.native_view, 64, 64, true), "second tick failed");
    if !check(tgpu.readPair(instance, *fluid.root, fluid.current_water, water, 0,
                            fluid.next_water, next_water, 0), "second readback failed") {
        return false;
    }

    check(water[below_index] == 20, "the cell below the source holds %, expected 20",
          water[below_index]);
    check(water[source_index] == 20, "the source was not refilled");
    check(memcmp(water.data, next_water.data, cast(s64) water.count * 4) == 0,
          "the snapshots disagree after a complete tick");
    check(fluid.ticks == 2 && fluid.copies == 2 && fluid.copied_bytes == 2 * 4096 &&
          fluid.submissions == 2, "the tick counters are wrong");

    // A full-array checkpoint of the default scene beyond the first two ticks.
    cpu, cpu_ok := cpu_sample_grid();
    defer free_cpu_grid(*cpu);
    if !check(cpu_ok, "the CPU sample grid failed") return false;

    if !check(fluid_record_frame(*fluid, target.native_view, 64, 64, true), "third tick failed") {
        return false;
    }
    if !check(fluid_record_frame(*fluid, target.native_view, 64, 64, true), "fourth tick failed") {
        return false;
    }

    cpu_step(*cpu);
    cpu_step(*cpu);
    cpu_step(*cpu);
    cpu_step(*cpu);

    if !check(tgpu.readPair(instance, *fluid.root, fluid.current_water, water, 0,
                            fluid.next_water, next_water, 0), "checkpoint readback failed") {
        return false;
    }

    for index: 0..water.count - 1 {
        if water[index] != cpu.current[index] {
            check(false, "the default checkpoint differs at %: GPU %, CPU %", index,
                  water[index], cpu.current[index]);
            return false;
        }
        if next_water[index] != water[index] {
            check(false, "the default checkpoint snapshots differ at %", index);
            return false;
        }
    }
    check(true, "the default scene matches the CPU reference after four ticks");

    return true;
}

// --- CPU reference and grid comparison ------------------------------------------------------

Cpu_Grid :: struct {
    width, height: s32;
    viscosity: u32;
    flags: [] u32;
    current: [] u32;
    next: [] u32;
}

Fixture_Cell :: struct {
    x, y: s32;
    kind: u32;
    water: u32;
}

create_target :: (root: *tgpu.Root, width, height: s32) -> texture: tgpu.Texture, success: bool {
    return tgpu.createTexture(root, .{
        width = width, height = height, format = .RGBA8Unorm,
        usage = .RenderAttachment | .CopySrc, label = "fluid smoke target",
    });
}

cpu_index :: (grid: *Cpu_Grid, x, y: s32) -> s64 {
    return cast(s64) y * grid.width + x;
}

cpu_in_bounds :: (grid: *Cpu_Grid, x, y: s32) -> bool {
    return x >= 0 && y >= 0 && x < grid.width && y < grid.height;
}

cpu_is_boundary :: (grid: *Cpu_Grid, x, y: s32) -> bool {
    return x == 0 || y == 0 || x == grid.width - 1 || y == grid.height - 1;
}

cpu_flags :: (grid: *Cpu_Grid, x, y: s32) -> u32 {
    if !cpu_in_bounds(grid, x, y) return 0;
    return grid.flags[cpu_index(grid, x, y)];
}

cpu_blocked :: (grid: *Cpu_Grid, x, y: s32) -> bool {
    return !cpu_in_bounds(grid, x, y) || cpu_flags(grid, x, y) == CELL_WALL;
}

cpu_drain :: (grid: *Cpu_Grid, x, y: s32) -> bool {
    return !cpu_in_bounds(grid, x, y) || cpu_flags(grid, x, y) == CELL_DRAIN ||
           cpu_is_boundary(grid, x, y);
}

cpu_can_store :: (grid: *Cpu_Grid, x, y: s32) -> bool {
    return !cpu_drain(grid, x, y) && cpu_flags(grid, x, y) != CELL_WALL;
}

cpu_level :: (grid: *Cpu_Grid, x, y: s32) -> u32 {
    if cpu_drain(grid, x, y) return 0;
    if !cpu_in_bounds(grid, x, y) return 0;
    return grid.current[cpu_index(grid, x, y)];
}

cpu_add :: (grid: *Cpu_Grid, x, y: s32, amount: u32) {
    if amount == 0 || !cpu_can_store(grid, x, y) return;
    index := cpu_index(grid, x, y);
    total := cast(u64) grid.next[index] + amount;
    grid.next[index] = cast(u32) min(total, cast(u64) FLUID_WATER_MAX);
}

cpu_sub :: (grid: *Cpu_Grid, x, y: s32, amount: u32) {
    if amount == 0 return;
    index := cpu_index(grid, x, y);
    grid.next[index] = cast(u32) max(cast(s64) grid.next[index] - amount, 0);
}

cpu_apply :: (grid: *Cpu_Grid, sx, sy, tx, ty: s32, amount: u32) {
    cpu_sub(grid, sx, sy, amount);
    if !cpu_drain(grid, tx, ty) cpu_add(grid, tx, ty, amount);
}

cpu_stable :: (upper, lower: u32) -> u32 {
    total := upper + lower;
    if total <= 255 return total;
    if total >= 510 && upper > lower return total / 2 + 12;
    return 255;
}

cpu_step :: (grid: *Cpu_Grid) {
    for y: 0..grid.height - 1 {
        for x: 0..grid.width - 1 {
            index := cpu_index(grid, x, y);
            kind := grid.flags[index];

            if kind == CELL_WALL || kind == CELL_DRAIN || cpu_is_boundary(grid, x, y) {
                grid.next[index] = 0;
                continue;
            }

            if kind == CELL_SOURCE cpu_add(grid, x, y, FLUID_SOURCE_RATE);

            remaining := grid.current[index];
            if remaining == 0 continue;

            // down
            if remaining != 0 && y != 0 {
                ty := y - 1;
                if !cpu_blocked(grid, x, ty) {
                    target_water := cpu_level(grid, x, ty);
                    stable := cpu_stable(remaining, target_water);
                    if target_water < stable {
                        flow := cast(u32) min(stable - target_water, grid.viscosity);
                        cpu_apply(grid, x, y, x, ty, flow);
                        remaining -= flow;
                    }
                }
            }

            before := remaining;
            // left
            if remaining != 0 && x != 0 && !cpu_blocked(grid, x - 1, y) {
                flow_raw := cast(s32) before - cast(s32) cpu_level(grid, x - 1, y);
                if flow_raw > 0 {
                    change := cast(u32) max(min(4, remaining), cast(s32) flow_raw / 4);
                    flow := cast(u32) min(change, grid.viscosity);
                    cpu_apply(grid, x, y, x - 1, y, flow);
                    remaining -= flow;
                }
            }
            // right
            if remaining != 0 && x < grid.width - 1 && !cpu_blocked(grid, x + 1, y) {
                flow_raw := cast(s32) before - cast(s32) cpu_level(grid, x + 1, y);
                if flow_raw > 0 {
                    change := cast(u32) max(min(4, remaining), cast(s32) flow_raw / 4);
                    flow := cast(u32) min(change, grid.viscosity);
                    cpu_apply(grid, x, y, x + 1, y, flow);
                    remaining -= flow;
                }
            }
            // up
            if remaining != 0 && y < grid.height - 1 && !cpu_blocked(grid, x, y + 1) {
                target_water := cpu_level(grid, x, y + 1);
                stable := cpu_stable(target_water, remaining);
                if stable < remaining {
                    flow := cast(u32) min(remaining - stable, grid.viscosity);
                    cpu_apply(grid, x, y, x, y + 1, flow);
                    remaining -= flow;
                }
            }
        }
    }

    // Swap the completed accumulator into the snapshot; the GPU copies the result back into the
    // accumulator, so the next step starts from the same values.
    tmp := grid.current;
    grid.current = grid.next;
    grid.next = tmp;
    for index: 0..grid.next.count - 1 grid.next[index] = grid.current[index];
}

alloc_u32_array :: (count: s64) -> [] u32 {
    data := cast(*u32) alloc(count * size_of(u32));
    return .{ count, data };
}

cpu_grid_from_cells :: (width, height: s32, viscosity: u32, cells: [] Fixture_Cell) -> grid: Cpu_Grid, success: bool {
    count := cast(s64) width * height;
    grid.width = width;
    grid.height = height;
    grid.viscosity = viscosity;
    grid.flags = alloc_u32_array(count);
    grid.current = alloc_u32_array(count);
    grid.next = alloc_u32_array(count);

    if !grid.flags.data || !grid.current.data || !grid.next.data return .{}, false;

    for *value: grid.flags value.* = 0;
    for *value: grid.current value.* = 0;
    for *value: grid.next value.* = 0;

    for cell: cells {
        if cell.x < 0 || cell.y < 0 || cell.x >= width || cell.y >= height return .{}, false;
        index := cast(s64) cell.y * width + cell.x;
        grid.flags[index] = cell.kind;
        grid.current[index] = cell.water;
        grid.next[index] = cell.water;
    }

    return grid, true;
}

free_cpu_grid :: (grid: *Cpu_Grid) {
    if grid.flags.data free(grid.flags.data);
    if grid.current.data free(grid.current.data);
    if grid.next.data free(grid.next.data);
    grid.* = .{};
}

cpu_total_water :: (grid: *Cpu_Grid) -> u64 {
    total: u64;
    for value: grid.current total += value;
    return total;
}

run_fixture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, name: string,
                width, height: s32, viscosity: u32, cells: [] Fixture_Cell,
                steps: s32) -> bool {
    cpu, cpu_ok := cpu_grid_from_cells(width, height, viscosity, cells);
    defer free_cpu_grid(*cpu);
    if !check(cpu_ok, "%: CPU grid failed", name) return false;

    fluid: Fluid;
    defer deinit(*fluid);
    if !check(init_root(*fluid, instance, device), "%: root failed", name) return false;
    if !check(init_resources(*fluid, .{ width = width, height = height,
                                       viscosity = cast(s32) viscosity }, .RGBA8Unorm),
              "%: init failed", name) return false;
    if !check(tgpu.write(*fluid.root, fluid.flags, cpu.flags), "%: flag upload failed", name) return false;
    if !check(tgpu.write(*fluid.root, fluid.current_water, cpu.current), "%: water upload failed", name) return false;
    if !check(tgpu.write(*fluid.root, fluid.next_water, cpu.current), "%: accumulator upload failed", name) return false;

    target, target_ok := create_target(*fluid.root, 64, 64);
    defer tgpu.release(*target);
    if !check(target_ok, "%: target failed", name) return false;

    initial_total := cpu_total_water(*cpu);
    #if tgpu.LEDGER_DEBUG {
        live_before := tgpu.rootLiveCount(*fluid.root);
    }

    for step: 0..steps - 1 {
        cpu_step(*cpu);
        if !check(fluid_record_frame(*fluid, target.native_view, 64, 64, true),
                  "%: step % failed", name, step) return false;

        actual_current: [..] u32;
        actual_next: [..] u32;
        defer array_free(actual_current);
        defer array_free(actual_next);
        array_resize(*actual_current, cast(s64) width * height);
        array_resize(*actual_next, cast(s64) width * height);

        if !check(tgpu.readPair(instance, *fluid.root, fluid.current_water, actual_current, 0,
                                fluid.next_water, actual_next, 0), "%: step % readback failed",
                  name, step) {
            return false;
        }

        for index: 0..cast(s64) width * height - 1 {
            if actual_current[index] != cpu.current[index] {
                check(false, "%: step % current[%] is %, CPU %", name, step, index,
                      actual_current[index], cpu.current[index]);
                return false;
            }
            if actual_next[index] != actual_current[index] {
                check(false, "%: step % copied snapshots differ at % (% / %)", name, step,
                      index, actual_current[index], actual_next[index]);
                return false;
            }
        }
    }

    final_total := cpu_total_water(*cpu);

    if name == "conservation" || name == "ring" {
        check(final_total == initial_total, "%: a closed fixture changed its total mass (% -> %)",
              name, initial_total, final_total);
    }
    if name == "drain" {
        check(final_total < initial_total, "%: the drain discarded no water", name);
    }

    #if tgpu.LEDGER_DEBUG {
        check(tgpu.rootLiveCount(*fluid.root) == live_before,
              "%: repeated frames changed the live ledger", name);
    }

    check(fluid.ticks == cast(u64) steps && fluid.copies == cast(u64) steps &&
          fluid.copied_bytes == cast(u64) steps * cast(u64) width * cast(u64) height * 4 &&
          fluid.submissions == cast(u64) steps, "%: frame counters are wrong", name);

    return true;
}

check_cpu_parity :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    // Blocked sideways flow and a solid blocker.
    blocker_cells: [3] Fixture_Cell = .[
        .{ x = 1, y = 1, water = 200 },
        .{ x = 2, y = 1, kind = CELL_WALL },
        .{ x = 0, y = 2, kind = CELL_WALL },
    ];
    if !run_fixture(instance, device, queue, "blocker", 5, 3, 1000, blocker_cells, 4) return false;

    // A drain below a wet cell, plus a non-wall boundary sink.
    drain_cells: [3] Fixture_Cell = .[
        .{ x = 2, y = 2, water = 500 },
        .{ x = 2, y = 1, kind = CELL_DRAIN },
        .{ x = 1, y = 2, water = 40 },
    ];
    if !run_fixture(instance, device, queue, "drain", 5, 4, 1000, drain_cells, 5) return false;

    // Low-mass sideways spread and an up flow with the cell below blocked.
    spread_cells: [4] Fixture_Cell = .[
        .{ x = 2, y = 2, water = 10 },
        .{ x = 3, y = 2, water = 3 },
        .{ x = 2, y = 1, kind = CELL_WALL },
        .{ x = 2, y = 3, water = 1 },
    ];
    if !run_fixture(instance, device, queue, "spread", 6, 5, 1000, spread_cells, 4) return false;

    // The high-pressure branch plus several simultaneous incoming flows.
    pressure_cells: [6] Fixture_Cell = .[
        .{ x = 2, y = 3, water = 600 },
        .{ x = 2, y = 2, water = 200 },
        .{ x = 1, y = 2, water = 300 },
        .{ x = 3, y = 2, water = 300 },
        .{ x = 0, y = 2, kind = CELL_WALL },
        .{ x = 4, y = 2, kind = CELL_WALL },
    ];
    if !run_fixture(instance, device, queue, "pressure", 5, 6, 1000, pressure_cells, 6) return false;

    // A saturated single cell absorbs another source tick without wrapping.
    saturation_cells: [2] Fixture_Cell = .[
        .{ x = 2, y = 2, kind = CELL_SOURCE, water = FLUID_WATER_MAX },
        .{ x = 2, y = 1, water = FLUID_WATER_MAX },
    ];
    if !run_fixture(instance, device, queue, "saturation", 5, 4, 1000, saturation_cells, 2) return false;

    // Asymmetric extents below one workgroup edge, with all four kinds present.
    mixed_cells: [10] Fixture_Cell = .[
        .{ x = 1, y = 1, water = 100 },
        .{ x = 2, y = 2, kind = CELL_WALL },
        .{ x = 3, y = 2, kind = CELL_DRAIN },
        .{ x = 4, y = 1, kind = CELL_SOURCE },
        .{ x = 5, y = 2, water = 50 },
        .{ x = 6, y = 3, water = 240 },
        .{ x = 2, y = 4, water = 600 },
        .{ x = 5, y = 4, kind = CELL_WALL },
        .{ x = 8, y = 1, water = 20 },
        .{ x = 8, y = 2, water = 20 },
    ];
    if !run_fixture(instance, device, queue, "mixed", 9, 5, 700, mixed_cells, 5) return false;

    // A closed wall ring: interior water is conserved.
    conservation_cells: [12] Fixture_Cell = .[
        .{ x = 1, y = 1, kind = CELL_WALL }, .{ x = 2, y = 1, kind = CELL_WALL },
        .{ x = 3, y = 1, kind = CELL_WALL }, .{ x = 4, y = 1, kind = CELL_WALL },
        .{ x = 1, y = 2, kind = CELL_WALL }, .{ x = 4, y = 2, kind = CELL_WALL },
        .{ x = 1, y = 3, kind = CELL_WALL }, .{ x = 2, y = 3, kind = CELL_WALL },
        .{ x = 3, y = 3, kind = CELL_WALL }, .{ x = 4, y = 3, kind = CELL_WALL },
        .{ x = 2, y = 2, water = 400 }, .{ x = 3, y = 2, water = 500 },
    ];
    if !run_fixture(instance, device, queue, "conservation", 6, 5, 1000, conservation_cells, 6) return false;

    // A larger closed ring also conserves its interior water.
    ring_cells: [18] Fixture_Cell = .[
        .{ x = 1, y = 1, kind = CELL_WALL }, .{ x = 2, y = 1, kind = CELL_WALL },
        .{ x = 3, y = 1, kind = CELL_WALL }, .{ x = 4, y = 1, kind = CELL_WALL },
        .{ x = 5, y = 1, kind = CELL_WALL }, .{ x = 1, y = 2, kind = CELL_WALL },
        .{ x = 5, y = 2, kind = CELL_WALL }, .{ x = 1, y = 3, kind = CELL_WALL },
        .{ x = 2, y = 3, kind = CELL_WALL }, .{ x = 3, y = 3, kind = CELL_WALL },
        .{ x = 4, y = 3, kind = CELL_WALL }, .{ x = 5, y = 3, kind = CELL_WALL },
        .{ x = 1, y = 4, kind = CELL_WALL }, .{ x = 2, y = 4, kind = CELL_WALL },
        .{ x = 3, y = 4, kind = CELL_WALL }, .{ x = 4, y = 4, kind = CELL_WALL },
        .{ x = 5, y = 4, kind = CELL_WALL }, .{ x = 2, y = 2, water = 300 },
    ];
    if !run_fixture(instance, device, queue, "ring", 7, 6, 1000, ring_cells, 6) return false;

    return true;
}

// --- Display --------------------------------------------------------------------------------

check_display :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    display_cells: [6] Fixture_Cell = .[
        .{ x = 1, y = 1, kind = CELL_WALL },
        .{ x = 2, y = 1, kind = CELL_SOURCE },
        .{ x = 3, y = 1, kind = CELL_DRAIN },
        .{ x = 1, y = 2, water = 255 },
        .{ x = 2, y = 2 },
        .{ x = 3, y = 2, water = 128 },
    ];

    fluid: Fluid;
    defer deinit(*fluid);
    if !check(init_root(*fluid, instance, device), "display root failed") return false;
    if !check(init_resources(*fluid, .{ width = 4, height = 4 }, .RGBA8Unorm),
              "display init failed") return false;

    cpu, cpu_ok := cpu_grid_from_cells(4, 4, 1000, display_cells);
    defer free_cpu_grid(*cpu);
    if !check(cpu_ok, "display CPU grid failed") return false;

    if !check(tgpu.write(*fluid.root, fluid.flags, cpu.flags), "display flags failed") return false;
    if !check(tgpu.write(*fluid.root, fluid.current_water, cpu.current), "display water failed") return false;
    if !check(tgpu.write(*fluid.root, fluid.next_water, cpu.current), "display accumulator failed") return false;

    target, target_ok := create_target(*fluid.root, 200, 120);
    defer tgpu.release(*target);
    if !check(target_ok, "display target failed") return false;

    check(fluid_record_frame(*fluid, target.native_view, 200, 120, false), "display frame failed");

    pixels := webgpu_read_texture(instance, device, queue, target.native_texture, 200, 120);
    defer array_free(pixels);

    check(pixel_is(pixels, 200, 10, 60, 255, 255, 255), "the left margin is not white");
    check(pixel_is(pixels, 200, 190, 60, 255, 255, 255), "the right margin is not white");
    check(pixel_is(pixels, 200, 85, 75, 128, 128, 128), "the wall is not gray");
    check(pixel_is(pixels, 200, 115, 75, 0, 255, 0), "the source is not green");
    check(pixel_is(pixels, 200, 145, 75, 255, 0, 0), "the drain is not red");

    wet := pixel_at(pixels, 200, 85, 45);
    expected := wet_channel(255);
    check(close_u8(wet[0], expected, 3) && close_u8(wet[1], expected, 3) &&
          wet[2] == 255 && wet[3] == 255, "the saturated wet cell is not the expected blue");

    mid := pixel_at(pixels, 200, 145, 45);
    expected_mid := wet_channel(128);
    check(close_u8(mid[0], expected_mid, 4) && close_u8(mid[1], expected_mid, 4) &&
          mid[2] == 255, "the mid-level wet cell does not follow the formula");

    check(pixel_is(pixels, 200, 115, 45, 255, 255, 255), "an empty cell is not white");

    check(fluid.ticks == 0, "a redraw advanced the simulation");
    check(fluid.copies == 0, "a redraw copied a buffer");
    check(fluid.submissions == 1, "a redraw did not submit exactly once");

    // A differently sized redraw keeps the grid contents and the resource identity.
    #if tgpu.LEDGER_DEBUG live := tgpu.rootLiveCount(*fluid.root);
    check(fluid_record_frame(*fluid, target.native_view, 120, 160, false), "resized redraw failed");

    current_after: [16] u32;
    next_after: [16] u32;
    if check(tgpu.readPair(instance, *fluid.root, fluid.current_water, current_after, 0,
                           fluid.next_water, next_after, 0), "redraw readback failed") {
        for index: 0..15 {
            check(current_after[index] == cpu.current[index],
                  "a resized redraw changed cell % water", index);
            check(next_after[index] == cpu.current[index],
                  "a resized redraw changed cell % accumulator", index);
        }
    }
    check(fluid.ticks == 0 && fluid.copies == 0 && fluid.submissions == 2,
          "a resized redraw advanced the simulation");
    #if tgpu.LEDGER_DEBUG check(tgpu.rootLiveCount(*fluid.root) == live,
                                "a resized redraw changed the live ledger");

    // A rejected format candidate must leave the live pair untouched and drawable.
    previous_pipeline := fluid.display_pipeline.pipeline;
    previous_format := fluid.format;
    submissions := fluid.submissions;

    check(!fluid_rebuild_format(*fluid, .Depth24Plus),
          "an invalid display format was accepted");
    check(fluid.format == previous_format && fluid.display_pipeline.pipeline == previous_pipeline,
          "a rejected format replacement published a candidate");
    check(fluid_record_frame(*fluid, target.native_view, 200, 120, false),
          "the previous display pipeline stopped drawing");
    check(fluid.submissions == submissions + 1, "the retry frame did not submit once");

    check(fluid_rebuild_format(*fluid, .RGBA8Unorm), "a valid format replacement failed");
    check(fluid.format == .RGBA8Unorm, "a valid format replacement was not published");
    check(fluid_record_frame(*fluid, target.native_view, 200, 120, false),
          "the replaced display pipeline does not draw");
    check(fluid.ticks == 0 && fluid.copies == 0, "a rebuild advanced the simulation");

    return true;
}

wet_channel :: (level: u32) -> s32 {
    normalized := min(cast(float) level / 255.0, 1.0);
    w := 1.0 / (1.0 + exp(-(normalized - 0.2) * 10.0));
    return cast(s32) (min(255.0, max(0.0, (1.0 - w) * 255.0)) + 0.5);
}

pixel_at :: (pixels: [] u8, width, x, y: s32) -> *u8 {
    return pixels.data + (y * width + x) * 4;
}

pixel_is :: (pixels: [] u8, width, x, y: s32, r, g, b: s32) -> bool {
    pixel := pixel_at(pixels, width, x, y);
    return close_u8(pixel[0], r, 3) && close_u8(pixel[1], g, 3) && close_u8(pixel[2], b, 3) &&
           pixel[3] == 255;
}

close_u8 :: (actual: u8, expected: s32, tolerance: s32) -> bool {
    return abs(cast(s32) actual - expected) <= tolerance;
}
