// Shared headless matrix-multiply job: scalar buffers, named groups, pipelines, dispatch and readback.

#import "Basic";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";
#load "oracle.jai";
#load "shaders.jai";

COMPUTE_ROWS :: 6;
COMPUTE_INNER :: 8;
COMPUTE_COLS :: 5;
COMPUTE_SEED :: 1;

Matrix_Dimensions :: struct {
    rows: u32;
    inner: u32;
    cols: u32;
    pad0: u32;
}

matrix_dimensions_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("ComputeDimensions", 16, .[
        tgpu.uniformU32("rows", 0),
        tgpu.uniformU32("inner", 4),
        tgpu.uniformU32("cols", 8),
        tgpu.uniformU32("pad0", 12),
    ]);
}

Compute_Job :: struct {
    rows: s32;
    inner: s32;
    cols: s32;
    capacity: s64;
    first: tgpu.Scalar_Storage(s32);
    second: tgpu.Scalar_Storage(s32);
    result: tgpu.Scalar_Storage(s32);
    counter: tgpu.Scalar_Storage(u32);
    dimensions: tgpu.Typed_Uniform(Matrix_Dimensions);
    matrix_layout: tgpu.Shared_Bind_Group_Layout;
    counter_layout: tgpu.Shared_Bind_Group_Layout;
    matrix_group: tgpu.BindGroup;
    counter_group: tgpu.BindGroup;
    multiply_pipeline: tgpu.Compute_Pipeline;
    increment_pipeline: tgpu.Compute_Pipeline;
    multiply_dispatch: tgpu.Compute_Dispatch;
    increment_dispatch: tgpu.Compute_Dispatch;
}

compute_workgroups_supported :: (device: WGPUDevice, rows, cols: s32) -> bool {
    limits: WGPULimits;

    if wgpuDeviceGetLimits(device, *limits) != .Success {
        log_error("compute pipeline: could not query device limits");
        return false;
    }

    if COMPUTE_TILE_SIZE > limits.maxComputeWorkgroupSizeX ||
       COMPUTE_TILE_SIZE > limits.maxComputeWorkgroupSizeY ||
       COMPUTE_TILE_SIZE * COMPUTE_TILE_SIZE > limits.maxComputeInvocationsPerWorkgroup ||
       2 * COMPUTE_TILE_SIZE * COMPUTE_TILE_SIZE * 4 > limits.maxComputeWorkgroupStorageSize {
        log_error("compute pipeline: the device cannot run a 16 x 16 workgroup with two i32 tiles");
        return false;
    }

    if limits.maxBindingsPerBindGroup < 4 || limits.maxStorageBuffersPerShaderStage < 3 {
        log_error("compute pipeline: the device cannot bind the four matrix resources and three storage buffers");
        return false;
    }

    workgroups_x := (cast(u64) rows + COMPUTE_TILE_SIZE - 1) / COMPUTE_TILE_SIZE;
    workgroups_y := (cast(u64) cols + COMPUTE_TILE_SIZE - 1) / COMPUTE_TILE_SIZE;

    if workgroups_x > limits.maxComputeWorkgroupsPerDimension ||
       workgroups_y > limits.maxComputeWorkgroupsPerDimension {
        log_error("compute pipeline: % x % matrix dispatch exceeds the device workgroup limit", rows, cols);
        return false;
    }

    return true;
}

create_compute_job :: (root: *tgpu.Root, device: WGPUDevice, rows, inner, cols: s32) -> job: Compute_Job, success: bool {
    if !compute_dimensions_valid(rows, inner, cols) {
        log_error("compute pipeline: invalid dimensions % x % by % x %", rows, inner, inner, cols);
        return .{}, false;
    }

    if !compute_workgroups_supported(device, rows, cols) return .{}, false;

    job.rows = rows;
    job.inner = inner;
    job.cols = cols;
    job.capacity = compute_matrix_capacity(rows, inner, cols);

    job.first, success = tgpu.createScalarStorage(root, s32, job.capacity);
    if !success return .{}, false;
    job.second, success = tgpu.createScalarStorage(root, s32, job.capacity);
    if !success return .{}, false;
    job.result, success = tgpu.createScalarStorage(root, s32, job.capacity);
    if !success return .{}, false;
    job.counter, success = tgpu.createScalarStorage(root, u32, 1);
    if !success return .{}, false;

    dimensions := Matrix_Dimensions.{
        rows = cast(u32) rows,
        inner = cast(u32) inner,
        cols = cast(u32) cols,
    };

    job.dimensions, success = tgpu.createUniform(root, Matrix_Dimensions, dimensions,
                                                 matrix_dimensions_record());
    if !success return .{}, false;

    matrix_bindings: [4] tgpu.Uniform_Binding = .[
        tgpu.storageBufferBinding("first_matrix", s32, job.capacity, .READ_ONLY),
        tgpu.storageBufferBinding("second_matrix", s32, job.capacity, .READ_ONLY),
        tgpu.storageBufferBinding("result_matrix", s32, job.capacity, .READ_WRITE),
        tgpu.uniformBinding("dimensions", Matrix_Dimensions, matrix_dimensions_record(), .Compute),
    ];

    job.matrix_layout, success = tgpu.bindGroupLayout(root, matrix_bindings);
    if !success return .{}, false;

    counter_bindings: [1] tgpu.Uniform_Binding = .[
        tgpu.storageBufferBinding("counter", u32, 1, .READ_WRITE),
    ];

    job.counter_layout, success = tgpu.bindGroupLayout(root, counter_bindings);
    if !success return .{}, false;

    matrix_entries: [4] tgpu.Named_Entry = .[
        tgpu.namedStorageEntry("first_matrix", job.first),
        tgpu.namedStorageEntry("second_matrix", job.second),
        tgpu.namedStorageEntry("result_matrix", job.result),
        tgpu.namedEntry("dimensions", job.dimensions),
    ];

    job.matrix_group, success = tgpu.createBindGroup(root, job.matrix_layout, matrix_entries);
    if !success return .{}, false;

    counter_entries: [1] tgpu.Named_Entry = .[tgpu.namedStorageEntry("counter", job.counter)];
    job.counter_group, success = tgpu.createBindGroup(root, job.counter_layout, counter_entries);
    if !success return .{}, false;

    job.multiply_pipeline, success = tgpu.createComputePipeline(root, MATRIX_COMPUTE_WGSL,
                                                                *job.matrix_layout);
    if !success return .{}, false;

    job.increment_pipeline, success = tgpu.createComputePipeline(root, INCREMENT_COMPUTE_WGSL,
                                                                 *job.counter_layout);
    if !success return .{}, false;

    workgroups_x := cast(u32) ((cast(u64) rows + COMPUTE_TILE_SIZE - 1) / COMPUTE_TILE_SIZE);
    workgroups_y := cast(u32) ((cast(u64) cols + COMPUTE_TILE_SIZE - 1) / COMPUTE_TILE_SIZE);

    job.multiply_dispatch, success = tgpu.prepareComputeDispatch(job.multiply_pipeline, job.matrix_group,
                                                                 workgroups_x, workgroups_y);
    if !success return .{}, false;

    job.increment_dispatch, success = tgpu.prepareComputeDispatch(job.increment_pipeline, job.counter_group, 1);
    if !success return .{}, false;

    return job, true;
}

compute_write_inputs :: (root: *tgpu.Root, job: *Compute_Job, first, second: [] s32) -> bool {
    if first.count != job.capacity || second.count != job.capacity {
        log_error("compute pipeline: inputs must fill the % element capacity", job.capacity);
        return false;
    }

    return tgpu.write(root, job.first, first) && tgpu.write(root, job.second, second);
}

compute_run_multiply :: (root: *tgpu.Root, job: *Compute_Job, first, second: [] s32) -> bool {
    if !compute_write_inputs(root, job, first, second) return false;
    return tgpu.dispatchMany(.[job.multiply_dispatch, job.increment_dispatch]);
}

compute_run_increment :: (root: *tgpu.Root, job: *Compute_Job) -> bool {
    return tgpu.dispatchMany(.[job.increment_dispatch]);
}

compute_read_results :: (instance: WGPUInstance, root: *tgpu.Root, job: *Compute_Job,
                         result: [] s32, counter: [] u32) -> bool {
    if result.count != cast(s64) job.rows * job.cols || counter.count != 1 {
        log_error("compute pipeline: readback destinations have the wrong size");
        return false;
    }

    return tgpu.readPair(instance, root, job.result, result, 0, job.counter, counter, 0);
}

compute_read_matrix :: (instance: WGPUInstance, root: *tgpu.Root,
                        storage: *tgpu.Scalar_Storage(s32), destination: [] s32) -> bool {
    return tgpu.read(instance, root, storage, destination);
}

compute_read_counter :: (instance: WGPUInstance, root: *tgpu.Root,
                         job: *Compute_Job, destination: [] u32) -> bool {
    return tgpu.read(instance, root, job.counter, destination);
}
