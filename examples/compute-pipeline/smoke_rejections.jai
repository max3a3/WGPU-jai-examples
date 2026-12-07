// Intentional scalar-storage, binding, alias, layout and lifetime rejection fixtures.

#import "Basic";
#import "Extensions/WebGPU";

smoke_compute_api_rejections :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                                 checks: *s64, failures: *s64) -> bool {
    print("compute smoke: the next errors are expected validation rejections\n");

    _, unsupported := tgpu.createScalarStorage(root, float32, 1);
    _, zero_count := tgpu.createScalarStorage(root, s32, 0);
    _, too_many := tgpu.createScalarStorage(root, s32, 0x1_0000_0000);
    check(checks, failures, !unsupported && !zero_count && !too_many,
          "invalid scalar element types or counts were accepted");

    values: [4] s32 = .[1, -2, 3, -4];
    storage, storage_ok := tgpu.createScalarStorage(root, s32, 4);
    check(checks, failures, storage_ok, "could not create scalar rejection storage");
    if !storage_ok return false;

    check(checks, failures, tgpu.write(root, storage, values), "a full scalar write failed");
    short: [] s32 = values;
    short.count -= 1;
    check(checks, failures, !tgpu.write(root, storage, short), "a short scalar write was accepted");

    destination: [4] s32;
    check(checks, failures, tgpu.read(instance, root, storage, destination) &&
                              compute_arrays_equal(destination, values),
          "valid scalar readback did not return the uploaded values");
    subrange: [2] s32;
    check(checks, failures, tgpu.read(instance, root, storage, subrange, 1) &&
                              subrange[0] == values[1] && subrange[1] == values[2],
          "a valid scalar subrange read returned the wrong elements");

    pair_counter, pair_counter_ok := tgpu.createScalarStorage(root, u32, 1);
    check(checks, failures, pair_counter_ok, "could not create paired-read counter storage");
    if pair_counter_ok {
        pair_value: [1] u32 = .[77];
        check(checks, failures, tgpu.write(root, pair_counter, pair_value), "paired counter upload failed");
        paired_values: [2] s32 = .[111, 222];
        paired_counter: [1] u32 = .[333];
        check(checks, failures, tgpu.readPair(instance, root, storage, paired_values, 1,
                                               pair_counter, paired_counter, 0) &&
                                  paired_values[0] == -2 && paired_values[1] == 3 &&
                                  paired_counter[0] == 77,
              "paired scalar read returned the wrong ranges");
        paired_values = .[111, 222];
        paired_counter = .[333];
        check(checks, failures, !tgpu.readPair(instance, root, storage, paired_values, 0,
                                                pair_counter, paired_counter, 2) &&
                                  paired_values[0] == 111 && paired_values[1] == 222 &&
                                  paired_counter[0] == 333,
              "invalid paired read changed a destination or was accepted");
        tgpu.release(*pair_counter);
    }

    check(checks, failures, !tgpu.read(instance, root, storage, destination, -1),
          "a negative read offset was accepted");
    check(checks, failures, !tgpu.read(instance, root, storage, destination, 5),
          "an out-of-range read offset was accepted");
    check(checks, failures, !tgpu.read(instance, root, storage, .[]),
          "an empty read destination was accepted");
    oversized: [5] s32;
    check(checks, failures, !tgpu.read(instance, root, storage, oversized),
          "an oversized read destination was accepted");

    other_root, other_ok := tgpu.initFromDevice(device);
    if !other_ok return false;
    defer tgpu.destroy(*other_root);
    check(checks, failures, !tgpu.write(*other_root, storage, values) &&
                              !tgpu.read(instance, *other_root, storage, destination),
          "foreign-root scalar write/readback was accepted");

    raw_values: [4] s32 = .[5, 6, 7, 8];
    raw, raw_ok := tgpu.createBuffer(root, tgpu.Schema.{ stride = 4, align = 4 }, raw_values, .CopyDst);
    check(checks, failures, raw_ok, "could not create the forged scalar buffer");
    if raw_ok {
        raw.scalar_type = type_info(s32);
        raw.scalar_count = 4;
        forged := tgpu.Scalar_Storage(s32).{ buffer = raw, count = 4 };

        layout, layout_ok := tgpu.bindGroupLayout(root, .[
            tgpu.storageBufferBinding("data", s32, 4, .READ_ONLY),
        ]);
        check(checks, failures, layout_ok, "could not create the scalar binding layout");
        if layout_ok {
            group, group_ok := tgpu.createBindGroup(root, layout, .[tgpu.namedStorageEntry("data", forged)]);
            check(checks, failures, !group_ok, "a buffer without Storage usage was bound as storage");
            if group_ok tgpu.release(*group);
            tgpu.release(*layout);
        }
    }

    no_copy_source, no_copy_ok := tgpu.createBuffer(root, tgpu.Schema.{ stride = 4, align = 4 },
                                                     raw_values, .Storage | .CopyDst);
    if no_copy_ok {
        no_copy_source.scalar_type = type_info(s32);
        no_copy_source.scalar_count = 4;
        forged := tgpu.Scalar_Storage(s32).{ buffer = no_copy_source, count = 4 };
        check(checks, failures, !tgpu.read(instance, root, forged, destination),
              "readback without CopySrc usage was accepted");
    }

    wrong_element, element_ok := tgpu.createScalarStorage(root, u32, 4);
    wrong_count, count_ok := tgpu.createScalarStorage(root, s32, 3);
    check(checks, failures, element_ok && count_ok, "could not create wrong-type/count fixtures");
    if element_ok && count_ok {
        layout, layout_ok := tgpu.bindGroupLayout(root, .[
            tgpu.storageBufferBinding("data", s32, 4, .READ_ONLY),
        ]);
        if layout_ok {
            wrong_group, group_ok := tgpu.createBindGroup(root, layout, .[
                tgpu.namedStorageEntry("data", wrong_element),
            ]);
            check(checks, failures, !group_ok, "a wrong scalar element type was bound");
            if group_ok tgpu.release(*wrong_group);

            wrong_group, group_ok = tgpu.createBindGroup(root, layout, .[
                tgpu.namedStorageEntry("data", wrong_count),
            ]);
            check(checks, failures, !group_ok, "a wrong scalar capacity was bound");
            if group_ok tgpu.release(*wrong_group);
            tgpu.release(*layout);
        }

        tgpu.release(*wrong_element);
        tgpu.release(*wrong_count);
    }

    _, fragment_write_ok := tgpu.bindGroupLayout(root, .[
        tgpu.storageBufferBinding("data", s32, 4, .READ_WRITE, .Fragment),
    ]);
    _, invalid_access_ok := tgpu.bindGroupLayout(root, .[
        tgpu.storageBufferBinding("data", s32, 4, cast(tgpu.Storage_Buffer_Access) 99),
    ]);
    check(checks, failures, !fragment_write_ok && !invalid_access_ok,
          "invalid storage access or visibility was accepted");

    wgpuDevicePushErrorScope(device, .Validation);
    job, job_ok := create_compute_job(root, device, 6, 8, 5);

    alias_entries: [4] tgpu.Named_Entry = .[
        tgpu.namedStorageEntry("first_matrix", job.first),
        tgpu.namedStorageEntry("second_matrix", job.second),
        tgpu.namedStorageEntry("result_matrix", job.first),
        tgpu.namedEntry("dimensions", job.dimensions),
    ];
    alias_group: tgpu.BindGroup;
    alias_group_ok := false;
    if job_ok alias_group, alias_group_ok = tgpu.createBindGroup(root, job.matrix_layout, alias_entries);
    _, alias_dispatch_ok := tgpu.prepareComputeDispatch(job.multiply_pipeline, alias_group, 1, 1);
    check(checks, failures, alias_group_ok && !alias_dispatch_ok,
          "writable result aliasing a read-only input was accepted");
    if alias_group_ok tgpu.release(*alias_group);

    shared_read_entries: [4] tgpu.Named_Entry = .[
        tgpu.namedStorageEntry("first_matrix", job.first),
        tgpu.namedStorageEntry("second_matrix", job.first),
        tgpu.namedStorageEntry("result_matrix", job.result),
        tgpu.namedEntry("dimensions", job.dimensions),
    ];
    shared_read_group: tgpu.BindGroup;
    shared_read_ok := false;
    if job_ok shared_read_group, shared_read_ok = tgpu.createBindGroup(root, job.matrix_layout, shared_read_entries);
    _, shared_read_dispatch_ok := tgpu.prepareComputeDispatch(job.multiply_pipeline, shared_read_group, 1, 1);
    check(checks, failures, shared_read_ok && shared_read_dispatch_ok,
          "two independent read-only slots sharing one buffer were rejected");
    if shared_read_ok tgpu.release(*shared_read_group);

    _, incompatible_ok := tgpu.prepareComputeDispatch(job.increment_pipeline, job.matrix_group, 1);
    check(checks, failures, !incompatible_ok, "a group with another layout was dispatched");

    limits: WGPULimits;
    if wgpuDeviceGetLimits(device, *limits) == .Success {
        _, over_limit_ok := tgpu.prepareComputeDispatch(job.multiply_pipeline, job.matrix_group,
                                                        limits.maxComputeWorkgroupsPerDimension + 1, 1);
        check(checks, failures, !over_limit_ok, "an over-limit workgroup count was accepted");
    }

    released_first := job.first;
    tgpu.release(*released_first);
    _, released_buffer_ok := tgpu.prepareComputeDispatch(job.multiply_pipeline, job.matrix_group, 1, 1);
    check(checks, failures, !released_buffer_ok, "a group with a released input buffer was dispatched");

    released_pipeline := job.increment_pipeline;
    tgpu.release(*released_pipeline);
    _, released_pipeline_ok := tgpu.prepareComputeDispatch(released_pipeline, job.counter_group, 1);
    check(checks, failures, !released_pipeline_ok, "a released pipeline was dispatched");

    released_storage := storage;
    tgpu.release(*released_storage);
    check(checks, failures, !tgpu.write(root, released_storage, values) &&
                              !tgpu.read(instance, root, released_storage, destination),
          "write/readback through a released scalar handle was accepted");

    error_type, message := webgpu_pop_error_scope(instance, device);
    check(checks, failures, job_ok && error_type == .NoError,
          "rejection scene creation reported a native error: % %", error_type, message);

    return true;
}
