// Numeric GPU/CPU fixtures and repeated-action checks for the compute-pipeline smoke test.

#import "Basic";
#import "Extensions/WebGPU";

smoke_compute_case :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                       rows, inner, cols: s32, seed: s32, checks: *s64, failures: *s64) -> bool {
    wgpuDevicePushErrorScope(device, .Validation);

    job, created := create_compute_job(root, device, rows, inner, cols);

    #if tgpu.LEDGER_DEBUG {
        stable_count := tgpu.rootLiveCount(root);
    }

    first: [..] s32;
    second: [..] s32;
    actual_a: [..] s32;
    actual_b: [..] s32;
    actual_c: [..] s32;
    array_resize(*first, job.capacity);
    array_resize(*second, job.capacity);
    array_resize(*actual_a, job.capacity);
    array_resize(*actual_b, job.capacity);
    array_resize(*actual_c, job.capacity);
    defer array_free(first);
    defer array_free(second);
    defer array_free(actual_a);
    defer array_free(actual_b);
    defer array_free(actual_c);

    fixture_ok := created && smoke_seed_compute_result(root, *job) &&
                  compute_fixture_matrix(first, rows, inner, cols, seed) &&
                  compute_fixture_matrix(second, rows, inner, cols, seed, true);
    dispatched := fixture_ok && compute_run_multiply(root, *job, first, second);
    counter: [1] u32;
    read_ok := dispatched && compute_read_matrix(instance, root, *job.first, actual_a) &&
               compute_read_matrix(instance, root, *job.second, actual_b) &&
               compute_read_matrix(instance, root, *job.result, actual_c) &&
               compute_read_counter(instance, root, *job, counter);

    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, created && error_type == .NoError,
          "% x % by % x %: job creation failed: % %", rows, inner, inner, cols, error_type, message);
    check(checks, failures, fixture_ok && dispatched, "% x % by % x %: upload or dispatch failed",
          rows, inner, inner, cols);
    check(checks, failures, read_ok, "% x % by % x %: readback failed", rows, inner, inner, cols);

    if !created || !fixture_ok || !dispatched || !read_ok || error_type != .NoError return false;

    expected, verified := compute_cpu_multiply(first, second, rows, inner, cols);
    defer array_free(expected);
    active := rows * cols;
    mismatches: s64;

    if verified {
        for index: 0..active - 1 {
            if actual_c[index] != expected[index] mismatches += 1;
        }
    }

    check(checks, failures, verified && mismatches == 0,
          "% x % by % x %: % of % active outputs differ from the CPU",
          rows, inner, inner, cols, mismatches, active);
    check(checks, failures, counter[0] == 1, "% x % by % x %: counter is %, expected 1",
          rows, inner, inner, cols, counter[0]);

    smoke_compute_tail(actual_a, rows * inner, "A", checks, failures);
    smoke_compute_tail(actual_b, inner * cols, "B", checks, failures);
    smoke_compute_tail(actual_c, active, "C", checks, failures);

    if rows == 6 && inner == 8 && cols == 5 && seed == 1 {
        expected_first: [5] s32 = .[0, 17, 0, -34, 17];
        expected_last: [5] s32 = .[-46, -34, 63, -27, -32];
        first_ok := true;
        last_ok := true;

        for index: 0..4 {
            if actual_c[index] != expected_first[index] first_ok = false;
            if actual_c[25 + index] != expected_last[index] last_ok = false;
        }

        check(checks, failures, first_ok && last_ok, "the default fixture's first/last row anchors changed");
    }

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == stable_count,
              "dispatch/readback changed the persistent ledger count");
    }

    return verified && mismatches == 0;
}

smoke_compute_tail :: (values: [] s32, active: s32, label: string,
                       checks: *s64, failures: *s64) {
    bad: s64;
    for index: active..values.count - 1 {
        if values[index] != COMPUTE_SENTINEL bad += 1;
    }
    check(checks, failures, bad == 0, "%: % unused tail elements lost the sentinel", label, bad);
}

// Sentinel initialization is a smoke concern: normal CLI multiplies overwrite A/B and never inspect C's tail.
smoke_seed_compute_result :: (root: *tgpu.Root, job: *Compute_Job) -> bool {
    sentinels: [..] s32;
    array_resize(*sentinels, job.capacity);
    defer array_free(sentinels);
    for *sentinels it.* = COMPUTE_SENTINEL;
    return tgpu.write(root, job.result, sentinels);
}

smoke_compute_negative_case :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                                checks: *s64, failures: *s64) -> bool {
    wgpuDevicePushErrorScope(device, .Validation);
    job, created := create_compute_job(root, device, 1, 1, 1);
    first: [1] s32 = .[-7];
    second: [1] s32 = .[3];
    result: [1] s32;
    counter: [1] u32;
    dispatched := created && compute_run_multiply(root, *job, first, second);
    read_ok := dispatched && compute_read_results(instance, root, *job, result, counter);
    error_type, message := webgpu_pop_error_scope(instance, device);

    check(checks, failures, created && error_type == .NoError,
          "1 x 1 negative case creation failed: % %", error_type, message);
    check(checks, failures, read_ok && result[0] == -21 && counter[0] == 1,
          "1 x 1 negative case produced % with counter %", result[0], counter[0]);
    return read_ok && result[0] == -21 && counter[0] == 1;
}

smoke_compute_repeated :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                           checks: *s64, failures: *s64) -> bool {
    wgpuDevicePushErrorScope(device, .Validation);

    #if tgpu.LEDGER_DEBUG {
        before_job := tgpu.rootLiveCount(root);
    }

    job, created := create_compute_job(root, device, 6, 8, 5);

    #if tgpu.LEDGER_DEBUG {
        stable_count := tgpu.rootLiveCount(root);
    }

    first: [..] s32;
    second: [..] s32;
    seed_one: [..] s32;
    seed_two: [..] s32;
    after_increment: [..] s32;
    array_resize(*first, job.capacity);
    array_resize(*second, job.capacity);
    array_resize(*seed_one, job.capacity);
    array_resize(*seed_two, job.capacity);
    array_resize(*after_increment, job.capacity);
    defer array_free(first);
    defer array_free(second);
    defer array_free(seed_one);
    defer array_free(seed_two);
    defer array_free(after_increment);
    counter: [1] u32;

    compute_fixture_matrix(first, 6, 8, 5, 1);
    compute_fixture_matrix(second, 6, 8, 5, 1, true);
    seeded := created && smoke_seed_compute_result(root, *job);
    run_one := seeded && compute_run_multiply(root, *job, first, second) &&
               compute_read_matrix(instance, root, *job.result, seed_one) &&
               compute_read_counter(instance, root, *job, counter);

    compute_fixture_matrix(first, 6, 8, 5, 2);
    compute_fixture_matrix(second, 6, 8, 5, 2, true);
    run_two := run_one && compute_run_multiply(root, *job, first, second) &&
               compute_read_matrix(instance, root, *job.result, seed_two) &&
               compute_read_counter(instance, root, *job, counter);

    compute_fixture_matrix(first, 6, 8, 5, 3);
    compute_fixture_matrix(second, 6, 8, 5, 3, true);
    inputs_written := run_two && compute_write_inputs(root, *job, first, second);
    increment_ok := inputs_written && compute_run_increment(root, *job) &&
                    compute_read_matrix(instance, root, *job.result, after_increment) &&
                    compute_read_counter(instance, root, *job, counter);

    error_type, message := webgpu_pop_error_scope(instance, device);
    check(checks, failures, created && run_one && run_two && increment_ok && error_type == .NoError,
          "repeated multiply/increment actions failed: % %", error_type, message);

    differences: s64;
    if seed_one.count == 48 && seed_two.count == 48 {
        for index: 0..29 {
            if seed_one[index] != seed_two[index] differences += 1;
        }
    }

    check(checks, failures, differences == 30, "rewritten inputs changed only % of 30 default outputs", differences);
    check(checks, failures, counter[0] == 3, "repeated actions ended at counter %, expected 3", counter[0]);
    check(checks, failures, compute_arrays_equal(after_increment, seed_two),
          "increment-only changed the matrix result");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == stable_count &&
                                  stable_count == before_job + 11,
              "the default scene added % persistent records, expected 11 and stable across actions",
              stable_count - before_job);
    }

    return differences == 30 && counter[0] == 3 && compute_arrays_equal(after_increment, seed_two);
}
