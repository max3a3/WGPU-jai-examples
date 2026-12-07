// Headless tiled matrix multiplication plus a GPU increment counter.
// Build with: jaic -import_dir modules examples/compute-pipeline/main.jai -exe compute_pipeline
#import "Basic";
#import "Extensions/WebGPU";
#load "compute_pipeline.jai";

COMPUTE_USAGE :: "usage: compute_pipeline [--runs N] [--verify-every N] [--increment-only]\n";

main :: () {
    runs: s64 = 1;
    verify_every: s64 = 1;
    increment_only := false;
    args := get_command_line_arguments();
    defer free(args.data);
    index := 1;

    while index < args.count {
        arg := args[index];

        if arg == "--runs" && index + 1 < args.count {
            parsed, ok, remainder := string_to_int(args[index + 1], 10, s64);
            if !ok || remainder.count != 0 || parsed <= 0 || parsed > 0xFFFF_FFFF {
                print(COMPUTE_USAGE);
                exit(2);
            }
            runs = parsed;
            index += 2;
        } else if arg == "--verify-every" && index + 1 < args.count {
            parsed, ok, remainder := string_to_int(args[index + 1], 10, s64);
            if !ok || remainder.count != 0 || parsed <= 0 || parsed > 0xFFFF_FFFF {
                print(COMPUTE_USAGE);
                exit(2);
            }
            verify_every = parsed;
            index += 2;
        } else if arg == "--increment-only" {
            increment_only = true;
            index += 1;
        } else {
            print(COMPUTE_USAGE);
            exit(2);
        }
    }

    if !run_cli(runs, increment_only, verify_every) exit(1);
}

run_cli :: (runs: s64, increment_only: bool, verify_every: s64) -> bool {
    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("compute pipeline: could not create a WebGPU instance");
        return false;
    }
    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);
    if !adapter {
        log_error("compute pipeline: no GPU adapter");
        return false;
    }
    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);
    if !device {
        log_error("compute pipeline: could not create a WebGPU device");
        return false;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    wgpuDevicePushErrorScope(device, .Validation);
    job, job_ok := create_compute_job(*root, device, COMPUTE_ROWS, COMPUTE_INNER, COMPUTE_COLS);
    error_type, message := webgpu_pop_error_scope(instance, device);

    if !job_ok || error_type != .NoError {
        log_error("compute pipeline: job creation failed: % %", error_type, message);
        return false;
    }

    mode := "multiply";
    if increment_only mode = "increment-only";

    print("compute pipeline: % x % by % x %, capacity %, runs %, verify every %, mode %\n",
          job.rows, job.inner, job.inner, job.cols, job.capacity, runs, verify_every, mode);

    first: [..] s32;
    second: [..] s32;
    result: [..] s32;
    expected: [..] s32;
    array_resize(*first, job.capacity);
    array_resize(*second, job.capacity);
    array_resize(*result, cast(s64) job.rows * job.cols);
    if !increment_only array_resize(*expected, cast(s64) job.rows * job.cols);
    defer array_free(first);
    defer array_free(second);
    defer array_free(result);
    defer array_free(expected);
    counter: [1] u32;

    for run: 0..runs - 1 {
        action := run + 1;
        verify := action % verify_every == 0 || action == runs;

        if increment_only {
            if !compute_run_increment(*root, *job) return false;
            if !verify {
                print("compute pipeline: run % increment dispatched, verification deferred\n", action);
                continue;
            }
            if !compute_read_counter(instance, *root, *job, counter) return false;
            expected_counter := cast(u32) action;
            if counter[0] != expected_counter {
                log_error("compute pipeline: run % increment produced counter %, expected %",
                          action, counter[0], expected_counter);
                return false;
            }
            print("compute pipeline: run % increment, counter %\n", action, counter[0]);
            continue;
        }

        seed := cast(s32) (run % 1000 + 1);
        if !compute_fixture_matrix(first, job.rows, job.inner, job.cols, seed) ||
           !compute_fixture_matrix(second, job.rows, job.inner, job.cols, seed, true) return false;

        if !compute_run_multiply(*root, *job, first, second) return false;
        if !verify {
            print("compute pipeline: run % multiply dispatched, verification deferred\n", action);
            continue;
        }
        if !compute_read_results(instance, *root, *job, result, counter) return false;

        expected_counter := cast(u32) action;
        if counter[0] != expected_counter {
            log_error("compute pipeline: run % multiply produced counter %, expected %",
                      action, counter[0], expected_counter);
            return false;
        }

        if !compute_cpu_multiply_into(first, second, job.rows, job.inner, job.cols, expected) {
            log_error("compute pipeline: run % CPU overflowed", action);
            return false;
        }

        if !compute_arrays_equal(result, expected) {
            log_error("compute pipeline: run % matrix result does not match the CPU", action);
            return false;
        }

        print("compute pipeline: run % matches CPU, counter %\n", action, counter[0]);
    }

    return true;
}
