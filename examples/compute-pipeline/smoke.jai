// Headless compute-pipeline smoke: CPU/GPU matrix checks, counter actions, API rejection and leaks.

#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Extensions/WebGPU";
#load "compute_pipeline.jai";
#load "smoke_checks.jai";
#load "smoke_rejections.jai";

main :: () {
    result := smoke_main();
    report := make_leak_report();
    count, bytes: s64;

    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }

    if count != 0 {
        log_leak_report(report);
        if result == 0 result = 1;
    }

    print("compute pipeline smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);

    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    if !run_smoke() return 1;
    return 0;
}

run_smoke :: () -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("compute smoke: could not create a WebGPU instance");
        return false;
    }
    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);
    if !adapter {
        log_error("compute smoke: no GPU adapter");
        return false;
    }
    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);
    if !device {
        log_error("compute smoke: could not create a WebGPU device");
        return false;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    if !smoke_compute_case(instance, device, *root, 6, 8, 5, 1, *checks, *failures) return false;
    if !smoke_compute_negative_case(instance, device, *root, *checks, *failures) return false;
    if !smoke_compute_case(instance, device, *root, 17, 19, 21, 3, *checks, *failures) return false;
    if !smoke_compute_repeated(instance, device, *root, *checks, *failures) return false;
    if !smoke_compute_api_rejections(instance, device, *root, *checks, *failures) return false;

    print("compute pipeline smoke: % checks, % failed\n", checks, failures);
    return failures == 0;
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;
    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
