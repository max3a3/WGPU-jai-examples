// Headless Game of Life smoke: exact packed parity, painting/display/input behavior, rejections and leaks.
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Extensions/WebGPU";
#load "game_of_life.jai";
#load "oracle.jai";
#load "smoke_support.jai";
#load "smoke_checks.jai";
#load "smoke_rejections.jai";

main :: () {
    result := gol_smoke_main();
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
    print("game-of-life smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if result != 0 exit(result);
}

gol_smoke_main :: () -> s32 {
    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("game-of-life smoke: could not create a WebGPU instance");
        return 1;
    }
    defer wgpuInstanceRelease(instance);
    adapter := webgpu_request_adapter(instance);
    if !adapter {
        log_error("game-of-life smoke: no GPU adapter");
        return 1;
    }
    defer wgpuAdapterRelease(adapter);
    device := webgpu_request_device(instance, adapter);
    if !device {
        log_error("game-of-life smoke: could not create a WebGPU device");
        return 1;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return 1;
    defer tgpu.destroy(*root);

    scene, scene_ok := create_game_of_life_scene(*root, .RGBA8Unorm, 96, seed = 1,
                                                  fixture = true, initialize = false);
    if !scene_ok {
        log_error("game-of-life smoke: could not create the fixture scene");
        return 1;
    }

    checks, failures: s64;
    if !gol_smoke_checks(instance, device, *root, *scene, *checks, *failures) return 1;
    if !gol_smoke_api_rejections(instance, device, *root, *scene, *checks, *failures) return 1;

    print("game-of-life smoke: % checks, % failed\n", checks, failures);
    if failures == 0 return 0;
    return 1;
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;
    if ok return;
    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}

require :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) -> bool {
    check(checks, failures, ok, message, ..args);
    return ok;
}
