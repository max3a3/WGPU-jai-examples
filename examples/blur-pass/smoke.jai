// Offscreen blur checks: upload contract, CPU/GPU numeric oracle, real JPEG presentation, resource
// reuse and intentional validation rejections.
//
// Build with:
//   jaic -import_dir modules examples/blur-pass/smoke.jai -exe blur_pass_smoke
#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "File";
#import "Math";
#import "Extensions/WebGPU";
#import "Extensions/Image";
#load "blur.jai";
#load "smoke_support.jai";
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

    print("blur pass smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);

    if result != 0 exit(result);
}

smoke_main :: () -> s32 {
    args := get_command_line_arguments();
    defer free(args.data);
    png_path: string;

    index := 1;

    while index < args.count {
        if args[index] == "--png" && index + 1 < args.count {
            png_path = args[index + 1];
            index += 2;
        } else {
            print("usage: blur_pass_smoke [--png PATH]\n");
            return 2;
        }
    }

    if !run_smoke(png_path) return 1;
    return 0;
}

run_smoke :: (png_path: string) -> bool {
    checks, failures: s64;

    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("blur smoke: could not create a WebGPU instance");
        return false;
    }
    defer wgpuInstanceRelease(instance);

    adapter := webgpu_request_adapter(instance);
    if !adapter {
        log_error("blur smoke: no GPU adapter");
        return false;
    }
    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);
    if !device {
        log_error("blur smoke: could not create a WebGPU device");
        return false;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    if !smoke_blur_upload_checks(instance, device, *root, *checks, *failures) return false;

    if !smoke_blur_fixture_case(instance, device, *root, 260, 9, 12, 1,
                                Blur_Fixture_Kind.IMPULSE, *checks, *failures) return false;
    if !smoke_blur_fixture_case(instance, device, *root, 260, 9, 12, 1,
                                Blur_Fixture_Kind.CONSTANT, *checks, *failures) return false;
    if !smoke_blur_fixture_case(instance, device, *root, 9, 7, 1, 1,
                                Blur_Fixture_Kind.IMPULSE, *checks, *failures) return false;
    if !smoke_blur_fixture_case(instance, device, *root, 260, 9, 12, 2,
                                Blur_Fixture_Kind.IMPULSE, *checks, *failures) return false;
    if !smoke_blur_fixture_case(instance, device, *root, 7, 5, 128, 1,
                                Blur_Fixture_Kind.CONSTANT, *checks, *failures) return false;

    if !smoke_blur_real_image(instance, device, *root, png_path, *checks, *failures) return false;
    if !smoke_blur_rejections(device, *root, *checks, *failures) return false;
    #if tgpu.LEDGER_DEBUG {
        check(*checks, *failures, root.compute_limit_queries == 1,
              "blur dispatches queried device limits % times", root.compute_limit_queries);
    }

    print("blur pass smoke: % checks, % failed\n", checks, failures);
    return failures == 0;
}

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;
    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}
