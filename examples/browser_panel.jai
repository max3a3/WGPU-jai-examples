// Shared WebGPU lifetime for examples that supply run_browser_scene.
run_browser :: () -> bool {
    if !webgpu_available() {
        log_error("WebGPU: this browser does not provide WebGPU");
        return false;
    }

    instance := wgpuCreateInstance(null);
    if !instance {
        log_error("WebGPU: could not create a WebGPU instance");
        return false;
    }
    defer wgpuInstanceRelease(instance);

    surface := wgpuInstanceCreateSurface(instance, null);
    if !surface {
        log_error("WebGPU: the browser page did not provide a canvas surface");
        return false;
    }
    defer wgpuSurfaceRelease(surface);

    adapter_options: WGPURequestAdapterOptions;
    adapter_options.compatibleSurface = surface;
    adapter := webgpu_request_adapter(instance, *adapter_options);
    if !adapter {
        log_error("WebGPU: no WebGPU adapter is compatible with the canvas surface");
        return false;
    }
    defer wgpuAdapterRelease(adapter);

    device := webgpu_request_device(instance, adapter);
    if !device {
        log_error("WebGPU: could not create a WebGPU device");
        return false;
    }
    defer wgpuDeviceRelease(device);

    root, root_ok := tgpu.initFromDevice(device);
    if !root_ok return false;
    defer tgpu.destroy(*root);

    canvas, canvas_ok := tgpu.configureContext(*root, .{
        window = null,
        surface = surface,
        adapter = adapter,
        alpha_mode = .Premultiplied,
    });
    if !canvas_ok return false;
    defer tgpu.release(*canvas);

    return run_browser_scene(instance, device, surface, *root, *canvas);
}
