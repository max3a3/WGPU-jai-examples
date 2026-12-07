// The borrowed device/queue pair and the presentation values every factory reads.
//
// A context never releases the device or queue: the application owns them. `generation` moves when
// the device is invalidated, so prepared draws can reject work from an older device.

GPU_Context :: struct {
    device: WGPUDevice;
    queue: WGPUQueue;
    format: WGPUTextureFormat = .Undefined;
    alpha_mode: WGPUCompositeAlphaMode = .Auto;
    width: s32;
    height: s32;
    generation: u64 = 1;
}

// Validates the borrowed native handles. Repeated initialization only rewrites the handles.
init_gpu_context :: (gpu: *GPU_Context, device: WGPUDevice, queue: WGPUQueue) -> bool {
    if !device || !queue {
        log_error("OGPU: a GPU context needs a device and its queue");
        return false;
    }

    gpu.device = device;
    gpu.queue = queue;
    gpu.generation = 1;

    return true;
}

gpu_context_live :: (gpu: *GPU_Context) -> bool {
    return gpu.device != null && gpu.queue != null;
}
