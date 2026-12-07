// Device acquisition with native diagnostics. The WebGPU helper retains its default uncaptured-error
// logger; this adds the missing device-loss report without callback-owned mutable state.
#import "Extensions/WebGPU";

device_callback_context: #Context;

// Increments once per non-destroyed device-loss report. Owners that need to stop their frame loop
// can compare against a baseline without changing the default logging behavior.
device_lost_generation: u64;

request_device :: (instance: WGPUInstance, adapter: WGPUAdapter) -> WGPUDevice {
    descriptor: WGPUDeviceDescriptor;
    descriptor.deviceLostCallbackInfo.mode = .AllowProcessEvents;
    descriptor.deviceLostCallbackInfo.callback =
        (device: *WGPUDevice, reason: WGPUDeviceLostReason, message: WGPUStringView,
         userdata1: *void, userdata2: *void) #c_call {
        push_context, defer_pop device_callback_context;
        if reason == .Destroyed return;
        device_lost_generation += 1;
        log_error("WebGPU device lost (%): %", reason, to_string(message));
    };

    device_callback_context = context;
    device_callback_context.stack_trace = null;
    return webgpu_request_device(instance, adapter, *descriptor);
}
