// Native render bundles: record a prepared draw sequence once and replay it inside a compatible
// render pass every frame.
//
// A bundle freezes the pipeline, bind groups, vertex buffers and draw list. Buffer contents stay
// live, so writing the camera uniform or cube storage between replays is visible without a rebuild.
// The recorder keeps the prepared state and draw count; `executeRenderBundle` revalidates both.
//
// ```jai
// recorder, ok := tgpu.beginRenderBundle(root, color_format, .Depth24Plus);
// if ok {
//     if tgpu.recorderBindState(*recorder, state) {
//         for i: 0..count - 1 tgpu.recorderDraw(*recorder, 36, 1, 0, cast(u32) i);
//     }
//     bundle, ok := tgpu.finishRenderBundle(*recorder);
// }
// ```

Render_Bundle :: struct {
    root: *Root;
    record: s64 = -1;
    native_bundle: WGPURenderBundle;
    device: WGPUDevice;
    color_format: WGPUTextureFormat;
    depth_format: WGPUTextureFormat = .Undefined;
    sample_count: u32 = 1;
    // The prepared state whose resources the recording references; revalidated before replay.
    state: Draw_State;
    draw_count: u64;
}

// Starts a bundle recorder. The pass it will replay in must use the same colour format, depth
// format and sample count; a writable depth attachment is assumed.
beginRenderBundle :: (root: *Root, color_format: WGPUTextureFormat,
                      depth_format: WGPUTextureFormat = .Undefined, sample_count: u32 = 1,
                      label := "TypeGPU render bundle") -> recorder: Render_Recorder, success: bool {
    if !root_open(root) return .{}, false;

    if color_format == .Undefined {
        log_error("TypeGPU: a render bundle needs a colour format");
        return .{}, false;
    }

    if sample_count == 0 {
        log_error("TypeGPU: a render bundle needs a positive sample count");
        return .{}, false;
    }

    formats: [1] WGPUTextureFormat = .[color_format];

    desc: WGPURenderBundleEncoderDescriptor;
    desc.label = to_string_view(label);
    desc.colorFormatCount = 1;
    desc.colorFormats = formats.data;
    desc.depthStencilFormat = depth_format;
    desc.sampleCount = sample_count;

    recorder.bundle = wgpuDeviceCreateRenderBundleEncoder(root.device, *desc);

    if !recorder.bundle {
        log_error("TypeGPU: the device could not create the render bundle encoder");
        return .{}, false;
    }

    recorder.root = root;
    recorder.color_format = color_format;
    recorder.depth_format = depth_format;
    recorder.sample_count = sample_count;

    return recorder, true;
}

// Seals the recording into a root-owned bundle. The state's resources must still be live. A failed
// finish releases the encoder and leaves the caller's root unchanged.
finishRenderBundle :: (recorder: *Render_Recorder) -> bundle: Render_Bundle, success: bool {
    if !recorder || !recorder.bundle {
        log_error("TypeGPU: finishRenderBundle needs a bundle recorder");
        return .{}, false;
    }

    if !recorder.state_bound || !draw_state_live(recorder.state) {
        log_error("TypeGPU: a render bundle needs a live prepared state");
        releaseRenderRecorder(recorder);
        return .{}, false;
    }

    if !recorder.root || recorder.state.pipeline.root != recorder.root {
        log_error("TypeGPU: the recorded state belongs to a different root");
        releaseRenderRecorder(recorder);
        return .{}, false;
    }

    encoder := recorder.bundle;
    recorder.bundle = null;

    native := wgpuRenderBundleEncoderFinish(encoder, null);
    wgpuRenderBundleEncoderRelease(encoder);

    if !native {
        log_error("TypeGPU: the device could not finish the render bundle");
        return .{}, false;
    }

    root := recorder.root;
    record, reserved := root_reserve(root, .RENDER_BUNDLE, render_bundle_cleanup);

    if !reserved {
        wgpuRenderBundleRelease(native);
        return .{}, false;
    }

    root_publish(root, record, cast(*void) native);

    bundle.root = root;
    bundle.record = record;
    bundle.native_bundle = native;
    bundle.device = root.device;
    bundle.color_format = recorder.color_format;
    bundle.depth_format = recorder.depth_format;
    bundle.sample_count = recorder.sample_count;
    bundle.state = recorder.state;
    bundle.draw_count = recorder.draw_count;

    recorder.state_bound = false;
    recorder.draw_count = 0;

    return bundle, true;
}

// Releases a bundle recorder that will not be finished. The pass it may have recorded into is
// caller-owned and untouched.
releaseRenderRecorder :: (recorder: *Render_Recorder) {
    if !recorder return;

    if recorder.bundle wgpuRenderBundleEncoderRelease(recorder.bundle);

    recorder.root = null;
    recorder.bundle = null;
    recorder.state_bound = false;
    recorder.draw_count = 0;
}

// Replays `bundle` inside `pass`. The caller supplies the pass's actual colour format, depth format
// and sample count; they must match the bundle encoder's declaration. This is the wrapper's only
// view of the pass, so the caller is responsible for passing the real attachment metadata; native
// validation still checks the pass itself. The recorded state's resources must stay live.
executeRenderBundle :: (pass: WGPURenderPassEncoder, bundle: *Render_Bundle,
                        color_format: WGPUTextureFormat, depth_format: WGPUTextureFormat = .Undefined,
                        sample_count: u32 = 1) -> bool {
    if !pass || !bundle || !bundle.native_bundle {
        log_error("TypeGPU: executeRenderBundle needs a live pass and bundle");
        return false;
    }

    root := bundle.root;

    if !root || root.closed || !root_record(root, bundle.record, .RENDER_BUNDLE) {
        log_error("TypeGPU: the render bundle has been released");
        return false;
    }

    if !draw_state_live(bundle.state) {
        log_error("TypeGPU: the render bundle's resources are no longer live");
        return false;
    }

    if color_format != bundle.color_format || depth_format != bundle.depth_format ||
       sample_count != bundle.sample_count {
        log_error("TypeGPU: the render pass formats do not match the bundle");
        return false;
    }

    wgpuRenderPassEncoderExecuteBundles(pass, 1, *bundle.native_bundle);

    return true;
}

// Releases the native bundle early. Roots that are destroyed first release it themselves.
release :: (bundle: *Render_Bundle) {
    if !bundle.root return;

    root := bundle.root;

    if !root.closed root_consume(root, bundle.record, .RENDER_BUNDLE);

    bundle.* = .{};
}

#scope_file

render_bundle_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuRenderBundleRelease(cast(WGPURenderBundle) record.payload);
}
