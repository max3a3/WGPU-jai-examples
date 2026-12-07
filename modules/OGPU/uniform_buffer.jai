// A caller-owned uniform buffer used by shader bind groups until PerDrawBuffer arrives.

Uniform_Buffer :: struct {
    device: WGPUDevice;
    buffer: WGPUBuffer;
    byte_size: u64;
}

// Allocates a uniform buffer with copy-destination usage for later writes.
create_uniform_buffer :: (gpu: *GPU_Context, byte_size: u64) -> uniform: Uniform_Buffer, success: bool {
    if !gpu_context_live(gpu) return .{}, false;

    if byte_size == 0 || byte_size % 4 != 0 {
        log_error("OGPU: a uniform buffer needs a positive 4-byte-aligned size, got %", byte_size);
        return .{}, false;
    }

    desc: WGPUBufferDescriptor;
    desc.label = to_string_view("ogpu uniform buffer");
    desc.size = byte_size;
    desc.usage = .Uniform | .CopyDst;

    buffer := wgpuDeviceCreateBuffer(gpu.device, *desc);

    if !buffer {
        log_error("OGPU: could not create the uniform buffer");
        return .{}, false;
    }

    uniform.device = gpu.device;
    uniform.buffer = buffer;
    uniform.byte_size = byte_size;

    return uniform, true;
}

// Uploads bytes to the start of the buffer. The context must own the same device.
write_uniform_buffer :: (gpu: *GPU_Context, uniform: *Uniform_Buffer, bytes: [] u8) -> bool {
    if !gpu_context_live(gpu) || uniform.device != gpu.device || !uniform.buffer {
        log_error("OGPU: uniform write needs a live buffer on this device");
        return false;
    }

    if bytes.count == 0 || cast(u64) bytes.count > uniform.byte_size {
        log_error("OGPU: uniform write is % bytes for a % byte buffer", bytes.count, uniform.byte_size);
        return false;
    }

    wgpuQueueWriteBuffer(gpu.queue, uniform.buffer, 0, bytes.data, cast(u64) bytes.count);

    return true;
}

// Releases the native buffer. Repeated destruction is safe.
destroy_uniform_buffer :: (uniform: *Uniform_Buffer) {
    if uniform.buffer wgpuBufferRelease(uniform.buffer);

    uniform.buffer = null;
    uniform.device = null;
    uniform.byte_size = 0;
}
