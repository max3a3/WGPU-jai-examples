// A storage-buffer view for compute and vertex bindings. A borrowed view keeps the native handle
// alive only through its owner; only an owning view releases it.
//
// The picker borrows the two geometry instance streams as read-only storage inputs and owns the
// hit buffer it allocates. Usage and byte size travel with the view so bind group creation can
// validate the native role instead of trusting the shader declaration alone.

Storage_Buffer :: struct {
    device: WGPUDevice;
    buffer: WGPUBuffer;
    byte_size: u64;
    usage: WGPUBufferUsage;
    owns: bool;
}

// Allocates a storage buffer. Zeroed bytes are the WebGPU default, so a kernel that writes every
// slot needs no initial upload.
create_storage_buffer :: (gpu: *GPU_Context, byte_size: u64,
                          usage := WGPUBufferUsage.Storage | WGPUBufferUsage.CopyDst,
                          label := "ogpu storage buffer") -> storage: Storage_Buffer, success: bool {
    if !gpu_context_live(gpu) return .{}, false;

    if byte_size == 0 || byte_size % 4 != 0 {
        log_error("OGPU: a storage buffer needs a positive 4-byte-aligned size, got %", byte_size);
        return .{}, false;
    }

    if !(usage & .Storage) {
        log_error("OGPU: the % needs storage usage", label);
        return .{}, false;
    }

    desc: WGPUBufferDescriptor;
    desc.label = to_string_view(label);
    desc.size = byte_size;
    desc.usage = usage;

    buffer := wgpuDeviceCreateBuffer(gpu.device, *desc);

    if !buffer {
        log_error("OGPU: could not create the %", label);
        return .{}, false;
    }

    storage.device = gpu.device;
    storage.buffer = buffer;
    storage.byte_size = byte_size;
    storage.usage = usage;
    storage.owns = true;

    return storage, true;
}

// Borrows an existing allocation, such as a geometry instance stream. Validation happens when the
// view is bound; nothing is released by `destroy_storage_buffer`.
borrow_storage_buffer :: (gpu: *GPU_Context, buffer: WGPUBuffer, byte_size: u64,
                          usage := WGPUBufferUsage.Storage) -> Storage_Buffer {
    return .{
        device = gpu.device,
        buffer = buffer,
        byte_size = byte_size,
        usage = usage,
        owns = false,
    };
}

// Uploads bytes into the start of a storage buffer. The view must be copy-destination capable.
write_storage_buffer :: (gpu: *GPU_Context, storage: *Storage_Buffer, bytes: [] u8) -> bool {
    if !gpu_context_live(gpu) || storage.device != gpu.device || !storage.buffer {
        log_error("OGPU: storage write needs a live buffer on this device");
        return false;
    }

    if !(storage.usage & .CopyDst) {
        log_error("OGPU: storage buffer was not created for uploads");
        return false;
    }

    if bytes.count == 0 || bytes.count % 4 != 0 || cast(u64) bytes.count > storage.byte_size {
        log_error("OGPU: storage write is % bytes for a % byte buffer", bytes.count,
                  storage.byte_size);
        return false;
    }

    wgpuQueueWriteBuffer(gpu.queue, storage.buffer, 0, bytes.data, cast(u64) bytes.count);

    return true;
}

destroy_storage_buffer :: (storage: *Storage_Buffer) {
    if !storage.owns return;

    if storage.buffer wgpuBufferRelease(storage.buffer);
    storage.* = .{};
}
