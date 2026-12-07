// Fixed-length scalar `s32`/`u32` storage arrays and their reflection helpers, split from
// `storage_buffers.jai` to keep both files under the module line limit.

// A fixed-length scalar storage array. Only `s32` and `u32` are supported; each element is four
// bytes in both host memory and WGSL. The backing buffer is root-owned and zero-initialized.
Scalar_Storage :: struct(T: Type) {
    buffer: Buffer;
    count: s64 = 0;
}

// The fields of a `Scalar_Storage(T)` read through a pointer whose `T` is known only at runtime.
// The layout matches `Scalar_Storage(T)`.
Scalar_Storage_View :: struct {
    buffer: Buffer;
    count: s64;
}

// Creates a zero-initialized `s32` or `u32` storage array. The allocation has storage, copy-source and
// copy-destination usage so the same handle can be uploaded, dispatched and read back.
createScalarStorage :: (root: *Root, $T: Type, count: s64) -> storage: Scalar_Storage(T), success: bool {
    if !root_open(root) return .{}, false;

    if !scalar_storage_wgsl_type(T).count {
        log_error("TypeGPU: scalar storage supports only s32 and u32, not %", T);
        return .{}, false;
    }

    if count <= 0 {
        log_error("TypeGPU: createScalarStorage needs a positive element count");
        return .{}, false;
    }

    if count > 0xFFFF_FFFF {
        log_error("TypeGPU: a fixed WGSL scalar array cannot hold more than u32 MAX elements");
        return .{}, false;
    }

    byte_size := scalar_storage_byte_size(count);

    if byte_size == 0 {
        log_error("TypeGPU: % scalar elements overflow a buffer size", count);
        return .{}, false;
    }

    if !storage_size_supported(root, byte_size) return .{}, false;

    storage.buffer, success = buffer_allocate(root, byte_size, .Storage | .CopySrc | .CopyDst);

    if !success return .{}, false;

    storage.buffer.scalar_type = type_info(T);
    storage.buffer.scalar_count = count;
    storage.count = count;

    return storage, true;
}

// Uploads exactly one full scalar array. No struct packing or tail padding is involved.
write :: (root: *Root, storage: $S/Scalar_Storage, values: [] S.T) -> bool {
    if !root_open(root) return false;

    buffer := storage.buffer;

    if buffer.root != root {
        log_error("TypeGPU: the scalar storage belongs to a different root");
        return false;
    }

    record := root_record(root, buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: write to released scalar storage");
        return false;
    }

    if !(buffer.usage & .Storage) || !(buffer.usage & .CopyDst) {
        log_error("TypeGPU: scalar storage needs storage and copy-destination usage");
        return false;
    }

    if buffer.scalar_type != type_info(S.T) || buffer.scalar_count != storage.count {
        log_error("TypeGPU: scalar storage holds a different element type or count");
        return false;
    }

    if values.count != storage.count {
        log_error("TypeGPU: scalar storage holds % elements but % were written", storage.count, values.count);
        return false;
    }

    if !values.data {
        log_error("TypeGPU: scalar storage write needs values");
        return false;
    }

    if buffer.byte_size != scalar_storage_byte_size(values.count) {
        log_error("TypeGPU: scalar storage capacity does not match its buffer");
        return false;
    }

    wgpuQueueWriteBuffer(root.queue, cast(WGPUBuffer) record.payload, 0, values.data, buffer.byte_size);
    return true;
}

// Releases the scalar allocation. Repeated release is safe.
release :: (storage: *$S/Scalar_Storage) {
    release(*storage.buffer);
    storage.count = 0;
}

#scope_module

scalar_storage_wgsl_type :: ($T: Type) -> string {
    return scalar_storage_wgsl_info(type_info(T));
}

scalar_storage_wgsl_info :: (info: *Type_Info) -> string {
    if info == type_info(s32) return "i32";
    if info == type_info(u32) return "u32";
    return "";
}

// The element type of a reflected `Scalar_Storage(T)` struct type, or null for another type. A
// reflected instance stores its concrete generic argument as a `Type` in constant storage.
scalar_storage_host_type :: (info: *Type_Info) -> *Type_Info {
    return reflected_generic_element_type(info, "Scalar_Storage");
}

scalar_storage_byte_size :: (count: s64) -> u64 {
    if count <= 0 || count > MAX_S64 / 4 return 0;
    return cast(u64) (count * 4);
}
