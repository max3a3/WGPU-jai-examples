// Mutable and scalar storage buffers: typed views over root-owned storage allocations.
//
// Reflected struct records often need packing into WGSL layout. Fixed `s32`/`u32` arrays use four
// host/WGSL bytes per element and bypass struct packing. `createMutable` allocates and records the
// element type and count; `asMutable` views an existing compatible allocation without adding a record.


// A typed read/write view over a storage allocation of `count` elements. It borrows the buffer's
// root record; the root owns the native allocation. `write` packs host records into the encoded
// storage layout, so the Jai element type may differ from the WGSL record layout.
Mutable :: struct(T: Type) {
    buffer: Buffer;
    count: s64 = 0;
}

// The fields of a `Mutable(T)` read through a pointer whose `T` is known only at runtime, such as a
// resource-record member. The layout matches `Mutable(T)`.
Mutable_View :: struct {
    buffer: Buffer;
    count: s64;
}

// Scalar `s32`/`u32` storage arrays live in `scalar_storage.jai`.

// Creates a zero-initialized storage allocation for `count` values of `T` and returns a typed
// writable view over it. The element layout is derived from the type: the host bytes are packed
// into the WGSL storage layout on write, so a 20-byte Jai record with a 24-byte encoded stride is
// uploaded correctly. `extra_usage` adds compatible usages such as `.Vertex`; the buffer always has
// `.Storage | .CopySrc | .CopyDst`.
createMutable :: (root: *Root, $T: Type, count: s64, extra_usage := WGPUBufferUsage.None) -> view: Mutable(T), success: bool {
    if !root_open(root) return .{}, false;

    if count <= 0 {
        log_error("TypeGPU: createMutable needs a positive element count");
        return .{}, false;
    }

    layout, derived := storage_layout_derive(type_info(T));

    defer storage_layout_free(*layout);

    if !derived return .{}, false;

    if count > MAX_S64 / layout.array_stride {
        log_error("TypeGPU: % elements of % bytes overflow a buffer size", count, layout.array_stride);
        return .{}, false;
    }

    byte_size := cast(u64) (count * layout.array_stride);

    if !storage_size_supported(root, byte_size) return .{}, false;

    usage := WGPUBufferUsage.Storage | .CopySrc | .CopyDst | extra_usage;

    view.buffer, success = buffer_allocate(root, byte_size, usage);

    if !success return .{}, false;

    view.buffer.storage_type = cast(*Type_Info_Struct) type_info(T);
    view.buffer.storage_count = count;
    view.count = count;

    return view, true;
}

// Creates a storage allocation from `values`, inferring the element type and count. The values are
// uploaded through `write`, so they are packed the same way as later resets.
createMutable :: (root: *Root, values: [] $T) -> view: Mutable(T), success: bool {
    if values.count <= 0 {
        log_error("TypeGPU: createMutable needs at least one element");
        return .{}, false;
    }

    view, success = createMutable(root, T, values.count);

    if !success return .{}, false;

    if !write(root, view, values) {
        release(*view.buffer);
        return .{}, false;
    }

    return view, true;
}

// Views an existing storage buffer as a typed writable allocation. The buffer must belong to
// `root`, still be live, have storage and copy-destination usage, and hold exactly `count` elements
// in the encoded layout. A buffer created by `createMutable` for the same type and count is
// compatible; so is an allocation whose host records already match the encoded layout. A tightly
// packed record with a different encoded stride is rejected, because its bytes cannot be viewed as
// storage without packing.
asMutable :: (root: *Root, buffer: Buffer, $T: Type, count: s64) -> view: Mutable(T), success: bool {
    if !root_open(root) return .{}, false;

    if buffer.root != root {
        log_error("TypeGPU: the storage buffer belongs to a different root");
        return .{}, false;
    }

    record := root_record(root, buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: the storage buffer has been released");
        return .{}, false;
    }

    if buffer.scalar_type {
        log_error("TypeGPU: a scalar storage array cannot be viewed as mutable struct storage");
        return .{}, false;
    }

    if !(buffer.usage & .Storage) {
        log_error("TypeGPU: asMutable needs a buffer with storage usage");
        return .{}, false;
    }

    if !(buffer.usage & .CopyDst) {
        log_error("TypeGPU: asMutable needs a buffer with copy-destination usage");
        return .{}, false;
    }

    if count <= 0 {
        log_error("TypeGPU: asMutable needs a positive element count");
        return .{}, false;
    }

    layout, derived := storage_layout_derive(type_info(T));

    defer storage_layout_free(*layout);

    if !derived return .{}, false;

    if count > MAX_S64 / layout.array_stride || buffer.byte_size != cast(u64) (count * layout.array_stride) {
        log_error("TypeGPU: the % byte buffer does not hold % elements of % bytes", buffer.byte_size, count, layout.array_stride);
        return .{}, false;
    }

    if buffer.storage_type && buffer.storage_type != type_info(T) {
        log_error("TypeGPU: the storage buffer was created for a different element type");
        return .{}, false;
    }

    typed := buffer.storage_type == type_info(T) && buffer.storage_count == count;

    if !typed && !storage_layout_is_direct(*layout, size_of(T)) {
        log_error("TypeGPU: the host type for '%' is not packed like its storage layout", layout.name);
        return .{}, false;
    }

    view.buffer = buffer;
    view.buffer.storage_type = cast(*Type_Info_Struct) type_info(T);
    view.buffer.storage_count = count;
    view.count = count;

    return view, true;
}

// Uploads exactly `values.count` host records into a typed storage allocation. Everything is
// validated before the queue write, so a failed reset leaves the previous contents intact. Direct
// upload is used when the host layout equals the encoded layout; otherwise the values are packed
// into temporary bytes that are freed after the write.
write :: (root: *Root, mutable: $M/Mutable, values: [] M.T) -> bool {
    if !root_open(root) return false;

    buffer := mutable.buffer;

    if buffer.root != root {
        log_error("TypeGPU: the storage view belongs to a different root");
        return false;
    }

    record := root_record(root, buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: write to a released storage view");
        return false;
    }

    if !(buffer.usage & .CopyDst) {
        log_error("TypeGPU: the storage buffer was not created with copy-destination usage");
        return false;
    }

    if values.count != mutable.count {
        log_error("TypeGPU: the storage view holds % elements but % were written", mutable.count, values.count);
        return false;
    }

    if buffer.storage_type && buffer.storage_type != type_info(M.T) {
        log_error("TypeGPU: the storage view holds a different element type");
        return false;
    }

    layout, derived := storage_layout_derive(type_info(M.T));

    defer storage_layout_free(*layout);

    if !derived return false;

    native_buffer := cast(WGPUBuffer) record.payload;

    if storage_layout_is_direct(*layout, size_of(M.T)) && buffer.byte_size == cast(u64) (values.count * size_of(M.T)) {
        wgpuQueueWriteBuffer(root.queue, native_buffer, 0, values.data, buffer.byte_size);
        return true;
    }

    packed := storage_pack(*layout, values.data, values.count, size_of(M.T), buffer.byte_size);

    defer array_free(packed);

    wgpuQueueWriteBuffer(root.queue, native_buffer, 0, packed.data, buffer.byte_size);

    return true;
}

// Releases the storage allocation borrowed by a typed storage view. Repeated release is safe.
release :: (mutable: *$M/Mutable) {
    release(*mutable.buffer);
    mutable.count = 0;
}

#scope_module

MAX_S64 :: 0x7FFF_FFFF_FFFF_FFFF;

// The element type of a reflected `Mutable(T)` struct type, or null for another type.
mutable_host_type :: (info: *Type_Info) -> *Type_Info {
    return reflected_generic_element_type(info, "Mutable");
}

// Checks a storage allocation against the device's buffer and storage-binding limits.
storage_size_supported :: (root: *Root, byte_size: u64) -> bool {
    limits: WGPULimits;

    if wgpuDeviceGetLimits(root.device, *limits) != .Success {
        log_error("TypeGPU: could not query the device limits");
        return false;
    }

    if byte_size > limits.maxBufferSize {
        log_error("TypeGPU: the % byte storage buffer exceeds the % byte device limit", byte_size, limits.maxBufferSize);
        return false;
    }

    if byte_size > limits.maxStorageBufferBindingSize {
        log_error("TypeGPU: the % byte storage buffer exceeds the % byte binding limit", byte_size, limits.maxStorageBufferBindingSize);
        return false;
    }

    return true;
}

// Packs `count` host records into the encoded storage layout, zeroing the padding. The caller frees
// the result.
storage_pack :: (layout: Storage_Layout, source: *void, count, host_stride: s64, byte_size: u64) -> packed: [..] u8 {
    array_resize(*packed, cast(s64) byte_size);

    for element: 0..count - 1 {
        from := cast(*u8) source + element * host_stride;
        to := packed.data + element * layout.array_stride;

        for field: layout.fields {
            memcpy(to + field.offset, from + field.host_offset, field.size);
        }
    }

    return packed;
}

