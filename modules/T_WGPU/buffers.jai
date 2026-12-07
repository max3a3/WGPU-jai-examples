// Buffer allocation, typed uniforms and queue writes. Descriptions are in `buffer_types.jai`.

// Creates a buffer for `items` and uploads them through the queue. The schema must describe the
// host element exactly. The usage must include `.CopyDst` for the upload.
createBuffer :: (root: *Root, schema: Schema, items: [] $T, usage: WGPUBufferUsage) -> buffer: Buffer, success: bool {
    if !root_open(root) return .{}, false;

    if items.count <= 0 {
        log_error("TypeGPU: createBuffer needs at least one element");
        return .{}, false;
    }

    if size_of(T) != schema.stride {
        log_error("TypeGPU: schema stride % does not match the host element size %", schema.stride, size_of(T));
        return .{}, false;
    }

    // Index allocations need their element format and a 4-byte-aligned size recorded, so they go
    // through the same path as `createIndexBuffer` in `index_buffers.jai`.
    if usage & .Index return index_buffer_create(root, items, usage);

    total := cast(u64) (items.count * size_of(T));

    buffer, success = buffer_create_bytes(root, schema, items.data, total, usage);

    return;
}

// Creates a vertex buffer for `vertices`. The element type is reflected: the upload schema, the
// pipeline's vertex fetch descriptors and the generated WGSL `VertexInput` struct all come from it,
// so `vertices` needs no separate schema or attribute list. The fields must map to a vertex format;
// see `reflectVertexLayout`. The buffer gets `.Vertex | .CopyDst` usage.
createVertexBuffer :: (root: *Root, vertices: [] $T) -> buffer: Buffer, success: bool {
    if !root_open(root) return .{}, false;

    if vertices.count <= 0 {
        log_error("TypeGPU: createVertexBuffer needs at least one element");
        return .{}, false;
    }

    layout, derived := vertex_layout_derive(type_info(T));

    defer vertex_layout_free(*layout);

    if !derived return .{}, false;

    if size_of(T) != layout.stride {
        log_error("TypeGPU: the reflected stride % does not match the host element size %", layout.stride, size_of(T));
        return .{}, false;
    }

    schema := Schema.{ stride = layout.stride, align = layout.alignment };
    total := cast(u64) (vertices.count * size_of(T));

    buffer, success = buffer_create_bytes(root, schema, vertices.data, total, .Vertex | .CopyDst);

    if !success return .{}, false;

    buffer.vertex_type = cast(*Type_Info_Struct) type_info(T);

    return;
}

// Creates a single-element uniform buffer and uploads `initial`.
//
// The milestone's uniform schemas must be 16-byte aligned and their size a multiple of 16, which
// covers a `vec4` value such as this milestone's tint. The buffer gets `.Uniform | .CopyDst`
// usage, so later queue writes are allowed too.
createUniform :: (root: *Root, schema: Schema, initial: $T) -> uniform: Uniform, success: bool {
    if !root_open(root) return .{}, false;

    if size_of(T) != schema.stride {
        log_error("TypeGPU: uniform schema stride % does not match the host value size %", schema.stride, size_of(T));
        return .{}, false;
    }

    if schema.align < 16 || schema.align % 16 != 0 {
        log_error("TypeGPU: uniform schema alignment % is not a multiple of 16", schema.align);
        return .{}, false;
    }

    if size_of(T) % 16 != 0 {
        log_error("TypeGPU: uniform size % is not a multiple of 16", size_of(T));
        return .{}, false;
    }

    uniform.buffer, success = buffer_create_bytes(root, schema, *initial, cast(u64) size_of(T), .Uniform | .CopyDst);

    return;
}

// Creates a typed uniform from a Jai type. Scalars and vectors use their direct WGSL spelling; a
// struct derives a compact `Uniform_Record` from its stored members (see `uniformRecordFromType`).
// `name` overrides the inferred record's WGSL struct name and is rejected for scalar uniforms.
createUniform :: (root: *Root, $T: Type, initial: T, name := "") -> uniform: Typed_Uniform(T), success: bool {
    if !root_open(root) return .{}, false;

    if type_info(T).type == .STRUCT {
        record, record_ok := uniformRecordFromType(T, name);

        if !record_ok return .{}, false;

        return createUniform(root, T, initial, record);
    }

    if name.count {
        log_error("TypeGPU: a uniform name override needs a struct host type");
        return .{}, false;
    }

    if !wgsl_uniform_type(T).count {
        log_error("TypeGPU: no WGSL uniform mapping for type %", T);
        return .{}, false;
    }

    schema := Schema.{ stride = size_of(T), align = align_of(T) };

    uniform.buffer, success = buffer_create_bytes(root, schema, *initial, cast(u64) size_of(T), .Uniform | .CopyDst);

    return;
}

// Creates a typed uniform from a host record and an explicit WGSL record schema. The schema fixes
// the struct name, member names, WGSL representations, offsets, size and 16-byte alignment;
// `uniformRecordMatches` checks the host type against it before the buffer exists. The schema's
// struct name is what a shared bind group layout and the generated WGSL declarations use.
createUniform :: (root: *Root, $T: Type, initial: T, record: Uniform_Record) -> uniform: Typed_Uniform(T), success: bool {
    if !root_open(root) return .{}, false;

    if !uniformRecordMatches(record, T) return .{}, false;

    schema := Schema.{ stride = record.stride, align = record.align };

    uniform.record = record;
    uniform.buffer, success = buffer_create_bytes(root, schema, *initial, cast(u64) size_of(T), .Uniform | .CopyDst);

    if !success return .{}, false;

    return uniform, true;
}

// Uploads a new value to a typed uniform. The buffer and device must still be live.
write :: (root: *Root, uniform: $U/Typed_Uniform, value: U.T) -> bool {
    if !root_open(root) return false;

    if uniform.buffer.root != root {
        log_error("TypeGPU: uniform belongs to a different root");
        return false;
    }

    record := root_record(root, uniform.buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: write to a released uniform");
        return false;
    }

    data := cast(*void) *value;
    byte_count := cast(u64) size_of(U.T);

    if !uniform.pack.direct {
        if uniform.pack.field_count != uniform.record.field_count ||
           uniform.pack.field_count > MAX_REFLECTED_UNIFORM_FIELDS {
            log_error("TypeGPU: the reflected uniform packing plan is incomplete");
            return false;
        }

        packing := root_record(root, uniform.state_record, .UNIFORM_STATE);

        if !packing || !packing.payload {
            log_error("TypeGPU: write to a released reflected uniform state");
            return false;
        }

        state := cast(*Reflected_Uniform_State) packing.payload;
        source := cast(*u8) *value;
        destination := state.bytes;
        assert(destination != null);

        for index: 0..uniform.pack.field_count - 1 {
            field := uniform.pack.fields[index];

            for byte: 0..field.size - 1 {
                destination[field.target_offset + byte] = source[field.source_offset + byte];
            }
        }

        data = state.bytes;
        byte_count = cast(u64) uniform.record.stride;
    }

    wgpuQueueWriteBuffer(root.queue, cast(WGPUBuffer) record.payload, 0, data, byte_count);

    return true;
}

// Uploads a new value through the uniform's own root. Fails on a released handle and on a root
// that has already been destroyed.
write :: (uniform: $U/Typed_Uniform, value: U.T) -> bool {
    if !uniform.buffer.root {
        log_error("TypeGPU: write to a released uniform");
        return false;
    }

    return write(uniform.buffer.root, uniform, value);
}

// Uploads `value` to the start of a buffer created with copy-destination usage. Used for uniform
// payloads that are not a single scalar or vec4 (a camera matrix block, for example).
write :: (root: *Root, buffer: Buffer, value: $T) -> bool {
    if !root_open(root) return false;

    if buffer.root != root || size_of(T) > buffer.byte_size {
        log_error("TypeGPU: write to a buffer that does not belong to this root or is too small");
        return false;
    }

    record := root_record(root, buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: write to a released buffer");
        return false;
    }

    if !(buffer.usage & .CopyDst) {
        log_error("TypeGPU: write needs a buffer with copy-destination usage");
        return false;
    }

    wgpuQueueWriteBuffer(root.queue, cast(WGPUBuffer) record.payload, 0, *value, cast(u64) size_of(T));

    return true;
}

// Releases the buffer's root record. Copies observe the disposal through the record; repeated or
// copied release is safe.
release :: (buffer: *Buffer) {
    if !buffer.root return;

    root := buffer.root;

    if !root.closed root_consume(root, buffer.record, .BUFFER);

    buffer.root = null;
    buffer.record = -1;
    buffer.native_buffer = null;
    buffer.byte_size = 0;
    buffer.usage = .None;
    buffer.device = null;
    buffer.vertex_type = null;
    buffer.storage_type = null;
    buffer.storage_count = 0;
    buffer.scalar_type = null;
    buffer.scalar_count = 0;
    buffer.index_format = .Undefined;
    buffer.index_count = 0;
}

// Releases the buffer owned by the uniform. Repeated release is safe.
release :: (uniform: *Uniform) {
    release(*uniform.buffer);
}

// Releases the buffer owned by a typed uniform. Repeated release is safe.
release :: (uniform: *$U/Typed_Uniform) {
    if uniform.buffer.root && !uniform.buffer.root.closed && uniform.state_record >= 0 {
        root_consume(uniform.buffer.root, uniform.state_record, .UNIFORM_STATE);
    }

    release(*uniform.buffer);
    uniform.state_record = -1;
}

#scope_module

// The WGSL spelling of a typed uniform's value. Empty when the type has no mapping yet.
wgsl_uniform_type :: ($T: Type) -> string {
    #if T == float32 return "f32";
    #if T == u32 return "u32";
    #if T == s32 return "i32";
    #if T == [4] float32 return "vec4f";
    return "";
}

// Allocates a native buffer through the root ledger without uploading anything. WebGPU zeroes a
// new allocation, which suits storage arrays that are written separately.
buffer_allocate :: (root: *Root, byte_size: u64, usage: WGPUBufferUsage) -> buffer: Buffer, success: bool {
    if byte_size == 0 {
        log_error("TypeGPU: cannot create an empty buffer");
        return .{}, false;
    }

    if byte_size % 4 != 0 {
        log_error("TypeGPU: buffer size % is not a multiple of 4", byte_size);
        return .{}, false;
    }

    start := root_checkpoint(root);
    record_index, reserved := root_reserve(root, .BUFFER, buffer_record_cleanup);

    if !reserved return .{}, false;

    desc: WGPUBufferDescriptor;
    desc.label = to_string_view("TypeGPU buffer");
    desc.size = byte_size;
    desc.usage = usage;

    native_buffer := wgpuDeviceCreateBuffer(root.device, *desc);

    if !native_buffer {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create a % byte buffer", byte_size);
        return .{}, false;
    }

    root_publish(root, record_index, cast(*void) native_buffer);

    buffer.root = root;
    buffer.record = record_index;
    buffer.native_buffer = native_buffer;
    buffer.byte_size = byte_size;
    buffer.usage = usage;
    buffer.device = root.device;

    return buffer, true;
}

buffer_record_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBufferRelease(cast(WGPUBuffer) record.payload);
}

uniform_state_cleanup :: (record: *Resource_Record) {
    if record.payload free_reflected_uniform_state(cast(*Reflected_Uniform_State) record.payload);
}

#scope_module

// Shared allocation path. `schema` has already been checked against the host type; this checks
// the byte count and usage, creates the native buffer and uploads `data`. The root owns the native
// reference from the moment it is acquired.
buffer_create_bytes :: (root: *Root, schema: Schema, data: *void, byte_size: u64, usage: WGPUBufferUsage) -> buffer: Buffer, success: bool {
    if schema.align <= 0 || (schema.align & (schema.align - 1)) != 0 {
        log_error("TypeGPU: schema alignment % is not a positive power of two", schema.align);
        return .{}, false;
    }

    if schema.stride > 0 && schema.stride % schema.align != 0 {
        log_error("TypeGPU: schema stride % is not a multiple of its alignment %", schema.stride, schema.align);
        return .{}, false;
    }

    if !(usage & .CopyDst) {
        log_error("TypeGPU: uploading initial data needs copy-destination usage");
        return .{}, false;
    }

    buffer, success = buffer_allocate(root, byte_size, usage);

    if !success return .{}, false;

    wgpuQueueWriteBuffer(root.queue, buffer.native_buffer, 0, data, byte_size);

    return buffer, true;
}
