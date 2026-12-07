// Buffer and typed-uniform descriptions. Allocation and write operations live in `buffers.jai`.

// What host bytes and GPU layout a buffer value uses.
//
// `stride` is the encoded size of one element and must equal the host element's `size_of`.
// `align` is the element alignment the GPU representation requires (4 for vertices, 16 for a
// uniform `vec4`). A buffer's byte size is `count * stride`; the slice passed to `createBuffer`
// supplies the count.
Schema :: struct {
    stride: s64;
    align: s64;
}

// A native buffer plus the metadata factories need for later validation. `native_buffer` is a
// borrowed handle valid while the root record is live; the root owns the reference.
// `vertex_type` is the element type recorded by `createVertexBuffer` and borrowed from the
// compiler's type table; it is null for buffers made from an explicit schema.
// `storage_type` and `storage_count` describe a struct storage allocation made by `createMutable`
// or `asMutable`. `scalar_type` and `scalar_count` describe an `s32`/`u32` scalar array.
// `index_format` and `index_count` describe an index allocation made by `createIndexBuffer` (or
// `createBuffer` with index usage); they are `.Undefined`/zero for other buffers.
Buffer :: struct {
    root: *Root;
    record: s64 = -1;
    native_buffer: WGPUBuffer;
    byte_size: u64;
    usage: WGPUBufferUsage;
    device: WGPUDevice;
    vertex_type: *Type_Info_Struct;
    storage_type: *Type_Info_Struct;
    storage_count: s64;
    scalar_type: *Type_Info;
    scalar_count: s64;
    index_format: WGPUIndexFormat;
    index_count: s64;
}

// A buffer with uniform usage. `buffer` is the only allocation.
Uniform :: struct {
    buffer: Buffer;
}

// One uniform whose handle carries its host value type. Created from a Jai type rather than a
// schema: `createUniform(root, float32, 1.0)`, `createUniform(root, [4] float32, value)` or
// `createUniform(root, Camera, value)`. `write(root, handle, value)` accepts only that type.
//
// A record schema says how the host type maps to a WGSL struct of several members (a matrix
// record, for example). It is empty for the scalar and vector uniforms, and inferred for a struct.
Typed_Uniform :: struct(T: Type) {
    buffer: Buffer;
    record: Uniform_Record;
    pack: Reflected_Uniform_Pack;
    state_record: s64 = -1;
}

// Root-owned CPU metadata for a reflected uniform: an owned copy of every record name and, when
// packing is needed, reusable zeroed bytes. Handle copies share the ledger identity.
Reflected_Uniform_State :: struct {
    record: Uniform_Record;
    bytes: *u8;
}

MAX_REFLECTED_UNIFORM_FIELDS :: MAX_UNIFORM_FIELDS;

Reflected_Uniform_Field_Map :: struct {
    source_offset: s64;
    target_offset: s64;
    size: s64;
}

// A cached host-to-WGSL scatter plan. `direct` means the host bytes already have exactly the
// reflected offsets and size; otherwise `fields` copies each represented member into zeroed gaps.
Reflected_Uniform_Pack :: struct {
    direct := true;
    field_count: s64;
    fields: [MAX_REFLECTED_UNIFORM_FIELDS] Reflected_Uniform_Field_Map;
}
