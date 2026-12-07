// Indexed geometry: vertex attribute buffers, a structural layout key and CPU bounds.
//
// Buffers are one per attribute, matching the primitives' non-interleaved layout. Locations and
// formats are explicit so a generated primitive can supply UVs the shader does not read without
// changing where position/normal live.

Geometry_Attribute_Source :: struct {
    location: u32;
    format: WGPUVertexFormat;
    components: u8;
    data: [] u8;
    // Ordinary attributes step per vertex; instance attributes advance per drawn instance.
    step_mode: WGPUVertexStepMode = .Vertex;
}

Vertex_Attribute :: struct {
    location: u32;
    format: WGPUVertexFormat;
    offset: u64;
}

Geometry_Layout :: struct {
    stride: u64;
    step_mode: WGPUVertexStepMode;
    attributes: [..] Vertex_Attribute;
}

Geometry_Bounds :: struct {
    min: Vec3;
    max: Vec3;
    center: Vec3;
    radius := FLOAT32_INFINITY;
}

Primitive_Kind :: enum {
    NONE;
    BOX;
    SPHERE;
    PLANE;
    QUAD;
}

Box_Options :: struct {
    size := 1.0;
    // Optional per-instance streams appended after the position/normal/UV attributes, e.g. at
    // locations 3 and 4. They do not change the box mesh.
    instance_attributes: [] Geometry_Attribute_Source;
}

Sphere_Options :: struct {
    radius := 1.0;
    subdivisions_axis := 24;
    subdivisions_height := 12;
    start_latitude_radians := 0.0;
    end_latitude_radians := PI;
    start_longitude_radians := 0.0;
    end_longitude_radians := PI * 2.0;
}

// A geometry owns its native buffers, index buffer, layout key and attribute arrays.
Geometry :: struct {
    device: WGPUDevice;
    buffers: [..] WGPUBuffer;
    layouts: [..] Geometry_Layout;
    index_buffer: WGPUBuffer;
    index_format: WGPUIndexFormat = .Uint16;
    index_count: u32;
    vertex_count: u32;
    instance_count: u32 = 1;
    has_instance_stream: bool; // any attribute steps per instance, even a single instance
    // Use the bounding sphere instead of the AABB for CPU ray queries; rendering culling is unchanged.
    raycast_as_sphere: bool;
    layout_key: string;
    bounds: Geometry_Bounds;
    primitive_kind: Primitive_Kind = .NONE;
    box_options: Box_Options;
    sphere_options: Sphere_Options;
    alive: bool;
}

// Creates one vertex buffer per attribute plus an optional u16 index buffer. Every attribute must
// describe the same vertex count; location 0 (three components) supplies bounds. An empty
// `indices` makes a non-indexed geometry drawn over its vertex count.
create_geometry :: (gpu: *GPU_Context, attributes: [] Geometry_Attribute_Source,
                    indices: [] u16 = .[]) -> geometry: Geometry, success: bool {
    if !gpu_context_live(gpu) return .{}, false;

    if attributes.count == 0 {
        log_error("OGPU: a geometry needs at least one vertex attribute");
        return .{}, false;
    }

    vertex_count := -1;
    instance_count := -1;

    for attribute, index: attributes {
        if attribute.components == 0 || attribute.components > 4 {
            log_error("OGPU: the geometry attribute % has % components", index, attribute.components);
            destroy_geometry(*geometry);
            return .{}, false;
        }

        if format_byte_size(attribute.format) != cast(s64) attribute.components * 4 {
            log_error("OGPU: the geometry attribute % format does not match its % components",
                      index, attribute.components);
            destroy_geometry(*geometry);
            return .{}, false;
        }

        element_size := cast(s64) attribute.components * 4;

        if !attribute.data.data || attribute.data.count == 0 ||
           attribute.data.count % element_size != 0 {
            log_error("OGPU: the geometry attribute % has an invalid byte count", index);
            destroy_geometry(*geometry);
            return .{}, false;
        }

        count := attribute.data.count / element_size;

        if attribute.step_mode == .Instance {
            if instance_count < 0 {
                instance_count = count;
            } else if instance_count != count {
                log_error("OGPU: geometry instance attributes disagree on the instance count");
                destroy_geometry(*geometry);
                return .{}, false;
            }
        } else {
            if vertex_count < 0 {
                vertex_count = count;
            } else if vertex_count != count {
                log_error("OGPU: geometry attributes disagree on the vertex count");
                destroy_geometry(*geometry);
                return .{}, false;
            }
        }

        for prior: 0..index - 1 {
            if attributes[prior].location == attribute.location {
                log_error("OGPU: geometry attribute location % is declared twice", attribute.location);
                destroy_geometry(*geometry);
                return .{}, false;
            }
        }
    }

    if vertex_count <= 0 {
        log_error("OGPU: a geometry needs at least one vertex attribute");
        return .{}, false;
    }

    limits: WGPULimits;

    if wgpuDeviceGetLimits(gpu.device, *limits) != .Success {
        log_error("OGPU: could not query device limits for the geometry");
        return .{}, false;
    }

    if attributes.count > cast(s64) limits.maxVertexBuffers ||
       attributes.count > cast(s64) limits.maxVertexAttributes {
        log_error("OGPU: the geometry has % attribute streams, more than the device supports",
                  attributes.count);
        return .{}, false;
    }

    for attribute: attributes {
        if cast(u64) attribute.data.count > limits.maxBufferSize {
            log_error("OGPU: geometry attribute location % exceeds the device buffer size",
                      attribute.location);
            return .{}, false;
        }
    }

    geometry.device = gpu.device;
    geometry.vertex_count = cast(u32) vertex_count;
    geometry.has_instance_stream = instance_count > 0;
    geometry.instance_count = ifx instance_count > 0 then cast(u32) instance_count else 1;
    for attribute: attributes {
        usage := WGPUBufferUsage.Vertex | WGPUBufferUsage.CopyDst;
        if attribute.step_mode == .Instance usage |= .Storage;
        buffer := create_owned_buffer(gpu, attribute.data, usage, "ogpu vertex attribute");

        if !buffer {
            destroy_geometry(*geometry);
            return .{}, false;
        }

        layout: Geometry_Layout;
        layout.stride = cast(u64) attribute.components * 4;
        layout.step_mode = attribute.step_mode;
        array_add(*layout.attributes, Vertex_Attribute.{
            location = attribute.location,
            format = attribute.format,
            offset = 0,
        });
        array_add(*geometry.buffers, buffer);
        array_add(*geometry.layouts, layout);
    }

    if indices.count > 0 {
        index_bytes := cast(u64) indices.count * 2;
        index_buffer := create_owned_buffer_bytes(gpu, indices.data, index_bytes,
                                                  align_up_4(index_bytes), .Index | .CopyDst,
                                                  "ogpu indices");

        if !index_buffer {
            destroy_geometry(*geometry);
            return .{}, false;
        }

        geometry.index_buffer = index_buffer;
        geometry.index_count = cast(u32) indices.count;
    }

    geometry.layout_key = geometry_layout_key(geometry.layouts, geometry.index_format,
                                              indices.count > 0);
    geometry.bounds = geometry_bounds(attributes, cast(u32) vertex_count);
    geometry.alive = true;

    return geometry, true;
}

// Releases the vertex and index buffers and the layout key. Repeated destruction is safe.
destroy_geometry :: (geometry: *Geometry) {
    if !geometry return;

    for buffer: geometry.buffers if buffer wgpuBufferRelease(buffer);
    if geometry.index_buffer wgpuBufferRelease(geometry.index_buffer);

    for layout: geometry.layouts array_free(layout.attributes);
    array_reset(*geometry.layouts);
    array_reset(*geometry.buffers);
    if geometry.layout_key.count free(geometry.layout_key);

    geometry.index_buffer = null;
    geometry.index_count = 0;
    geometry.vertex_count = 0;
    geometry.instance_count = 1;
    geometry.has_instance_stream = false;
    geometry.layout_key = "";
    geometry.alive = false;
}

// The `ordinal`th instance stream: its buffer, byte size and stride. Used to borrow geometry-owned
// streams as compute storage inputs without duplicating the allocation.
geometry_instance_stream :: (geometry: *Geometry, ordinal: s64) -> buffer: WGPUBuffer, byte_size: u64, stride: u64, found: bool {
    seen: s64;

    for layout, index: geometry.layouts {
        if layout.step_mode != .Instance continue;
        if seen == ordinal {
            stride = layout.stride;

            if index < geometry.buffers.count {
                buffer = geometry.buffers[index];
                byte_size = cast(u64) geometry.instance_count * layout.stride;
            }

            return buffer, byte_size, stride, buffer != null;
        }

        seen += 1;
    }

    return null, 0, 0, false;
}

geometry_has_location :: (geometry: *Geometry, location: u32) -> bool {
    for layout: geometry.layouts {
        for attribute: layout.attributes {
            if attribute.location == location return true;
        }
    }

    return false;
}

geometry_attribute_format :: (geometry: *Geometry, location: u32) -> format: WGPUVertexFormat, found: bool {
    for layout: geometry.layouts {
        for attribute: layout.attributes {
            if attribute.location == location return attribute.format, true;
        }
    }

    return .Uint8, false;
}

#scope_file

create_owned_buffer :: (gpu: *GPU_Context, data: [] u8, usage: WGPUBufferUsage,
                        label: string) -> WGPUBuffer {
    return create_owned_buffer_bytes(gpu, data.data, cast(u64) data.count, cast(u64) data.count,
                                     usage, label);
}

create_owned_buffer_bytes :: (gpu: *GPU_Context, data: *void, byte_count, allocated: u64,
                              usage: WGPUBufferUsage, label: string) -> WGPUBuffer {
    desc: WGPUBufferDescriptor;
    desc.label = to_string_view(label);
    desc.size = allocated;
    desc.usage = usage;

    buffer := wgpuDeviceCreateBuffer(gpu.device, *desc);

    if !buffer {
        log_error("OGPU: could not create the % buffer", label);
        return null;
    }

    if byte_count > 0 {
        if byte_count % 4 == 0 {
            wgpuQueueWriteBuffer(gpu.queue, buffer, 0, data, byte_count);
        } else {
            // A queue write must cover a 4-byte multiple; zero the tail.
            padded: [..] u8;
            array_resize(*padded, cast(s64) allocated, initialize = true);
            memcpy(padded.data, data, cast(s64) byte_count);
            wgpuQueueWriteBuffer(gpu.queue, buffer, 0, padded.data, allocated);
            array_free(padded);
        }
    }

    return buffer;
}

// Canonical structural key: stream slot/order, step mode, stride, locations, formats and either
// the index format or a non-indexed marker. Counts are excluded so equal-layout geometries share
// pipeline entries; step mode and stream order keep same-shape vertex and instance streams apart.
geometry_layout_key :: (layouts: [] Geometry_Layout, index_format: WGPUIndexFormat,
                        indexed: bool) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    for layout, layout_index: layouts {
        print_to_builder(*builder, "s%:%:%:;", layout_index, cast(u32) layout.step_mode, layout.stride);

        for attribute: layout.attributes {
            print_to_builder(*builder, "a%:%:%:;", attribute.location, cast(u32) attribute.format,
                             attribute.offset);
        }
    }

    if indexed print_to_builder(*builder, "i:%", cast(u32) index_format); else print_to_builder(*builder, "n");

    return builder_to_string(*builder);
}

geometry_bounds :: (attributes: [] Geometry_Attribute_Source, vertex_count: u32) -> Geometry_Bounds {
    bounds: Geometry_Bounds;

    for attribute: attributes {
        if attribute.location != 0 || attribute.components != 3 continue;

        values := cast(*float) attribute.data.data;
        bounds.min = .{ FLOAT32_INFINITY, FLOAT32_INFINITY, FLOAT32_INFINITY };
        bounds.max = .{ -FLOAT32_INFINITY, -FLOAT32_INFINITY, -FLOAT32_INFINITY };

        for index: 0..vertex_count - 1 {
            x := values[index * 3 + 0];
            y := values[index * 3 + 1];
            z := values[index * 3 + 2];
            bounds.min.x = min(bounds.min.x, x);
            bounds.min.y = min(bounds.min.y, y);
            bounds.min.z = min(bounds.min.z, z);
            bounds.max.x = max(bounds.max.x, x);
            bounds.max.y = max(bounds.max.y, y);
            bounds.max.z = max(bounds.max.z, z);
        }

        bounds.center = (bounds.min + bounds.max) * 0.5;

        radius_squared: float;
        for index: 0..vertex_count - 1 {
            dx := values[index * 3 + 0] - bounds.center.x;
            dy := values[index * 3 + 1] - bounds.center.y;
            dz := values[index * 3 + 2] - bounds.center.z;
            radius_squared = max(radius_squared, dx * dx + dy * dy + dz * dz);
        }

        bounds.radius = sqrt(radius_squared);
        return bounds;
    }

    return bounds;
}

align_up_4 :: (value: u64) -> u64 {
    return (value + 3) & ~cast(u64) 3;
}

// 0 for a format this layer does not generate, so the component check fails loudly.
format_byte_size :: (format: WGPUVertexFormat) -> s64 {
    if format == .Float32 || format == .Uint32 || format == .Sint32 return 4;
    if format == .Float32x2 || format == .Uint32x2 || format == .Sint32x2 return 8;
    if format == .Float32x3 || format == .Uint32x3 || format == .Sint32x3 return 12;
    if format == .Float32x4 || format == .Uint32x4 || format == .Sint32x4 return 16;

    return 0;
}
