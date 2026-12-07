// Blocking typed readback for scalar storage arrays. Staging resources are temporary and never enter
// the persistent root ledger, and mapped bytes go straight into caller-owned destinations.

// Reads `destination.count` scalar elements beginning at `first_element`. The borrowed instance must
// belong to the same native setup as `root` and remain alive through the blocking map.
read :: (instance: WGPUInstance, root: *Root, storage: $S/Scalar_Storage,
         destination: [] S.T, first_element: s64 = 0) -> bool {
    if !instance {
        log_error("TypeGPU: scalar readback needs a native instance");
        return false;
    }

    span, ok := scalar_read_plan(root, storage, destination, first_element);
    if !ok return false;

    return read_buffer_spans(instance, root, .[span]);
}

// Reads two scalar ranges into one staging buffer with one copy submission and one map. Offsets are in
// elements; destinations remain untouched until the complete batch has mapped successfully.
readPair :: (instance: WGPUInstance, root: *Root,
             first: $A/Scalar_Storage, first_destination: [] A.T, first_element: s64,
             second: $B/Scalar_Storage, second_destination: [] B.T, second_element: s64) -> bool {
    if !instance {
        log_error("TypeGPU: paired scalar readback needs a native instance");
        return false;
    }

    first_span, first_ok := scalar_read_plan(root, first, first_destination, first_element);
    if !first_ok return false;
    second_span, second_ok := scalar_read_plan(root, second, second_destination, second_element);
    if !second_ok return false;

    return read_buffer_spans(instance, root, .[first_span, second_span]);
}

#scope_file

Buffer_Read_Span :: struct {
    native_buffer: WGPUBuffer;
    source_offset: u64;
    destination: *void;
    byte_size: u64;
}

scalar_read_plan :: (root: *Root, storage: $S/Scalar_Storage,
                     destination: [] S.T, first_element: s64) -> span: Buffer_Read_Span, success: bool {
    if !root_open(root) return .{}, false;

    buffer := storage.buffer;

    if buffer.root != root {
        log_error("TypeGPU: scalar readback storage belongs to a different root");
        return .{}, false;
    }

    record := root_record(root, buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: scalar readback from a released buffer");
        return .{}, false;
    }

    if !(buffer.usage & .CopySrc) {
        log_error("TypeGPU: scalar readback needs copy-source usage");
        return .{}, false;
    }

    if buffer.scalar_type != type_info(S.T) || buffer.scalar_count != storage.count {
        log_error("TypeGPU: scalar readback storage holds a different element type or count");
        return .{}, false;
    }

    if destination.count <= 0 || !destination.data {
        log_error("TypeGPU: scalar readback needs a nonempty destination");
        return .{}, false;
    }

    if first_element < 0 || first_element > storage.count ||
       destination.count > storage.count - first_element {
        log_error("TypeGPU: scalar readback range % + % is outside the % element storage",
                  first_element, destination.count, storage.count);
        return .{}, false;
    }

    byte_size := scalar_storage_byte_size(destination.count);
    offset := cast(u64) first_element * 4;

    if byte_size == 0 || offset % 4 != 0 || byte_size % 4 != 0 ||
       offset > buffer.byte_size || byte_size > buffer.byte_size - offset {
        log_error("TypeGPU: scalar readback byte range exceeds the buffer or copy alignment");
        return .{}, false;
    }

    span.native_buffer = cast(WGPUBuffer) record.payload;
    span.source_offset = offset;
    span.destination = destination.data;
    span.byte_size = byte_size;
    return span, true;
}

read_buffer_spans :: (instance: WGPUInstance, root: *Root, spans: [] Buffer_Read_Span) -> bool {
    if !root_open(root) return false;
    if spans.count == 0 {
        log_error("TypeGPU: readback needs at least one source span");
        return false;
    }

    total: u64;

    for span: spans {
        if !span.native_buffer || !span.destination || span.byte_size == 0 ||
           span.source_offset % 4 != 0 || span.byte_size % 4 != 0 {
            log_error("TypeGPU: readback span has invalid source, destination or copy alignment");
            return false;
        }

        if span.byte_size > MAX_S64 - total {
            log_error("TypeGPU: readback staging size overflows u64");
            return false;
        }

        total += span.byte_size;
    }

    limits: WGPULimits;

    if wgpuDeviceGetLimits(root.device, *limits) != .Success {
        log_error("TypeGPU: could not query the device limits for readback");
        return false;
    }

    if total > limits.maxBufferSize || total > MAX_S64 {
        log_error("TypeGPU: readback length % exceeds the device or host limit", total);
        return false;
    }

    desc: WGPUBufferDescriptor;
    desc.label = to_string_view("TypeGPU readback");
    desc.usage = .MapRead | .CopyDst;
    desc.size = total;

    staging := wgpuDeviceCreateBuffer(root.device, *desc);
    if !staging return false;
    defer wgpuBufferRelease(staging);

    encoder := wgpuDeviceCreateCommandEncoder(root.device, null);
    if !encoder return false;
    defer wgpuCommandEncoderRelease(encoder);

    destination_offset: u64;

    for span: spans {
        wgpuCommandEncoderCopyBufferToBuffer(encoder, span.native_buffer, span.source_offset,
                                             staging, destination_offset, span.byte_size);
        destination_offset += span.byte_size;
    }

    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return false;
    defer wgpuCommandBufferRelease(commands);

    wgpuQueueSubmit(root.queue, 1, *commands);

    if !webgpu_map_buffer(instance, staging, .Read, 0, total) return false;

    mapped := cast(*u8) wgpuBufferGetConstMappedRange(staging, 0, total);
    if !mapped {
        wgpuBufferUnmap(staging);
        return false;
    }

    destination_offset = 0;

    for span: spans {
        memcpy(span.destination, mapped + cast(s64) destination_offset, cast(s64) span.byte_size);
        destination_offset += span.byte_size;
    }

    wgpuBufferUnmap(staging);
    return true;
}
