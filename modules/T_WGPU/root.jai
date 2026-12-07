// Jacket's debug build profiles enable stack traces. The -o release profile disables them.
LEDGER_DEBUG :: #run get_build_options().stack_trace;

// A device and queue retained from the application. The application keeps its own reference to
// the device; the root adds one for the resources it helps create.
//
// The root also owns the cleanup ledger for every persistent native resource created through it.
// Keep one root value at a stable address from its first factory call through `destroy`: handles
// store this address as their root identity, and the ledger's array may move as it grows.
Root :: struct {
    device: WGPUDevice;
    queue: WGPUQueue;
    closed := false;
    home: *Root;
    records: [..] Resource_Record;
    last_slot: s64 = -1;
    free_slot: s64 = -1;
    acquisition: s64;
    max_compute_workgroups: u32;
    #if LEDGER_DEBUG {
        compute_limit_queries: u64;
        trace_enabled := false;
        trace: [..] Resource_Kind;
    }
}

// What a ledger record owns. Context records keep their mutable state behind `payload`.
Resource_Kind :: enum {
    BUFFER;
    BIND_GROUP_LAYOUT;
    BIND_GROUP;
    RENDER_PIPELINE;
    COMPUTE_PIPELINE;
    RENDER_BUNDLE;
    TEXTURE;
    TEXTURE_VIEW;
    CANVAS;
    SAMPLER;
    UNIFORM_STATE;
    REFLECTED_METADATA;
}

// One persistent acquisition. `payload` is the native handle for buffers, layouts, groups and
// pipelines, and a heap `Canvas_State` for contexts. `live` is the single ownership bit consumed by
// explicit release or root teardown.
Resource_Record :: struct {
    kind: Resource_Kind;
    live := false;
    payload: *void;
    cleanup: (record: *Resource_Record) -> void;
    generation: s64;
    // Zero when vacant. A vacant slot uses `next` for the free list.
    acquisition: s64;
    previous: s64 = -1;
    next: s64 = -1;
}

// Retains `device` and obtains its queue. Returns false, without retaining anything, when the
// device is missing or has no queue. The device remains owned by the caller.
initFromDevice :: (device: WGPUDevice) -> root: Root, success: bool {
    if !device {
        log_error("TypeGPU: initFromDevice needs a native device");
        return .{}, false;
    }

    wgpuDeviceAddRef(device);

    queue := wgpuDeviceGetQueue(device);

    if !queue {
        wgpuDeviceRelease(device);
        log_error("TypeGPU: the device has no queue");
        return .{}, false;
    }

    root.device = device;
    root.queue = queue;

    return root, true;
}

// Releases every live record in reverse acquisition order, then the queue and the retained device.
// A second call, or a call on a root that never created anything, is safe.
destroy :: (root: *Root) {
    if root.closed return;

    if root.home && root.home != root {
        log_error("TypeGPU: destroy reached a copy of the root, not its original address");
        return;
    }

    root.closed = true;

    while root.last_slot >= 0 record_consume(root, root.last_slot);

    array_reset(*root.records);
    root.free_slot = -1;

    if root.queue wgpuQueueRelease(root.queue);
    if root.device wgpuDeviceRelease(root.device);

    root.queue = null;
    root.device = null;
}

#if LEDGER_DEBUG {
// The number of live records. Useful in lifetime tests.
rootLiveCount :: (root: *Root) -> s64 {
    if root.closed return 0;

    count: s64;

    slot := root.last_slot;
    while slot >= 0 {
        record := *root.records[slot];
        if record.live count += 1;
        slot = record.previous;
    }

    return count;
}

// Records the kind of every consumed record in order, for the lifetime tests.
// The trace survives destroy for inspection. The caller frees root.trace after its last use.
rootEnableTrace :: (root: *Root) {
    if !root.closed root.trace_enabled = true;
}

rootTrace :: (root: *Root) -> [] Resource_Kind {
    return root.trace;
}

rootLiveCount :: (root: *Root, kind: Resource_Kind) -> s64 {
    if root.closed return 0;
    count: s64;
    slot := root.last_slot;
    while slot >= 0 {
        record := *root.records[slot];
        if record.live && record.kind == kind count += 1;
        slot = record.previous;
    }
    return count;
}
}

#scope_module

// True for a root that is still usable. Sets (or checks) the stable home address on first use.
root_open :: (root: *Root) -> bool {
    if !root {
        log_error("TypeGPU: null root");
        return false;
    }

    if root.closed || !root.device || !root.queue {
        log_error("TypeGPU: operation on a destroyed root");
        return false;
    }

    if !root.home {
        root.home = root;
    } else if root.home != root {
        log_error("TypeGPU: operation through a copy of the root, not its original address");
        return false;
    }

    return true;
}

root_checkpoint :: (root: *Root) -> s64 {
    return root.acquisition;
}

root_compute_workgroup_limit :: (root: *Root) -> u32 {
    if root.max_compute_workgroups != 0 return root.max_compute_workgroups;

    limits: WGPULimits;
    #if LEDGER_DEBUG root.compute_limit_queries += 1;
    if wgpuDeviceGetLimits(root.device, *limits) != .Success {
        log_error("TypeGPU: could not query the device limits for compute dispatch");
        return 0;
    }

    root.max_compute_workgroups = limits.maxComputeWorkgroupsPerDimension;
    return root.max_compute_workgroups;
}

// Opaque identities keep the slot in the low 32 bits and its generation above it.
ROOT_SLOT_MASK :: 0xFFFF_FFFF;
ROOT_MAX_GENERATION :: 0x7FFF_FFFF;

// Add a reservation to the acquisition list before attempting native creation so rollback also
// discards unpublished reservations.
root_reserve :: (root: *Root, kind: Resource_Kind, cleanup: (record: *Resource_Record) -> void) -> identity: s64, success: bool {
    if !root_open(root) return -1, false;

    if root.acquisition == 0x7FFF_FFFF_FFFF_FFFF return -1, false;

    slot := root.free_slot;
    generation: s64 = 1;
    if slot < 0 {
        slot = root.records.count;
        if slot > ROOT_SLOT_MASK return -1, false;
        array_add(*root.records, Resource_Record.{});
    } else {
        old := *root.records[slot];
        root.free_slot = old.next;
        generation = old.generation + 1;
    }

    root.acquisition += 1;
    root.records[slot] = .{ kind = kind, cleanup = cleanup, generation = generation,
                            acquisition = root.acquisition, previous = root.last_slot };
    if root.last_slot >= 0 root.records[root.last_slot].next = slot;
    root.last_slot = slot;

    return (generation << 32) | slot, true;
}

root_publish :: (root: *Root, identity: s64, payload: *void) {
    record := root_find_slot(root, identity);
    assert(record != null && !record.live);
    record.payload = payload;
    record.live = true;
}

// Drops records acquired after the checkpoint in reverse order.
root_rollback :: (root: *Root, checkpoint: s64) {
    if root.closed return;

    while root.last_slot >= 0 && root.records[root.last_slot].acquisition > checkpoint {
        record_consume(root, root.last_slot);
    }
}

// Resolves a live record of the expected kind. Returns null without touching native handles when
// the root, index, kind or live flag is wrong.
root_record :: (root: *Root, identity: s64, kind: Resource_Kind) -> *Resource_Record {
    if !root || root.closed || root.home != root return null;
    record := root_find_slot(root, identity);
    if !record || !record.live || record.kind != kind return null;

    return record;
}

// Consumes a record only if it has the expected kind. Public release overloads use this.
root_consume :: (root: *Root, identity: s64, kind: Resource_Kind) -> bool {
    if !root_record(root, identity, kind) return false;
    record_consume(root, identity & ROOT_SLOT_MASK);
    return true;
}

#scope_file

root_find_slot :: (root: *Root, identity: s64) -> *Resource_Record {
    slot := identity & ROOT_SLOT_MASK;
    if identity < 0 || slot >= root.records.count return null;

    record := *root.records[slot];
    if record.acquisition == 0 || record.generation != (identity >> 32) return null;
    return record;
}

// Unlink before cleanup so the identity is invalid even during teardown.
record_consume :: (root: *Root, slot: s64) {
    record := root.records[slot];
    if record.previous >= 0 root.records[record.previous].next = record.next;
    if record.next >= 0 root.records[record.next].previous = record.previous;
    else root.last_slot = record.previous;

    root.records[slot] = .{ generation = record.generation };

    if record.live {
        #if LEDGER_DEBUG {
            if root.trace_enabled array_add(*root.trace, record.kind);
        }
        if record.cleanup record.cleanup(*record);
    }

    if record.generation < ROOT_MAX_GENERATION {
        root.records[slot].next = root.free_slot;
        root.free_slot = slot;
    }
}
