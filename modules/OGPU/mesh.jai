// A renderable node: geometry + shader + plain render state + borrowed user bind groups.
//
// A Mesh owns no GPU object of its own; the renderer gives it a per-draw slot and derives the
// pipeline. `state` is a value copied into pipeline keys, so replacing it selects another pipeline.

// Opaque pipeline state used by section E. Transparent blending and UI ordering are the documented
// extension point in `render_queue.jai`.
Mesh_State :: struct {
    transparent := false;
    depth_write := true;
    depth_test := true;
    depth_compare: WGPUCompareFunction = .Undefined;
    cull_mode: WGPUCullMode = .Back;
    front_face: WGPUFrontFace = .CCW;
    topology: WGPUPrimitiveTopology = .TriangleList;
    write_mask: WGPUColorWriteMask = .All;
}

Mesh_Options :: struct {
    label := "mesh";
    geometry: *Geometry;
    shader: *Shader;
    state := Mesh_State.{};
    render_order: s32;
    manual_render := false;
    frustum_culled := true;
    // Optional non-indexed indirect draw source. The caller keeps the buffer alive while the mesh
    // and any recorded work borrowing it may still execute.
    indirect: Storage_Buffer;
    indirect_offset: u64;
}

Mesh :: struct {
    using transform: Transform;
    label: string;
    geometry: *Geometry;
    shader: *Shader;
    state: Mesh_State;
    // Groups 0 and 2 are user groups; 1 and 3 stay empty (the engine owns them).
    bind_groups: [4] Bind_Group;
    per_draw_slot: Per_Draw_Slot;
    render_order: s32;
    manual_render: bool;
    frustum_culled: bool;
    indirect: Storage_Buffer;
    indirect_offset: u64;
    // Transient sort fields filled by the render queue.
    sort_ordinal: u64;
    sort_depth: float;
    alive: bool;
}

// Initializes caller-owned storage. The mesh becomes a MESH node whose owner is this Mesh.
init_mesh :: (mesh: *Mesh, options: Mesh_Options) -> bool {
    if !mesh return false;
    if mesh.alive {
        log_error("OGPU: mesh '%' is already initialized", mesh.label);
        return false;
    }

    if !options.geometry || !options.geometry.alive {
        log_error("OGPU: mesh '%' needs live geometry", options.label);
        return false;
    }

    if !options.shader || !options.shader.alive {
        log_error("OGPU: mesh '%' needs a live shader", options.label);
        return false;
    }

    if options.indirect.buffer {
        if options.indirect.device != options.shader.device {
            log_error("OGPU: mesh '%' has an indirect buffer from another device", options.label);
            return false;
        }
        if !(options.indirect.usage & .Indirect) {
            log_error("OGPU: mesh '%' needs an indirect buffer with indirect usage", options.label);
            return false;
        }
        if options.geometry.index_buffer {
            log_error("OGPU: mesh '%' cannot combine an indirect draw with indexed geometry", options.label);
            return false;
        }
        if options.indirect_offset % 4 != 0 ||
           options.indirect_offset > options.indirect.byte_size ||
           options.indirect.byte_size - options.indirect_offset < 16 {
            log_error("OGPU: mesh '%' needs a 4-byte-aligned, complete 16-byte indirect range",
                      options.label);
            return false;
        }
    }

    mesh.* = .{};
    init_transform(*mesh.transform);

    mesh.transform.kind = .MESH;
    mesh.transform.owner = mesh;
    mesh.label = copy_string(options.label);
    mesh.geometry = options.geometry;
    mesh.shader = options.shader;
    mesh.state = options.state;
    mesh.render_order = options.render_order;
    mesh.manual_render = options.manual_render;
    mesh.frustum_culled = options.frustum_culled;
    mesh.indirect = options.indirect;
    mesh.indirect_offset = options.indirect_offset;
    mesh.alive = true;

    return true;
}

// Releases the engine slot and the transform's child list. Borrowed geometry/shader/bind groups are
// untouched.
deinit_mesh :: (mesh: *Mesh) {
    if !mesh.alive return;

    release(*mesh.per_draw_slot);
    deinit_transform(*mesh.transform);
    if mesh.label.count free(mesh.label);

    mesh.* = .{};
}

create_mesh :: (options: Mesh_Options) -> mesh: *Mesh, success: bool {
    mesh = New(Mesh);

    if !mesh return null, false;

    if !init_mesh(mesh, options) {
        free(mesh);
        return null, false;
    }

    return mesh, true;
}

destroy_mesh :: (mesh: *Mesh) {
    if !mesh return;

    deinit_mesh(mesh);
    free(mesh);
}

// A world-space bounding-sphere test for the mesh's geometry. Geometry without CPU bounds (or with
// an infinite radius) is never culled.
camera_frustum_intersects_mesh :: (camera: *Camera, mesh: *Mesh) -> bool {
    if !camera return true;
    if !mesh || !mesh.geometry || !mesh.geometry.alive return true;

    // Upstream bypasses the base-geometry sphere for instanced meshes: the translated and animated
    // instances are not enclosed by the mesh's own bounds. Presence of an instance stream decides
    // this; a single-instance stream can still move its geometry through a shader offset.
    if mesh.geometry.has_instance_stream return true;

    bounds := mesh.geometry.bounds;

    if bounds.radius == FLOAT32_INFINITY return true;

    center := mat4_transform_point(mesh.world_matrix, bounds.center);
    radius := bounds.radius * mat4_max_scale_on_axis(mesh.world_matrix);

    return frustum_intersects_sphere(camera, center, radius);
}
