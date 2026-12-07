// One traversal -> opaque draws first, then depth-tested transparent draws, and the prepared-draw
// record the renderer encodes.
//
// Invisible subtrees prune during traversal. Opaque meshes sort by renderOrder, shader id, then
// near-to-far projected depth. Transparent meshes follow the opaque list sorted by renderOrder then
// far-to-near. Traversal order breaks ties in both lists.

Prepared_Draw :: struct {
    mesh: *Mesh;
    pipeline: WGPURenderPipeline;
    object_offset: u64;
}

Render_Queue_Context :: struct {
    queue: *[..] *Mesh;
    camera: *Camera;
    cull: bool;
}

build_render_queue :: (queue: *[..] *Mesh, scene: *Transform, camera: *Camera,
                       frustum_cull := true) {
    array_resize(queue, 0);

    ctx := Render_Queue_Context.{
        queue = queue,
        camera = camera,
        cull = frustum_cull && camera != null,
    };

    traverse(scene, queue_mesh_visitor, cast(*void) *ctx, visible_only = true);
    sort_render_queue(queue);
}

#scope_file

queue_mesh_visitor :: (node: *Transform, userdata: *void) -> bool {
    ctx := cast(*Render_Queue_Context) userdata;

    if node.kind != .MESH || !node.owner return false;

    mesh := cast(*Mesh) node.owner;

    if !mesh.alive || mesh.manual_render return false;

    if ctx.cull && mesh.frustum_culled && !mesh.indirect.buffer &&
       !camera_frustum_intersects_mesh(ctx.camera, mesh) return false;

    mesh.sort_ordinal = cast(u64) ctx.queue.count;
    mesh.sort_depth = queue_mesh_depth(mesh, ctx.camera);
    array_add(ctx.queue, mesh);

    return false;
}

// Projected clip depth (or zero without a camera), used only as the opaque tiebreak.
queue_mesh_depth :: (mesh: *Mesh, camera: *Camera) -> float {
    if !camera return 0;

    m := camera.projection_view_matrix.values;
    w := mesh.world_matrix.values;
    x := w[12];
    y := w[13];
    z := w[14];
    clip_z := m[2] * x + m[6] * y + m[10] * z + m[14];
    clip_w := m[3] * x + m[7] * y + m[11] * z + m[15];

    if clip_w == 0.0 return clip_z;

    return clip_z / clip_w;
}

sort_render_queue :: (queue: *[..] *Mesh) {
    for index: 1..queue.count - 1 {
        current := queue.data[index];
        previous := index - 1;

        while previous >= 0 && queue_after(queue.data[previous], current) {
            queue.data[previous + 1] = queue.data[previous];
            previous -= 1;
        }

        queue.data[previous + 1] = current;
    }
}

// Opaque before transparent; each list keeps its own renderOrder then depth direction.
queue_after :: (a, b: *Mesh) -> bool {
    if a.state.transparent != b.state.transparent return a.state.transparent;

    if a.render_order != b.render_order return a.render_order > b.render_order;

    if a.state.transparent {
        if a.sort_depth != b.sort_depth return a.sort_depth < b.sort_depth;
        return a.sort_ordinal > b.sort_ordinal;
    }

    if a.shader.id != b.shader.id return a.shader.id > b.shader.id;
    if a.sort_depth != b.sort_depth return a.sort_depth > b.sort_depth;

    return a.sort_ordinal > b.sort_ordinal;
}
