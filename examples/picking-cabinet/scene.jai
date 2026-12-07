// The picking-cabinet scene: the shared cube geometry, the reference hierarchy from
// `ts-reference/picking-cabinet/scene-cabinet.ts`, and the logical/mesh ID mapping used by picking.
//
// Five cabinets, each with one body mesh and four drawers; every drawer owns a drawer mesh and a
// handle mesh. Nodes stay in parent-before-child order with stable indices. Meshes are appended in
// the same order as the source, so body IDs are 1, 10, 19, 28 and 37 and ID zero is background.
#import "Basic";
#import "Math";
#import "WGPU_Matrix";

CABINET_NUM_CABINETS :: 5;
CABINET_DRAWERS_PER_CABINET :: 4;

MAX_CABINET_NODES :: 72;
MAX_CABINET_MESHES :: 45;

CABINET_CUBE_VERTICES :: 36;
CABINET_CUBE_STRIDE :: 16;

CABINET_DRAWER_SIZE :: xyz(40, 30, 50);
CABINET_HANDLE_SIZE :: xyz(10, 2, 2);
CABINET_HANDLE_POSITION :: xyz(15, 20, 2);
CABINET_DRAWER_SPACING :: 33;
CABINET_CABINET_SPACING :: 50;
CABINET_CABINET_SIZE :: xyz(46, 138, 54);

// The source cube's bounds, used for framing and corner transforms.
CABINET_CUBE_MIN :: xyz(0, 0, -1);
CABINET_CUBE_MAX :: xyz(1, 1, 0);

// The host record matches the source packed vertex: Float32x3 position at byte 0 and a four-byte
// unorm colour at byte 12. The pipeline supplies both attributes explicitly.
Cabinet_Vertex :: struct {
    position: [3] float32;
    color: [4] u8;
}

// `logical` nodes are selection targets. Mesh nodes exist so each cube keeps its own local
// transform; selection walks up from the hit mesh to its nearest logical ancestor.
Cabinet_Node :: struct {
    parent: s32 = -1;
    name: string;
    logical: bool;
}

Cabinet_Mesh :: struct {
    node: s32;
    tint: [4] float32;
}

Cabinet_Scene :: struct {
    nodes: [MAX_CABINET_NODES] Cabinet_Node;
    node_count: s64;
    local: [MAX_CABINET_NODES] Mat4;
    world: [MAX_CABINET_NODES] Mat4;
    meshes: [MAX_CABINET_MESHES] Cabinet_Mesh;
    mesh_count: s64;
    vertices: [CABINET_CUBE_VERTICES] Cabinet_Vertex;
    selected_node: s32 = -1;
    selected_meshes: [MAX_CABINET_MESHES] s32;
    selected_count: s64;
}

CABINET_CABINET_NAMES: [CABINET_NUM_CABINETS] string = .["cabinet0", "cabinet1", "cabinet2", "cabinet3", "cabinet4"];
CABINET_BODY_NAMES: [CABINET_NUM_CABINETS] string = .["cabinet0-mesh", "cabinet1-mesh", "cabinet2-mesh", "cabinet3-mesh", "cabinet4-mesh"];
CABINET_DRAWER_NAMES: [CABINET_DRAWERS_PER_CABINET] string = .["drawer0", "drawer1", "drawer2", "drawer3"];
CABINET_DRAWER_MESH_NAMES: [CABINET_DRAWERS_PER_CABINET] string = .["drawer0-drawer-mesh", "drawer1-drawer-mesh", "drawer2-drawer-mesh", "drawer3-drawer-mesh"];
CABINET_HANDLE_MESH_NAMES: [CABINET_DRAWERS_PER_CABINET] string = .["drawer0-handle-mesh", "drawer1-handle-mesh", "drawer2-handle-mesh", "drawer3-handle-mesh"];

cabinet_tint :: (r, g, b: u8) -> [4] float32 {
    return cabinet_tint_rgba(cast(float) r / 255.0, cast(float) g / 255.0,
                             cast(float) b / 255.0, 1.0);
}

cabinet_tint_rgba :: (r, g, b, a: float) -> [4] float32 {
    return .[r, g, b, a];
}

cabinet_trs :: (translation_value: Vector3, rotation_y: float, scale: Vector3) -> Mat4 {
    return cabinet_trs_rts(translation_value, xyz(0, rotation_y, 0), scale);
}

// The source `TRS.getMatrix`: T * Rx * Ry * Rz * S.
cabinet_trs_rts :: (translation_value, rotation, scale: Vector3) -> Mat4 {
    result := translation(translation_value);
    result = multiply(result, rotationX(rotation.x));
    result = multiply(result, rotationY(rotation.y));
    result = multiply(result, rotationZ(rotation.z));
    return multiply(result, scaling(scale));
}

// The source cube: eight positions, the six face index runs and the six RGB triplets. Winding is
// preserved exactly, including the source's face order.
cabinet_fill_cube_geometry :: (vertices: *[CABINET_CUBE_VERTICES] Cabinet_Vertex) {
    positions: [8][3] float32 = .[
        .[0, 0, 0], .[0, 0, -1], .[0, 1, 0], .[0, 1, -1],
        .[1, 0, 0], .[1, 0, -1], .[1, 1, 0], .[1, 1, -1],
    ];
    indices: [CABINET_CUBE_VERTICES] s32 = .[
        0, 2, 1, 2, 3, 1, // left
        4, 5, 6, 6, 5, 7, // right
        0, 4, 2, 2, 4, 6, // front
        1, 3, 5, 5, 3, 7, // back
        0, 1, 4, 4, 1, 5, // bottom
        2, 6, 3, 3, 6, 7, // top
    ];
    colors: [6][3] u8 = .[
        .[200, 70, 120],
        .[80, 70, 200],
        .[70, 200, 210],
        .[160, 160, 220],
        .[90, 130, 110],
        .[200, 200, 70],
    ];

    for index: 0..CABINET_CUBE_VERTICES - 1 {
        position := positions[indices[index]];
        color := colors[index / 6];
        vertices.*[index].position = position;
        vertices.*[index].color = .[color[0], color[1], color[2], 255];
    }
}

cabinet_add_node :: (scene: *Cabinet_Scene, parent: s32, name: string, logical: bool) -> s32 {
    assert(scene.node_count < MAX_CABINET_NODES);

    node := scene.node_count;
    scene.node_count += 1;
    scene.nodes[node] = .{ parent = parent, name = name, logical = logical };
    scene.local[node] = identity();

    return cast(s32) node;
}

// Adds a leaf node carrying one cube mesh. `logical` makes the node itself selectable.
cabinet_add_mesh :: (scene: *Cabinet_Scene, parent: s32, name: string, local: Mat4,
                     tint: [4] float32, logical := false) -> s32 {
    assert(scene.mesh_count < MAX_CABINET_MESHES);

    node := cabinet_add_node(scene, parent, name, logical);
    scene.local[node] = local;
    scene.meshes[scene.mesh_count] = .{ node = node, tint = tint };
    scene.mesh_count += 1;

    return node;
}

// The exact reference hierarchy and construction order.
cabinet_source_scene :: () -> Cabinet_Scene {
    scene: Cabinet_Scene;
    cabinet_fill_cube_geometry(*scene.vertices);

    root := cabinet_add_node(*scene, -1, "root", false);
    cabinets := cabinet_add_node(*scene, root, "cabinets", false);

    for cabinet_index: 0..CABINET_NUM_CABINETS - 1 {
        cabinet := cabinet_add_node(*scene, cabinets, CABINET_CABINET_NAMES[cabinet_index], true);
        scene.local[cabinet] = cabinet_trs(xyz(cast(float) cabinet_index * CABINET_CABINET_SPACING, 0, 0), 0, xyz(1, 1, 1));

        cabinet_add_mesh(*scene, cabinet, CABINET_BODY_NAMES[cabinet_index],
                         cabinet_trs_rts(xyz(0, 0, 0), xyz(0, 0, 0), CABINET_CABINET_SIZE),
                         cabinet_tint_rgba(0.75, 0.75, 0.75, 1.0));

        for drawer_index: 0..CABINET_DRAWERS_PER_CABINET - 1 {
            drawer := cabinet_add_node(*scene, cabinet, CABINET_DRAWER_NAMES[drawer_index], true);
            scene.local[drawer] = cabinet_trs(xyz(3, cast(float) (drawer_index * CABINET_DRAWER_SPACING + 5), 1), 0, xyz(1, 1, 1));

            cabinet_add_mesh(*scene, drawer, CABINET_DRAWER_MESH_NAMES[drawer_index],
                             cabinet_trs_rts(xyz(0, 0, 0), xyz(0, 0, 0), CABINET_DRAWER_SIZE),
                             cabinet_tint_rgba(1, 1, 1, 1));
            cabinet_add_mesh(*scene, drawer, CABINET_HANDLE_MESH_NAMES[drawer_index],
                             cabinet_trs_rts(CABINET_HANDLE_POSITION, xyz(0, 0, 0), CABINET_HANDLE_SIZE),
                             cabinet_tint_rgba(0.5, 0.5, 0.5, 1));
        }
    }

    cabinet_update_world(*scene);
    return scene;
}

cabinet_update_world :: (scene: *Cabinet_Scene) {
    for node: 0..scene.node_count - 1 {
        parent := scene.nodes[node].parent;
        if parent >= 0 scene.world[node] = multiply(scene.world[parent], scene.local[node]);
        else scene.world[node] = scene.local[node];
    }
}

cabinet_node_has_ancestor :: (scene: Cabinet_Scene, node, ancestor: s32) -> bool {
    current := node;

    while current >= 0 {
        if current == ancestor return true;
        current = scene.nodes[current].parent;
    }

    return false;
}

cabinet_select_node :: (scene: *Cabinet_Scene, node: s32) {
    scene.selected_node = node;
    scene.selected_count = 0;

    if node < 0 return;

    for mesh_index: 0..scene.mesh_count - 1 {
        if !cabinet_node_has_ancestor(scene, scene.meshes[mesh_index].node, node) continue;
        scene.selected_meshes[scene.selected_count] = cast(s32) mesh_index;
        scene.selected_count += 1;
    }
}

// Applies one completed pick. Positive in-range IDs select the hit mesh's nearest logical ancestor;
// zero and out-of-range IDs clear the selection.
cabinet_apply_pick :: (scene: *Cabinet_Scene, id: u32) -> bool {
    previous := scene.selected_node;

    if id == 0 || id > scene.mesh_count {
        cabinet_select_node(scene, -1);
        return previous != scene.selected_node;
    }

    node := scene.meshes[id - 1].node;

    while node >= 0 && !scene.nodes[node].logical node = scene.nodes[node].parent;

    cabinet_select_node(scene, node);
    return previous != scene.selected_node;
}

// The merged world-space bounds of every selected mesh, each taken from the eight source cube
// corners.
cabinet_selected_bounds :: (scene: Cabinet_Scene) -> min_corner: Vector3, max_corner: Vector3, found: bool {
    if scene.selected_count == 0 return;

    min_corner = xyz(1.0e30, 1.0e30, 1.0e30);
    max_corner = xyz(-1.0e30, -1.0e30, -1.0e30);
    found = true;

    for index: 0..scene.selected_count - 1 {
        node := scene.meshes[scene.selected_meshes[index]].node;
        matrix := scene.world[node];

        for corner: 0..7 {
            x := ifx (corner & 1) != 0 then CABINET_CUBE_MAX.x else CABINET_CUBE_MIN.x;
            y := ifx (corner & 2) != 0 then CABINET_CUBE_MAX.y else CABINET_CUBE_MIN.y;
            z := ifx (corner & 4) != 0 then CABINET_CUBE_MAX.z else CABINET_CUBE_MIN.z;
            world := matrix * xyzw(x, y, z, 1.0);

            min_corner.x = min(min_corner.x, world.x);
            min_corner.y = min(min_corner.y, world.y);
            min_corner.z = min(min_corner.z, world.z);
            max_corner.x = max(max_corner.x, world.x);
            max_corner.y = max(max_corner.y, world.y);
            max_corner.z = max(max_corner.z, world.z);
        }
    }
}
