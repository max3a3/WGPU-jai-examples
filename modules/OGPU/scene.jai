// Graph traversal and overridable world updates.
//
// The dispatch reads the node kind and its explicit owner pointer; it never recovers a concrete
// node by offsetting into an embedded base. The visitor returns true to prune that node's children.

Transform_Visitor :: #type (node: *Transform, userdata: *void) -> bool;

// Updates `node` and its descendants. Camera nodes take their override; other nodes use the base.
update_matrix_world :: (node: *Transform, force := false) {
    if !node || !node.initialized return;

    if node.kind == .CAMERA {
        if !node.owner {
            log_error("OGPU: a camera node has no owner");
            transform_update_matrix_world(node, force);
            return;
        }

        update_matrix_world(cast(*Camera) node.owner, force);
        return;
    }

    transform_update_matrix_world(node, force);
}

// Depth-first traversal. `visible_only` prunes an invisible node and its whole subtree; a visitor
// that returns true prunes only that node's children.
traverse :: (node: *Transform, visitor: Transform_Visitor, userdata: *void = null,
             visible_only := false) {
    if !node || !node.initialized return;
    if visible_only && !node.visible return;
    if visitor(node, userdata) return;

    for child: node.children traverse(child, visitor, userdata, visible_only);
}
