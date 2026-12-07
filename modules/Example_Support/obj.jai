// Shared OBJ expansion for the examples: positions, normals and optional texture coordinates.
//
// Faces keep their per-corner indices and triangle fan `(0, i, i + 1)`, then the whole expanded
// vertex array is reversed, matching the reference loaders. A present `vt` index is converted to
// `(u, 1 - v)` once. Positions and normals are required; texture coordinates are optional.
#import "Basic";
#import "Math";
Obj_String :: #import "String";
#import "Extensions/Assets";

Obj_Vertex :: struct {
    position: Vector3;
    normal: Vector3;
    uv: Vector2;
    has_uv: bool;
}

Obj_Mesh :: struct {
    vertices: [..] Obj_Vertex;
    triangle_count: s64;
    face_count: s64;
    position_count: s64;
    normal_count: s64;
    uv_count: s64;
}

// Reads and parses the asset. A missing, empty or malformed file fails with a diagnostic.
load_obj :: (path: string) -> mesh: Obj_Mesh, success: bool {
    bytes, found := load_asset(path);

    if !found {
        log_error("OBJ: could not read '%'", path);
        return .{}, false;
    }

    defer array_free(bytes);

    if bytes.count == 0 {
        log_error("OBJ: '%' is empty", path);
        return .{}, false;
    }

    return parse_obj(bytes);
}

// Parses OBJ bytes without owning them. The expanded vertex array belongs to the caller on success.
parse_obj :: (data: [] u8) -> mesh: Obj_Mesh, success: bool {
    positions: [..] Vector3;
    uvs: [..] Vector2;
    normals: [..] Vector3;
    corners: [..] Obj_Vertex;

    defer {
        array_free(positions);
        array_free(uvs);
        array_free(normals);
        array_free(corners);
    }

    lines := Obj_String.split(cast(string) data, "\n");
    defer array_free(lines);

    for raw_line, line_index: lines {
        line_number := line_index + 1;
        line := Obj_String.trim(raw_line);

        if line.count == 0 continue;
        if line[0] == #char "#" continue;

        if Obj_String.begins_with(line, "v ") {
            value, parsed := obj_parse_vec3(Obj_String.slice(line, 2, line.count - 2));
            if !parsed { return obj_parse_fail(*mesh, line_number, "position", line); }
            array_add(*positions, value);
        } else if Obj_String.begins_with(line, "vt ") {
            value, parsed := obj_parse_vec2(Obj_String.slice(line, 3, line.count - 3));
            if !parsed { return obj_parse_fail(*mesh, line_number, "texture coordinate", line); }
            array_add(*uvs, value);
        } else if Obj_String.begins_with(line, "vn ") {
            value, parsed := obj_parse_vec3(Obj_String.slice(line, 3, line.count - 3));
            if !parsed || length(value) == 0 { return obj_parse_fail(*mesh, line_number, "normal", line); }
            array_add(*normals, value);
        } else if Obj_String.begins_with(line, "f ") {
            if !obj_parse_face(*mesh, Obj_String.slice(line, 2, line.count - 2), positions,
                               uvs, normals, line_number, *corners) {
                array_reset(*mesh.vertices);
                return .{}, false;
            }
        }

        // `mtllib`, `usemtl`, `o`, `s` and other records carry nothing this loader uses.
    }

    mesh.position_count = positions.count;
    mesh.normal_count = normals.count;
    mesh.uv_count = uvs.count;

    if mesh.vertices.count == 0 {
        log_error("OBJ: the file has no faces");
        return .{}, false;
    }

    obj_reverse_vertices(mesh.vertices);
    mesh.triangle_count = mesh.vertices.count / 3;

    return mesh, true;
}

#scope_module

obj_parse_face :: (mesh: *Obj_Mesh, text: string, positions: [] Vector3, uvs: [] Vector2,
                   normals: [] Vector3, line_number: s64, corners: *[..] Obj_Vertex) -> bool {
    tokens := Obj_String.split(text, " ");
    defer array_free(tokens);

    array_resize(corners, 0);

    for token: tokens {
        if token.count == 0 continue;

        corner, parsed := obj_parse_corner(token, positions, uvs, normals, line_number);
        if !parsed return false;

        array_add(corners, corner);
    }

    if corners.count < 3 {
        log_error("OBJ: line %: a face needs at least three corners, got %", line_number, corners.count);
        return false;
    }

    for corner_index: 1 .. corners.count - 2 {
        array_add(*mesh.vertices, corners.*[0]);
        array_add(*mesh.vertices, corners.*[corner_index]);
        array_add(*mesh.vertices, corners.*[corner_index + 1]);
    }

    mesh.face_count += 1;
    return true;
}

// One `v/vt/vn` or `v//vn` corner. The texture coordinate is optional; position and normal
// indices are required.
obj_parse_corner :: (token: string, positions: [] Vector3, uvs: [] Vector2,
                     normals: [] Vector3, line_number: s64) -> vertex: Obj_Vertex, success: bool {
    slash := #char "/";
    first := Obj_String.find_index_from_left(token, slash);
    second := Obj_String.find_index_from_left(token, slash, first + 1);

    if first <= 0 || second < 0 || second == token.count - 1 ||
       Obj_String.find_index_from_left(token, slash, second + 1) >= 0 {
        log_error("OBJ: line %: face corner '%' is not v/vt/vn or v//vn", line_number, token);
        return .{}, false;
    }

    position_index, position_ok := obj_parse_index(Obj_String.slice(token, 0, first));
    normal_start := second + 1;
    normal_index, normal_ok := obj_parse_index(Obj_String.slice(token, normal_start, token.count - normal_start));

    resolved_position: s64;
    resolved_normal: s64;

    if !position_ok || !obj_resolve_index(position_index, positions.count, *resolved_position) ||
       !normal_ok || !obj_resolve_index(normal_index, normals.count, *resolved_normal) {
        log_error("OBJ: line %: face corner '%' has no usable position or normal index", line_number, token);
        return .{}, false;
    }

    vertex.position = positions[resolved_position];
    vertex.normal = normals[resolved_normal];

    uv_count := second - first - 1;
    if uv_count > 0 {
        uv_index, uv_ok := obj_parse_index(Obj_String.slice(token, first + 1, uv_count));
        resolved_uv: s64;

        if !uv_ok || !obj_resolve_index(uv_index, uvs.count, *resolved_uv) {
            log_error("OBJ: line %: face corner '%' has no usable texture coordinate index", line_number, token);
            return .{}, false;
        }

        uv := uvs[resolved_uv];
        vertex.uv = .{ uv.x, 1.0 - uv.y };
        vertex.has_uv = true;
    }

    return vertex, true;
}

obj_parse_vec2 :: (text: string) -> value: Vector2, success: bool {
    s := Obj_String.trim(text);

    u, u_ok, rest := Obj_String.string_to_float(s);
    if !u_ok return .{}, false;

    v, v_ok, _ := Obj_String.string_to_float(rest);
    if !v_ok || !is_finite(u) || !is_finite(v) return .{}, false;

    return .{ u, v }, true;
}

obj_parse_vec3 :: (text: string) -> value: Vector3, success: bool {
    s := Obj_String.trim(text);

    x, x_ok, rest := Obj_String.string_to_float(s);
    if !x_ok return .{}, false;

    y, y_ok, after_y := Obj_String.string_to_float(rest);
    if !y_ok return .{}, false;

    z, z_ok, _ := Obj_String.string_to_float(after_y);
    if !z_ok return .{}, false;

    if !is_finite(x) || !is_finite(y) || !is_finite(z) return .{}, false;

    return xyz(x, y, z), true;
}

obj_parse_index :: (text: string) -> value: s64, success: bool {
    s := Obj_String.trim(text);
    parsed, ok, rest := Obj_String.string_to_int(s, 10, s64);

    if !ok || rest.count != 0 return 0, false;

    return parsed, true;
}

// OBJ indices are one-based and negative indices count from the end. Zero is never valid.
obj_resolve_index :: (index, count: s64, resolved: *s64) -> bool {
    if index == 0 return false;

    value := index;

    if value < 0 value += count;
    else value -= 1;

    if value < 0 || value >= count return false;

    resolved.* = value;
    return true;
}

obj_reverse_vertices :: (vertices: [] Obj_Vertex) {
    left := 0;
    right := vertices.count - 1;

    while left < right {
        vertex := vertices[left];
        vertices[left] = vertices[right];
        vertices[right] = vertex;
        left += 1;
        right -= 1;
    }
}

#scope_file

obj_parse_fail :: (mesh: *Obj_Mesh, line_number: s64, what: string, line: string) -> result: Obj_Mesh, success: bool {
    log_error("OBJ: line %: malformed %: '%'", line_number, what, line);
    array_reset(*mesh.vertices);
    return .{}, false;
}
