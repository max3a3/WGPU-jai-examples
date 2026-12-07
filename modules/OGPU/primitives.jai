// Box, sphere, plane and quad vertex generators, ported from webgpu-utils' primitives.
//
// Defaults match upstream: sphere 24 x 12 subdivisions, box edge 1, plane/quad size 2. All are
// non-interleaved and supply position, normal and texcoord at locations 0, 1 and 2; the box gives
// each face its own four vertices so face normals stay distinct.

create_sphere :: (gpu: *GPU_Context, options := Sphere_Options.{}) -> geometry: Geometry, success: bool {
    if options.subdivisions_axis <= 0 || options.subdivisions_height <= 0 {
        log_error("OGPU: sphere subdivisions must be positive");
        return .{}, false;
    }

    if options.radius <= 0.0 {
        log_error("OGPU: the sphere radius must be positive");
        return .{}, false;
    }

    axis := options.subdivisions_axis;
    height := options.subdivisions_height;
    vertices := (axis + 1) * (height + 1);

    if vertices > 65535 {
        log_error("OGPU: the sphere needs % vertices; u16 indices support 65536", vertices);
        return .{}, false;
    }

    positions: [..] float;
    normals: [..] float;
    texcoords: [..] float;
    indices: [..] u16;
    defer array_free(positions);
    defer array_free(normals);
    defer array_free(texcoords);
    defer array_free(indices);

    lat_range := options.end_latitude_radians - options.start_latitude_radians;
    long_range := options.end_longitude_radians - options.start_longitude_radians;

    for y: 0..height {
        for x: 0..axis {
            u := cast(float) x / cast(float) axis;
            v := cast(float) y / cast(float) height;
            theta := long_range * u + options.start_longitude_radians;
            phi := lat_range * v + options.start_latitude_radians;
            sin_theta := sin(theta);
            cos_theta := cos(theta);
            sin_phi := sin(phi);
            cos_phi := cos(phi);
            ux := cos_theta * sin_phi;
            uy := cos_phi;
            uz := sin_theta * sin_phi;

            array_add(*positions, options.radius * ux);
            array_add(*positions, options.radius * uy);
            array_add(*positions, options.radius * uz);
            array_add(*normals, ux);
            array_add(*normals, uy);
            array_add(*normals, uz);
            array_add(*texcoords, 1.0 - u);
            array_add(*texcoords, v);
        }
    }

    verts_around := axis + 1;

    for x: 0..axis - 1 {
        for y: 0..height - 1 {
            base := y * verts_around + x;
            next_row := (y + 1) * verts_around + x;

            array_add(*indices, cast(u16) base);
            array_add(*indices, cast(u16) (base + 1));
            array_add(*indices, cast(u16) next_row);

            array_add(*indices, cast(u16) next_row);
            array_add(*indices, cast(u16) (base + 1));
            array_add(*indices, cast(u16) (next_row + 1));
        }
    }

    expected_degenerate: s64 = -1;
    if options.start_latitude_radians == 0 && options.end_latitude_radians == PI
        expected_degenerate = axis * 2;
    assert(primitive_winding_valid(positions, normals, indices, expected_degenerate), "sphere winding disagrees with normals");
    geometry, success = create_geometry(gpu, .[
        .{ location = 0, format = .Float32x3, components = 3, data = float_bytes(positions) },
        .{ location = 1, format = .Float32x3, components = 3, data = float_bytes(normals) },
        .{ location = 2, format = .Float32x2, components = 2, data = float_bytes(texcoords) },
    ], indices);

    if !success return .{}, false;

    geometry.primitive_kind = .SPHERE;
    geometry.sphere_options = options;

    return geometry, true;
}

create_box :: (gpu: *GPU_Context, options := Box_Options.{}) -> geometry: Geometry, success: bool {
    if options.size <= 0.0 {
        log_error("OGPU: the box size must be positive");
        return .{}, false;
    }

    half := options.size * 0.5;

    corners: [8][3] float = .[
        float.[-half, -half, -half],
        float.[+half, -half, -half],
        float.[-half, +half, -half],
        float.[+half, +half, -half],
        float.[-half, -half, +half],
        float.[+half, -half, +half],
        float.[-half, +half, +half],
        float.[+half, +half, +half],
    ];

    face_normals: [6][3] float = .[
        float.[+1, +0, +0],
        float.[-1, +0, +0],
        float.[+0, +1, +0],
        float.[+0, -1, +0],
        float.[+0, +0, +1],
        float.[+0, +0, -1],
    ];

    face_corners: [6][4] s32 = .[
        s32.[3, 7, 5, 1],
        s32.[6, 2, 0, 4],
        s32.[6, 7, 3, 2],
        s32.[0, 1, 5, 4],
        s32.[7, 6, 4, 5],
        s32.[2, 3, 1, 0],
    ];

    face_uvs: [4][2] float = .[
        float.[1, 0],
        float.[0, 0],
        float.[0, 1],
        float.[1, 1],
    ];

    positions: [..] float;
    normals: [..] float;
    texcoords: [..] float;
    indices: [..] u16;
    defer array_free(positions);
    defer array_free(normals);
    defer array_free(texcoords);
    defer array_free(indices);

    for face: 0..5 {
        for vertex: 0..3 {
            corner := corners[face_corners[face][vertex]];
            array_add(*positions, corner[0]);
            array_add(*positions, corner[1]);
            array_add(*positions, corner[2]);
            array_add(*normals, face_normals[face][0]);
            array_add(*normals, face_normals[face][1]);
            array_add(*normals, face_normals[face][2]);
            array_add(*texcoords, face_uvs[vertex][0]);
            array_add(*texcoords, face_uvs[vertex][1]);
        }

        offset := cast(u16) (face * 4);
        array_add(*indices, offset);
        array_add(*indices, offset + 1);
        array_add(*indices, offset + 2);
        array_add(*indices, offset);
        array_add(*indices, offset + 2);
        array_add(*indices, offset + 3);
    }

    assert(primitive_winding_valid(positions, normals, indices, 0), "box winding disagrees with normals");

    sources: [..] Geometry_Attribute_Source;
    defer array_free(sources);
    array_add(*sources, .{ location = 0, format = .Float32x3, components = 3, data = float_bytes(positions) });
    array_add(*sources, .{ location = 1, format = .Float32x3, components = 3, data = float_bytes(normals) });
    array_add(*sources, .{ location = 2, format = .Float32x2, components = 2, data = float_bytes(texcoords) });
    for attribute: options.instance_attributes {
        added := attribute;
        added.step_mode = .Instance;
        array_add(*sources, added);
    }

    geometry, success = create_geometry(gpu, sources, indices);

    if !success return .{}, false;

    geometry.primitive_kind = .BOX;
    geometry.box_options = options;

    return geometry, true;
}

Quad_Options :: struct {
    size := 2.0;
}

Plane_Options :: struct {
    width := 1.0;
    depth := 1.0;
    subdivisions_width := 1;
    subdivisions_depth := 1;
}

// A centered XY quad at z = 0 with upstream vertices, +Z normals, UVs and six indices. Positions
// are expanded to three components from the upstream two.
create_quad :: (gpu: *GPU_Context, options := Quad_Options.{}) -> geometry: Geometry, success: bool {
    if options.size <= 0.0 {
        log_error("OGPU: the quad size must be positive");
        return .{}, false;
    }

    half := options.size * 0.5;

    positions := float.[-half, -half, 0, half, -half, 0, -half, half, 0, half, half, 0];
    normals := float.[0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
    texcoords := float.[0, 0, 1, 0, 0, 1, 1, 1];
    indices := u16.[0, 1, 2, 2, 1, 3];

    assert(primitive_winding_valid(positions, normals, indices, 0), "quad winding disagrees with normals");

    geometry, success = create_geometry(gpu, .[
        .{ location = 0, format = .Float32x3, components = 3, data = float_bytes(positions) },
        .{ location = 1, format = .Float32x3, components = 3, data = float_bytes(normals) },
        .{ location = 2, format = .Float32x2, components = 2, data = float_bytes(texcoords) },
    ], indices);

    if !success return .{}, false;

    geometry.primitive_kind = .QUAD;
    return geometry, true;
}

// An XZ plane with upstream positions, +Y normals, UVs and quad winding.
create_plane :: (gpu: *GPU_Context, options := Plane_Options.{}) -> geometry: Geometry, success: bool {
    if options.width <= 0.0 || options.depth <= 0.0 {
        log_error("OGPU: the plane width and depth must be positive");
        return .{}, false;
    }

    if options.subdivisions_width <= 0 || options.subdivisions_depth <= 0 {
        log_error("OGPU: plane subdivisions must be positive");
        return .{}, false;
    }

    positions: [..] float;
    normals: [..] float;
    texcoords: [..] float;
    indices: [..] u16;
    defer array_free(positions);
    defer array_free(normals);
    defer array_free(texcoords);
    defer array_free(indices);

    for z: 0..options.subdivisions_depth {
        for x: 0..options.subdivisions_width {
            u := cast(float) x / cast(float) options.subdivisions_width;
            v := cast(float) z / cast(float) options.subdivisions_depth;
            array_add(*positions, options.width * u - options.width * 0.5);
            array_add(*positions, 0.0);
            array_add(*positions, options.depth * v - options.depth * 0.5);
            array_add(*normals, 0.0);
            array_add(*normals, 1.0);
            array_add(*normals, 0.0);
            array_add(*texcoords, u);
            array_add(*texcoords, v);
        }
    }

    across := options.subdivisions_width + 1;

    for z: 0..options.subdivisions_depth - 1 {
        for x: 0..options.subdivisions_width - 1 {
            array_add(*indices, cast(u16) (z * across + x));
            array_add(*indices, cast(u16) ((z + 1) * across + x));
            array_add(*indices, cast(u16) (z * across + x + 1));

            array_add(*indices, cast(u16) ((z + 1) * across + x));
            array_add(*indices, cast(u16) ((z + 1) * across + x + 1));
            array_add(*indices, cast(u16) (z * across + x + 1));
        }
    }

    assert(primitive_winding_valid(positions, normals, indices, 0), "plane winding disagrees with normals");

    geometry, success = create_geometry(gpu, .[
        .{ location = 0, format = .Float32x3, components = 3, data = float_bytes(positions) },
        .{ location = 1, format = .Float32x3, components = 3, data = float_bytes(normals) },
        .{ location = 2, format = .Float32x2, components = 2, data = float_bytes(texcoords) },
    ], indices);

    if !success return .{}, false;

    geometry.primitive_kind = .PLANE;

    return geometry, true;
}

#scope_file

// Pole triangles have zero area; every other triangle must face its stored outward normal.
primitive_winding_valid :: (positions, normals: [] float, indices: [] u16, expected_degenerate: s64) -> bool {
    nondegenerate, degenerate: s64;
    for triangle: 0..indices.count / 3 - 1 {
        corners: [3] Vec3;
        normal: Vec3;
        for corner: 0..2 {
            base := cast(s64) indices[triangle * 3 + corner] * 3;
            corners[corner] = .{ positions[base], positions[base + 1], positions[base + 2] };
            normal += Vec3.{ normals[base], normals[base + 1], normals[base + 2] };
        }
        area := cross_product(corners[1] - corners[0], corners[2] - corners[0]);
        radius_squared := max(length_squared(corners[0]), max(length_squared(corners[1]), length_squared(corners[2])));
        // sin(PI) is not exactly zero in f32: classify pole slivers relative to primitive size.
        if length_squared(area) <= radius_squared * radius_squared * 1.0e-12 {
            degenerate += 1;
            continue;
        }
        if dot_product(area, normal) <= 0 return false;
        nondegenerate += 1;
    }
    return nondegenerate > 0 && (expected_degenerate < 0 || degenerate == expected_degenerate);
}

float_bytes :: (values: [] float) -> [] u8 {
    bytes: [] u8;
    bytes.data = cast(*u8) values.data;
    bytes.count = values.count * 4;

    return bytes;
}
