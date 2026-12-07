// CPU checks for the point-light example: box winding and normals, index ranges, matrix columns,
// animated poses, shadow matrices and the PCF disk. Loaded after `geometry.jai`.
#import "Basic";
#import "Math";
#import "WGPU_Matrix";

point_light_cpu_checks :: (checks: *s64, failures: *s64) -> bool {
    geometry := point_light_box_geometry();

    check(checks, failures, geometry.vertex_count == POINT_LIGHT_CUBE_VERTEX_COUNT &&
                           geometry.index_count == POINT_LIGHT_CUBE_INDEX_COUNT,
          "the box has % vertices and % indices", geometry.vertex_count, geometry.index_count);

    // Every index names one of the 24 vertices.
    bad_index: s64;

    for index: geometry.indices {
        if index >= POINT_LIGHT_CUBE_VERTEX_COUNT bad_index += 1;
    }

    check(checks, failures, bad_index == 0, "% indices are out of range", bad_index);

    // Four vertices per face share the face normal. The reference emitter does not cull, and its
    // +Y and -Y faces wind inward; keep those signs so a changed emitter is noticed.
    expected_winding: [6] float32 = .[1, 1, -1, -1, 1, 1];
    bad_winding: s64;
    bad_normal: s64;

    for face: 0..5 {
        base := face * 4;
        normal := point_light_vec3(geometry.vertices[base].normal);

        for vertex_index: base..base + 3 {
            vertex_normal := point_light_vec3(geometry.vertices[vertex_index].normal);

            if !point_light_vec3_close(vertex_normal, normal, 0.0001) ||
               length(normal - vertex_normal) > 0.0001 {
                bad_normal += 1;
            }
        }

        for triangle: 0..1 {
            i0 := geometry.indices[face * 6 + triangle * 3];
            i1 := geometry.indices[face * 6 + triangle * 3 + 1];
            i2 := geometry.indices[face * 6 + triangle * 3 + 2];

            p0 := point_light_vec3(geometry.vertices[i0].position);
            p1 := point_light_vec3(geometry.vertices[i1].position);
            p2 := point_light_vec3(geometry.vertices[i2].position);
            facing := cross(p1 - p0, p2 - p0);

            if dot(facing, normal) * expected_winding[face] <= 0.0001 bad_winding += 1;
        }
    }

    check(checks, failures, bad_normal == 0, "% vertex normals do not match their face", bad_normal);
    check(checks, failures, bad_winding == 0,
          "% triangles do not match the reference winding per face", bad_winding);

    // Eight distinct corner positions.
    corners: [8] Vector3;
    corner_count: s64;

    for vertex: geometry.vertices {
        position := point_light_vec3(vertex.position);
        found := false;

        for existing: 0..corner_count - 1 {
            if point_light_vec3_close(corners[existing], position, 0.0001) found = true;
        }

        if !found && corner_count < 8 {
            corners[corner_count] = position;
            corner_count += 1;
        }
    }

    check(checks, failures, corner_count == 8, "the box has % distinct corners", corner_count);

    // Instance records are four columns at 0, 16, 32 and 48, with the translation in the fourth.
    info := cast(*Type_Info_Struct) type_info(Point_Light_Instance);
    check(checks, failures, info.runtime_size == 64 && info.members[0].offset_in_bytes == 0 &&
                           info.members[1].offset_in_bytes == 16 &&
                           info.members[2].offset_in_bytes == 32 &&
                           info.members[3].offset_in_bytes == 48,
          "the instance record is not four vec4f columns at a 64-byte stride");

    translated := point_light_instance(translation(xyz(1, 2, 3)));
    check(checks, failures, translated.column4[0] == 1 && translated.column4[1] == 2 &&
                           translated.column4[2] == 3 && translated.column4[3] == 1,
          "the instance translation is not in the fourth column");

    rotated := point_light_instance(rotationZ(PI / 2));
    check(checks, failures, point_light_float_close(rotated.column1[0], 0, 0.0001) &&
                           point_light_float_close(rotated.column1[1], 1, 0.0001),
          "the instance columns are not `Mat4.values` in column order");

    // Animated poses follow the reference formulas.
    boxes := point_light_initial_boxes();
    point_light_update_boxes(*boxes, 0.0);

    check(checks, failures, point_light_vec3_close(boxes[POINT_LIGHT_STATIC_CUBES].position,
                                                   xyz(4, 2, 0), 0.0001) &&
                           point_light_vec3_close(boxes[POINT_LIGHT_STATIC_CUBES].rotation,
                                                  xyz(0, 0, 0), 0.0001),
          "the first orbiting cube is not at (4, 2, 0) at time 0");

    point_light_update_boxes(*boxes, 1.0);
    expected_radius := 4.0 + sin(2.0) * 0.5;
    expected_position := xyz(cos(0.5) * expected_radius,
                             2.0 + sin(1.5) * 1.5,
                             sin(0.5) * expected_radius);

    check(checks, failures, point_light_vec3_close(boxes[POINT_LIGHT_STATIC_CUBES].position,
                                                   expected_position, 0.0001) &&
                           point_light_vec3_close(boxes[POINT_LIGHT_STATIC_CUBES].rotation,
                                                  xyz(1, 0.5, 0), 0.0001),
          "the orbiting cube does not follow the reference animation at time 1");

    // Shadow matrices: all six axes land at clip centre, every up lands above it, and the six
    // matrices differ.
    light := point_light_position();
    faces := point_light_faces();
    matrices := point_light_shadow_matrices(light);
    axis_errors: s64;
    up_errors: s64;

    for index: 0..5 {
        centre := light + faces[index].direction;
        clip := matrices[index] * xyzw(centre.x, centre.y, centre.z, 1.0);

        if clip.w <= 0 || abs(clip.x / clip.w) > 0.001 || abs(clip.y / clip.w) > 0.001 ||
           clip.z / clip.w < 0 || clip.z / clip.w > 1 {
            axis_errors += 1;
        }

        offset := centre + faces[index].up * 0.5;
        up_clip := matrices[index] * xyzw(offset.x, offset.y, offset.z, 1.0);

        if up_clip.w <= 0 || up_clip.y / up_clip.w < 0.1 up_errors += 1;
    }

    check(checks, failures, axis_errors == 0, "% face axes do not project to clip centre", axis_errors);
    check(checks, failures, up_errors == 0, "% face up vectors do not project above the centre", up_errors);

    identical: s64;

    for a: 0..5 {
        for b: a + 1..5 {
            same := true;

            for element: 0..15 {
                if matrices[a].values[element] != matrices[b].values[element] same = false;
            }

            if same identical += 1;
        }
    }

    check(checks, failures, identical == 0, "% face matrices are identical", identical);

    // The PCF disk: sample 0 at the centre, radii sqrt(i / 32) and golden-angle increments.
    samples := point_light_pcf_samples();
    disk_errors: s64;

    for index: 0..POINT_LIGHT_PCF_SAMPLES - 1 {
        length_xy := sqrt(samples[index][0] * samples[index][0] +
                          samples[index][1] * samples[index][1]);
        expected := sqrt(cast(float) index / cast(float) POINT_LIGHT_PCF_SAMPLES);

        if abs(length_xy - expected) > 0.0001 disk_errors += 1;

        if index > 0 {
            expected_angle := cast(float) index * cast(float) 2.3999632;
            actual_angle := atan2(samples[index][1], samples[index][0]);
            difference := actual_angle - expected_angle;
            while difference > PI difference -= 2.0 * PI;
            while difference < -PI difference += 2.0 * PI;

            if abs(difference) > 0.0001 disk_errors += 1;
        }
    }

    check(checks, failures, disk_errors == 0, "% PCF samples differ from the golden-angle disk",
          disk_errors);

    return failures.* == 0;
}

#scope_module

check :: (checks: *s64, failures: *s64, ok: bool, message: string, args: ..Any) {
    checks.* += 1;

    if ok return;

    failures.* += 1;
    print("FAIL: %\n", tprint(message, ..args));
}

point_light_vec3 :: (values: [3] float32) -> Vector3 {
    return xyz(values[0], values[1], values[2]);
}

point_light_vec3_close :: (a, b: Vector3, tolerance: float) -> bool {
    return abs(a.x - b.x) <= tolerance && abs(a.y - b.y) <= tolerance && abs(a.z - b.z) <= tolerance;
}

point_light_float_close :: (a, b, tolerance: float) -> bool {
    return abs(a - b) <= tolerance;
}
