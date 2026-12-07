// CPU-side checks and pixel statistics for the phong-reflection smoke test. Loaded after
// `phong.jai` and `smoke_support.jai`.
#import "Basic";
#import "Math";

// CPU loader checks. The asset is read through `load_phong_object`, so the executable-relative
// fallback is what must find `assets/phong/teapot.obj` when this runs from the repository root.
smoke_model_checks :: (checks: *s64, failures: *s64) -> bool {
    mesh, loaded := load_phong_object(PHONG_MODEL_PATH);

    check(checks, failures, loaded, "could not load the model from %", PHONG_MODEL_PATH);

    if !loaded return false;

    defer array_free(mesh.vertices);

    check(checks, failures, mesh.position_count == 3241, "the asset has % positions", mesh.position_count);
    check(checks, failures, mesh.normal_count == 6518, "the asset has % normals", mesh.normal_count);
    check(checks, failures, mesh.face_count == 3464, "the asset has % faces", mesh.face_count);
    check(checks, failures, mesh.triangle_count == 6320, "the asset expands to % triangles", mesh.triangle_count);
    check(checks, failures, mesh.vertices.count == 18960, "the asset expands to % vertices", mesh.vertices.count);

    info := cast(*Type_Info_Struct) type_info(Phong_Vertex);
    check(checks, failures, info.runtime_size == 24 && info.members[0].offset_in_bytes == 0 &&
                           info.members[1].offset_in_bytes == 12,
          "the vertex type is not two vec3s at offsets 0 and 12 with a 24-byte stride");

    // The first face is the quad `1/1/1 2/2/2 3/3/3 4/4/4`. After the fan and the full reverse,
    // the last six vertices are `v4,v3,v1,v3,v2,v1` with each corner's own normal.
    if mesh.vertices.count == 18960 {
        expected_positions: [6] Vector3;
        expected_positions = .[
            xyz(-0.000000, 2.435440, -1.385930),
            xyz(0.227403, 2.435440, -1.368070),
            xyz(-0.000000, 2.400000, -1.400000),
            xyz(0.227403, 2.435440, -1.368070),
            xyz(0.229712, 2.400000, -1.381970),
            xyz(-0.000000, 2.400000, -1.400000),
        ];
        expected_normals: [6] Vector3;
        expected_normals = .[
            xyz(-0.0000, -0.2840, 0.9588),
            xyz(-0.1503, -0.2842, 0.9469),
            xyz(-0.0000, -0.3691, 0.9294),
            xyz(-0.1503, -0.2842, 0.9469),
            xyz(-0.1457, -0.3693, 0.9178),
            xyz(-0.0000, -0.3691, 0.9294),
        ];

        mismatches: s64;

        for offset: 0..5 {
            vertex := mesh.vertices[mesh.vertices.count - 6 + offset];

            if !phong_vec3_close(vertex.modelPosition, expected_positions[offset], 0.0001) ||
               !phong_vec3_close(vertex.modelNormal, expected_normals[offset], 0.0001) {
                mismatches += 1;
            }
        }

        check(checks, failures, mismatches == 0,
              "% of the last six vertices do not pair the first face's reversed positions and normals",
              mismatches);

        // The reversal flips the first triangle's winding: its geometric normal is the negation of
        // the original corner order's.
        first := mesh.vertices[mesh.vertices.count - 1].modelPosition;
        second := mesh.vertices[mesh.vertices.count - 2].modelPosition;
        third := mesh.vertices[mesh.vertices.count - 3].modelPosition;

        original_cross := cross(xyz(0.229712, 2.400000, -1.381970) - xyz(-0.000000, 2.400000, -1.400000),
                                xyz(0.227403, 2.435440, -1.368070) - xyz(-0.000000, 2.400000, -1.400000));
        reversed_cross := cross(second - third, first - third);

        check(checks, failures, dot(normalize(original_cross), normalize(reversed_cross)) < -0.999,
              "the last triangle does not have the reversed winding of the first face");
    }

    // `v//vn` corners, negative-relative indices and a single triangle.
    relative := "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf -3//-1 -2//-1 -1//-1\n";
    relative_mesh, relative_ok := parse_phong_obj(cast([] u8) relative);
    defer array_free(relative_mesh.vertices);

    check(checks, failures, relative_ok && relative_mesh.vertices.count == 3 &&
                           relative_mesh.triangle_count == 1,
          "the negative-relative `v//vn` fixture did not parse to one triangle");

    if relative_ok && relative_mesh.vertices.count == 3 {
        check(checks, failures, phong_vec3_close(relative_mesh.vertices[2].modelNormal, xyz(0, 0, 1), 0.0001),
              "the `v//vn` fixture lost its normal");
    }

    // Malformed geometry fails with a diagnostic and no partial output. These error lines are
    // expected; the checks below assert the rejection.
    malformed_face := "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n";
    malformed_mesh, malformed_ok := parse_phong_obj(cast([] u8) malformed_face);
    check(checks, failures, !malformed_ok && malformed_mesh.vertices.count == 0,
          "a two-corner face was not rejected");

    bad_normal := "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//3 2//3 3//3\n";
    bad_mesh, bad_ok := parse_phong_obj(cast([] u8) bad_normal);
    check(checks, failures, !bad_ok && bad_mesh.vertices.count == 0,
          "an out-of-range normal index was not rejected");

    _, missing_ok := load_phong_object("assets/phong/does-not-exist.obj");
    check(checks, failures, !missing_ok, "a missing asset did not fail the load");

    return true;
}

// Exercises the same pipeline replacement and draw-state rebinding used by surface-format recovery.
// The offscreen colour target is not redrawn with the rebuilt format; native surface loss itself
// cannot be triggered by the smoke.
smoke_pipeline_rebuild :: (root: *tgpu.Root, scene: *Phong_Scene, checks: *s64, failures: *s64) {
    mesh_record := scene.mesh.record;
    camera_record := scene.camera.buffer.record;
    lighting_record := scene.lighting.buffer.record;
    layout_record := scene.layout.record;
    group_record := scene.group.group_record;

    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    tgpu.release(*scene.pipeline);
    scene.format = .BGRA8Unorm;
    rebuilt, created := create_phong_pipeline(root, scene);
    check(checks, failures, created && rebuilt.pipeline != null && rebuilt.color_format == .BGRA8Unorm,
          "the format-rebuild pipeline was not created for BGRA8Unorm");

    if created {
        check(checks, failures, scene.mesh.record == mesh_record &&
                               scene.camera.buffer.record == camera_record &&
                               scene.lighting.buffer.record == lighting_record &&
                               scene.layout.record == layout_record &&
                               scene.group.group_record == group_record,
              "format rebuild replaced a scene resource instead of reusing it");

        if use_phong_pipeline(scene, rebuilt) {
            check(checks, failures, scene.state.pipeline.pipeline == rebuilt.pipeline,
                  "format rebuild did not rebind the prepared draw state");
        } else {
            check(checks, failures, false, "format rebuild could not rebind the draw state");
        }

        tgpu.release(*scene.pipeline);
    }

    #if tgpu.LEDGER_DEBUG {
        after := tgpu.rootLiveCount(root);
        check(checks, failures, after == before - 1,
              "format rebuild left % live records, expected % after replacing one pipeline", after, before - 1);
    }
}

smoke_lighting_defaults :: (checks: *s64, failures: *s64) {
    light := initial_lighting();
    record := light_record();

    check(checks, failures, record.stride == 64 && size_of(Light_Data) == 64 &&
                           tgpu.uniformRecordMatches(record, Light_Data),
          "the lighting record is not the reference's 64-byte layout");
    check(checks, failures, record.fields[0].offset == 0 && record.fields[1].offset == 16 &&
                           record.fields[2].offset == 32 && record.fields[3].offset == 44 &&
                           record.fields[4].offset == 48,
          "the named lighting fields have the wrong offsets");
    check(checks, failures, near_float(light.light_color[0], 0.8, 0.0001) &&
                           near_float(light.light_color[1], 0.8, 0.0001) &&
                           near_float(light.light_color[2], 0.8, 0.0001) &&
                           near_float(light.specular_exponent, 8, 0.0001),
          "the light colour or exponent is not the reference default");
    check(checks, failures, near_float(light.light_direction[0], 0, 0.0001) &&
                           near_float(light.light_direction[1], 7, 0.0001) &&
                           near_float(light.light_direction[2], -7, 0.0001),
          "the light direction is not the reference default");
    check(checks, failures, near_float(light.ambient_color[0], 1, 0.0001) &&
                           near_float(light.ambient_color[1], 0.7, 0.0001) &&
                           near_float(light.ambient_color[2], 0, 0.0001) &&
                           near_float(light.ambient_strength, 0.5, 0.0001),
          "the ambient colour or strength is not the reference default");
}

write_smoke_png :: (checks: *s64, failures: *s64, path: string, pixels: [] u8,
                    width, height: s32) {
    if pixels.count != width * height * 4 {
        check(checks, failures, false, "cannot write % from % pixels", path, pixels.count);
        return;
    }

    image := Image.{ width = width, height = height, format = .RGBA8, pixels = pixels };
    png := encode_png(image);
    defer array_free(png);

    check(checks, failures, write_entire_file(path, png.data, png.count),
          "could not write %", path);
}

// Pixels that are not the clear colour, and the brightness range over them.
frame_stats :: (pixels: [] u8, width, height: s32) -> covered: s64, min_brightness: s64, max_brightness: s64 {
    min_brightness = 100_000;

    for pixel_index: 0..cast(s64) width * cast(s64) height - 1 {
        base := pixel_index * 4;

        if pixel_near(pixels, base, BACKGROUND_RGB, 2) continue;

        brightness := cast(s64) pixels[base] + cast(s64) pixels[base + 1] + cast(s64) pixels[base + 2];
        covered += 1;

        if brightness < min_brightness min_brightness = brightness;
        if brightness > max_brightness max_brightness = brightness;
    }

    if covered == 0 min_brightness = 0;

    return covered, min_brightness, max_brightness;
}

// The number of pixels where the two frames differ by more than `tolerance` in any channel.
frames_differ :: (a, b: [] u8, tolerance: s32) -> s64 {
    if a.count != b.count return -1;

    differing: s64;

    for index: 0..a.count - 1 {
        if near(cast(s64) a[index], cast(s64) b[index], cast(s64) tolerance) continue;

        differing += 1;
    }

    return differing;
}

phong_vec3_close :: (a, b: Vector3, tolerance: float) -> bool {
    return abs(a.x - b.x) <= tolerance && abs(a.y - b.y) <= tolerance && abs(a.z - b.z) <= tolerance;
}

near_float :: (value, expected, tolerance: float) -> bool {
    return abs(value - expected) <= tolerance;
}
