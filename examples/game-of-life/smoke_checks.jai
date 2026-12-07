// Deterministic CPU/GPU parity, brush/queue-order, presentation and ledger checks.

gol_smoke_checks :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                     scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    baseline := gol_smoke_live_count(root);

    // Same resource footprint as the standalone client: four uniforms, two packed textures, two
    // shared layouts, four groups and four pipelines. No data buffers or uploads.
    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root, .BUFFER) == 4,
              "the scene has % uniform buffers, expected 4", tgpu.rootLiveCount(root, .BUFFER));
        uniform_bytes := scene.uniforms.game_size.buffer.byte_size + scene.uniforms.seed.buffer.byte_size +
                         scene.uniforms.zoom.buffer.byte_size + scene.uniforms.stroke.buffer.byte_size;
        check(checks, failures, uniform_bytes == 48, "the four uniforms total % bytes, expected 48", uniform_bytes);
        check(checks, failures, tgpu.rootLiveCount(root, .TEXTURE) == 2,
              "the scene has % textures, expected 2", tgpu.rootLiveCount(root, .TEXTURE));
        check(checks, failures, tgpu.rootLiveCount(root, .BIND_GROUP_LAYOUT) == 6 &&
                               tgpu.rootLiveCount(root, .BIND_GROUP) == 8,
              "the scene does not have two shared layouts, four explicit groups and the generated group per pipeline");
        check(checks, failures, tgpu.rootLiveCount(root, .COMPUTE_PIPELINE) == 3 &&
                               tgpu.rootLiveCount(root, .RENDER_PIPELINE) == 1,
              "the scene does not have three compute pipelines and one render pipeline");
    }

    if !require(checks, failures, gol_seed_board(scene, 1), "fixed-seed init dispatch failed") return false;
    check(checks, failures, scene.even == 0, "init changed the startup parity");

    expected, expected_ok := gl_random_init(scene.game_size, 1);
    require(checks, failures, expected_ok, "could not build the fixed-seed expectation");
    defer array_free(expected);
    actual := gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    defer { if actual.data array_free(actual); }
    require(checks, failures, actual.count == expected.count, "fixed-seed readback had the wrong word count");
    check(checks, failures, gl_words_equal(actual, expected), "fixed-seed init differs from the wrapping hash");
    array_free(actual);
    actual = .{};

    for generation: 0..2 {
        if !require(checks, failures, gol_step_seed(scene, cast(u32) (100 + generation)), "seeded step failed") return false;
        next, next_ok := gl_step(expected, scene.game_size);
        require(checks, failures, next_ok, "could not build the generation expectation");
        array_free(expected);
        expected = next;
        actual = gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
        require(checks, failures, actual.count == expected.count, "generation readback had the wrong word count");
        check(checks, failures, gl_words_equal(actual, expected),
              "generation % differs from the unpacked toroidal oracle", generation + 1);
        array_free(actual);
        actual = .{};
    }

    if !gol_smoke_life_fixtures(instance, device, root, scene, checks, failures) return false;
    if !gol_smoke_paint(instance, device, root, scene, checks, failures) return false;
    if !gol_smoke_seed_order(instance, device, root, scene, checks, failures) return false;
    if !gol_smoke_display(instance, device, root, scene, checks, failures) return false;
    if !gol_smoke_default_width(instance, device, root, checks, failures) return false;

    check(checks, failures, gol_smoke_live_count(root) == baseline, "smoke checks changed the persistent ledger");
    return failures.* == 0;
}

gol_smoke_default_width :: (instance: WGPUInstance, device: WGPUDevice, parent_root: *tgpu.Root,
                            checks: *s64, failures: *s64) -> bool {
    root, root_ok := tgpu.initFromDevice(parent_root.device);
    require(checks, failures, root_ok, "could not create the default-width root");
    defer tgpu.destroy(*root);

    scene, scene_ok := create_game_of_life_scene(*root, .RGBA8Unorm, GOL_GAME_SIZE, seed = 74565,
                                                  fixture = true, initialize = false);
    require(checks, failures, scene_ok, "could not create the default-width scene");
    require(checks, failures, gol_seed_board(*scene, 74565), "default-width init dispatch failed");

    expected, expected_ok := gl_random_init(GOL_GAME_SIZE, 74565);
    require(checks, failures, expected_ok, "could not build the default-width expectation");
    defer array_free(expected);
    check(checks, failures, expected.count == GOL_PACKED_WIDTH * GOL_GAME_SIZE,
          "default-width expectation has the wrong packed capacity");
    actual := gol_smoke_read_words(instance, device, *root, *scene, 1);
    defer array_free(actual);
    require(checks, failures, actual.count == expected.count, "default-width readback had the wrong word count");
    check(checks, failures, gl_words_equal(actual, expected),
          "default-width init differs across 128-byte packed rows");
    return true;
}

gol_smoke_life_fixtures :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                            scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    empty := gl_fixture_from_cells("empty-96", 96, 0, gl_cell.[]);
    defer gl_fixture_free(*empty);
    block_cells: [4] gl_cell = .[
        .{ x = 10, y = 10 }, .{ x = 11, y = 10 },
        .{ x = 10, y = 11 }, .{ x = 11, y = 11 },
    ];
    block := gl_fixture_from_cells("block-96", 96, 0, block_cells);
    defer gl_fixture_free(*block);
    blinker_cells: [3] gl_cell = .[
        .{ x = 31, y = 20 }, .{ x = 32, y = 20 }, .{ x = 33, y = 20 },
    ];
    blinker := gl_fixture_from_cells("bit-31-32-blinker-96", 96, 0, blinker_cells);
    defer gl_fixture_free(*blinker);
    seam_cells: [3] gl_cell = .[
        .{ x = 95, y = 20 }, .{ x = 0, y = 20 }, .{ x = 1, y = 20 },
    ];
    seam := gl_fixture_from_cells("horizontal-seam-96", 96, 0, seam_cells);
    defer gl_fixture_free(*seam);
    vertical_cells: [3] gl_cell = .[
        .{ x = 40, y = 95 }, .{ x = 40, y = 0 }, .{ x = 40, y = 1 },
    ];
    vertical := gl_fixture_from_cells("vertical-wrap-96", 96, 0, vertical_cells);
    defer gl_fixture_free(*vertical);

    fixtures: [5] gl_fixture = .[empty, block, blinker, seam, vertical];
    for fixture: fixtures {
        if fixture.words.count != gl_word_count(scene.game_size) return false;
        if !require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, fixture.words),
                    "could not upload fixture %", fixture.label) return false;
        parity := scene.even;
        if !require(checks, failures, gol_step_seed(scene, 0), "fixture % step one failed", fixture.label) return false;
        check(checks, failures, scene.even == 1 - parity, "fixture % did not flip parity", fixture.label);
        actual := gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
        if actual.count != fixture.after_one.count {
            array_free(actual);
            return false;
        }
        check(checks, failures, gl_words_equal(actual, fixture.after_one), "fixture % generation one differs", fixture.label);
        array_free(actual);

        if !require(checks, failures, gol_step_seed(scene, 0), "fixture % step two failed", fixture.label) return false;
        actual = gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
        if actual.count != fixture.after_two.count {
            array_free(actual);
            return false;
        }
        check(checks, failures, gl_words_equal(actual, fixture.after_two), "fixture % generation two differs", fixture.label);
        array_free(actual);
        check(checks, failures, scene.even == parity, "fixture % did not restore parity after two steps", fixture.label);
    }
    return true;
}

gol_smoke_paint :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                    scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    base: [] u32;
    array_resize(*base, gl_word_count(scene.game_size));
    defer array_free(base);
    base[2] = 0xDEAD_BEEF;
    gl_set_cell(base, scene.game_size, 70, 80, 1);

    point := gl_point.{ x = 32.5 / 96.0, y = 10.5 / 96.0 };
    add_stroke := gl_stroke.{ start = point, end = point, radius = 0, mode = gl_brush_add };
    expected, expected_ok := gl_brush(base, scene.game_size, add_stroke, 0);
    require(checks, failures, expected_ok, "could not build the add expectation");
    defer array_free(expected);
    if !require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, base), "could not upload paint base") return false;
    parity := scene.even;
    if !require(checks, failures, gol_paint(scene, gol_smoke_stroke(point.x, point.y, point.x, point.y, 0, gl_brush_add)),
                "stationary add paint failed") return false;
    check(checks, failures, scene.even == 1 - parity, "paint alone did not flip parity once");
    actual := gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    check(checks, failures, actual.count == expected.count && gl_words_equal(actual, expected),
          "stationary add paint changed the wrong bits");
    array_free(actual);

    delete_stroke := add_stroke;
    delete_stroke.mode = gl_brush_delete;
    if !require(checks, failures, gol_paint(scene, gol_smoke_stroke(point.x, point.y, point.x, point.y, 0, gl_brush_delete)),
                "stationary delete paint failed") return false;
    actual = gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    check(checks, failures, actual.count == base.count && gl_words_equal(actual, base),
          "delete paint did not restore the exact packed words");
    array_free(actual);

    segment := gl_stroke.{
        start = gl_point.{ x = 31.5 / 96.0, y = 10.5 / 96.0 },
        end = gl_point.{ x = 32.5 / 96.0, y = 10.5 / 96.0 },
        radius = 0,
        mode = gl_brush_add,
    };
    segment_expected, segment_ok := gl_brush(base, scene.game_size, segment, 0);
    require(checks, failures, segment_ok, "could not build the segment expectation");
    defer array_free(segment_expected);
    if !require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, base), "could not reset segment base") return false;
    if !require(checks, failures, gol_paint(scene, gol_smoke_stroke(segment.start.x, segment.start.y,
                                            segment.end.x, segment.end.y, 0, gl_brush_add)), "segment paint failed") return false;
    actual = gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    check(checks, failures, actual.count == segment_expected.count && gl_words_equal(actual, segment_expected),
          "segment paint did not affect exactly its two cell centres");
    array_free(actual);

    require(checks, failures, tgpu.write(scene.uniforms.seed, 1237), "could not write the random paint seed");
    random_stroke := add_stroke;
    random_stroke.mode = gl_brush_random;
    random_expected, random_ok := gl_brush(base, scene.game_size, random_stroke, 1237);
    require(checks, failures, random_ok, "could not build the random paint expectation");
    defer array_free(random_expected);
    if !require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, base), "could not reset random base") return false;
    if !require(checks, failures, gol_paint(scene, gol_smoke_stroke(point.x, point.y, point.x, point.y, 0, gl_brush_random)),
                "random paint failed") return false;
    actual = gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    check(checks, failures, actual.count == random_expected.count && gl_words_equal(actual, random_expected),
          "random paint did not use the fixed seed");
    array_free(actual);
    return true;
}

gol_smoke_seed_order :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                         scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    old_seed: u32 = 1;
    new_seed: u32 = 2;
    base, base_ok := gl_random_init(scene.game_size, old_seed);
    require(checks, failures, base_ok, "could not build the seed-order base");
    defer array_free(base);

    found := false;
    candidate_x: u32;
    candidate_y: u32 = 0;
    for x: 0..scene.game_size - 1 {
        size_f := cast(float32) scene.game_size;
        point := gl_point.{ x = (cast(float32) x + 0.5) / size_f, y = 0.5 / size_f };
        stroke := gl_stroke.{ start = point, end = point, radius = 0, mode = gl_brush_random };
        paint_old, old_ok := gl_brush(base, scene.game_size, stroke, old_seed);
        paint_new, new_ok := gl_brush(base, scene.game_size, stroke, new_seed);
        if !old_ok || !new_ok return false;
        step_old, step_old_ok := gl_step(paint_old, scene.game_size);
        step_new, step_new_ok := gl_step(paint_new, scene.game_size);
        if !step_old_ok || !step_new_ok return false;
        if !gl_words_equal(step_old, step_new) {
            candidate_x = x;
            found = true;
        }
        array_free(paint_old);
        array_free(paint_new);
        array_free(step_old);
        array_free(step_new);
        if found break;
    }
    check(checks, failures, found, "could not find a seed-order discriminating cell");
    if !found return false;

    point := gl_point.{ x = (cast(float32) candidate_x + 0.5) / 96.0,
                        y = (cast(float32) candidate_y + 0.5) / 96.0 };
    stroke := gl_stroke.{ start = point, end = point, radius = 0, mode = gl_brush_random };
    paint_old, paint_old_ok := gl_brush(base, scene.game_size, stroke, old_seed);
    require(checks, failures, paint_old_ok, "could not build the ordered paint expectation");
    defer array_free(paint_old);
    step_old, step_old_ok := gl_step(paint_old, scene.game_size);
    require(checks, failures, step_old_ok, "could not build the ordered step expectation");
    defer array_free(step_old);

    if !require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, base), "could not upload seed-order base") return false;
    require(checks, failures, tgpu.write(scene.uniforms.seed, old_seed), "could not restore the old seed");
    require(checks, failures, gol_paint(scene, gol_smoke_stroke(point.x, point.y, point.x, point.y, 0, gl_brush_random)),
            "ordered random paint failed");
    actual := gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    check(checks, failures, actual.count == paint_old.count && gl_words_equal(actual, paint_old),
          "paint did not observe the old seed");
    array_free(actual);

    require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, base), "could not reset ordered base");
    require(checks, failures, tgpu.write(scene.uniforms.seed, old_seed), "could not restore the old seed again");
    require(checks, failures, gol_paint(scene, gol_smoke_stroke(point.x, point.y, point.x, point.y, 0, gl_brush_random)),
            "combined random paint failed");
    require(checks, failures, gol_step_seed(scene, new_seed), "combined step failed");
    actual = gol_smoke_read_words(instance, device, root, scene, 1 - scene.even);
    check(checks, failures, actual.count == step_old.count && gl_words_equal(actual, step_old),
          "paint observed the new seed when it should have observed the old seed");
    array_free(actual);
    return true;
}

gol_smoke_display :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                      scene: *GOL_Scene, checks: *s64, failures: *s64) -> bool {
    words: [] u32;
    array_resize(*words, gl_word_count(scene.game_size));
    defer array_free(words);
    gl_set_cell(words, scene.game_size, 5, 7, 1);
    gl_set_cell(words, scene.game_size, 80, 60, 1);
    gl_set_cell(words, scene.game_size, 48, 48, 1);
    require(checks, failures, gol_smoke_upload_words(root, scene, 1 - scene.even, words), "could not upload display cells");
    require(checks, failures, tgpu.write(scene.uniforms.zoom,
            GOL_Zoom_Data.{ enabled = 0, level = 1, centerX = 0.5, centerY = 0.5 }), "could not reset display zoom");

    parity := scene.even;
    pixels := gol_smoke_render(instance, device, root, scene, 96, 96);
    defer array_free(pixels);
    require(checks, failures, pixels.count == 96 * 96 * 4, "square display readback had the wrong size");
    check(checks, failures, scene.even == parity, "redraw changed simulation parity");
    gol_smoke_check_pixel(checks, failures, pixels, 96, 0, 0, s32.[0, 0, 0, 0], 2, "dead top-left cell");
    gol_smoke_check_pixel(checks, failures, pixels, 96, 7, 5, s32.[0, 0, 0, 0], 2, "orientation control cell");
    expected_color := gol_smoke_alive_color(5.5 / 96.0, 7.5 / 96.0);
    gol_smoke_check_pixel(checks, failures, pixels, 96, 5, 7, expected_color, 3, "top-left live cell");
    expected_color = gol_smoke_alive_color(80.5 / 96.0, 60.5 / 96.0);
    gol_smoke_check_pixel(checks, failures, pixels, 96, 80, 60, expected_color, 3, "bottom-right live cell");

    wide := gol_smoke_render(instance, device, root, scene, 128, 96);
    defer array_free(wide);
    require(checks, failures, wide.count == 128 * 96 * 4, "wide display readback had the wrong size");
    gol_smoke_check_pixel(checks, failures, wide, 128, 0, 48, s32.[0, 0, 0, 255], 0, "opaque left bar");
    gol_smoke_check_pixel(checks, failures, wide, 128, 127, 48, s32.[0, 0, 0, 255], 0, "opaque right bar");
    expected_color = gol_smoke_alive_color(5.5 / 96.0, 7.5 / 96.0);
    gol_smoke_check_pixel(checks, failures, wide, 128, 21, 7, expected_color, 3, "centered square content");

    tall := gol_smoke_render(instance, device, root, scene, 96, 128);
    defer array_free(tall);
    require(checks, failures, tall.count == 96 * 128 * 4, "tall display readback had the wrong size");
    gol_smoke_check_pixel(checks, failures, tall, 96, 48, 15, s32.[0, 0, 0, 255], 0, "opaque top bar");
    gol_smoke_check_pixel(checks, failures, tall, 96, 48, 112, s32.[0, 0, 0, 255], 0, "opaque bottom bar");
    gol_smoke_check_pixel(checks, failures, tall, 96, 5, 23, expected_color, 3, "portrait square content");

    require(checks, failures, tgpu.write(scene.uniforms.zoom,
            GOL_Zoom_Data.{ enabled = 1, level = 2, centerX = 0.5, centerY = 0.5 }), "could not enable display zoom");
    zoomed := gol_smoke_render(instance, device, root, scene, 96, 96);
    defer array_free(zoomed);
    require(checks, failures, zoomed.count == 96 * 96 * 4, "zoomed display readback had the wrong size");
    gol_smoke_check_pixel(checks, failures, zoomed, 96, 81, 81, s32.[0, 0, 0, 204], 3, "minimap dead alpha");
    expected_color = gol_smoke_alive_color(0.5, 0.5);
    gol_smoke_check_pixel(checks, failures, zoomed, 96, 48, 48, expected_color, 3, "zoomed center cell");

    live_before_rebuild := gol_smoke_live_count(root);
    game_size_record := scene.uniforms.game_size.buffer.record;
    seed_record := scene.uniforms.seed.buffer.record;
    zoom_record := scene.uniforms.zoom.buffer.record;
    stroke_record := scene.uniforms.stroke.buffer.record;
    state_a_record := scene.textures[0].record;
    state_b_record := scene.textures[1].record;
    require(checks, failures, gol_rebuild_display_pipeline(root, scene, .BGRA8Unorm), "BGRA8 display rebuild failed");
    check(checks, failures, gol_smoke_live_count(root) == live_before_rebuild, "format rebuild changed the ledger count");
    check(checks, failures,
          scene.uniforms.game_size.buffer.record == game_size_record &&
          scene.uniforms.seed.buffer.record == seed_record &&
          scene.uniforms.zoom.buffer.record == zoom_record &&
          scene.uniforms.stroke.buffer.record == stroke_record &&
          scene.textures[0].record == state_a_record &&
          scene.textures[1].record == state_b_record,
          "the format rebuild replaced a uniform buffer or packed texture");
    require(checks, failures, tgpu.write(scene.uniforms.zoom,
            GOL_Zoom_Data.{ enabled = 0, level = 1, centerX = 0.5, centerY = 0.5 }), "could not disable display zoom");
    bgra := gol_smoke_render(instance, device, root, scene, 96, 96);
    defer array_free(bgra);
    require(checks, failures, bgra.count == 96 * 96 * 4, "BGRA8 display readback had the wrong size");
    rgba_color := gol_smoke_alive_color(5.5 / 96.0, 7.5 / 96.0);
    bgra_color := s32.[rgba_color[2], rgba_color[1], rgba_color[0], rgba_color[3]];
    gol_smoke_check_pixel(checks, failures, bgra, 96, 5, 7, bgra_color, 3, "BGRA8 channel order");
    require(checks, failures, gol_rebuild_display_pipeline(root, scene, .RGBA8Unorm), "RGBA8 display restore failed");
    return true;
}

gol_smoke_alive_color :: (x, y: float32) -> [4] s32 {
    r := x / 1.5;
    g := y / 1.5;
    b := 1.0 - r;
    a := 1.0;
    length := sqrt(r * r + g * g + b * b + a * a);
    values: [4] s32;
    values[0] = cast(s32) (r / length * 255.0 + 0.5);
    values[1] = cast(s32) (g / length * 255.0 + 0.5);
    values[2] = cast(s32) (b / length * 255.0 + 0.5);
    values[3] = cast(s32) (a / length * 255.0 + 0.5);
    return values;
}

gol_smoke_check_pixel :: (checks: *s64, failures: *s64, pixels: []u8, width, x, y: s32,
                          expected: [4] s32, tolerance: s32, label: string) {
    pixel := gol_smoke_pixel(pixels, width, x, y);
    ok := true;
    for channel: 0..3 {
        if abs(cast(s32) pixel[channel] - expected[channel]) > tolerance ok = false;
    }
    check(checks, failures, ok, "% pixel was [%,%,%,%], expected [%,%,%,%] +/- %",
          label, pixel[0], pixel[1], pixel[2], pixel[3],
          expected[0], expected[1], expected[2], expected[3], tolerance);
}
