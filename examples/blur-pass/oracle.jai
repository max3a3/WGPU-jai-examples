// CPU oracle and deterministic fixtures for the separable blur smoke test.

#import "Math";

Blur_Fixture_Kind :: enum {
    IMPULSE;
    CONSTANT;
}

// The asymmetric tap extent and the number of centre columns one workgroup owns.
blur_filter_extent :: (filter_dim: u32) -> left: s32, right: s32, block: u32 {
    left = cast(s32) ((filter_dim - 1) / 2);
    right = cast(s32) (filter_dim - 1) - left;
    block = cast(u32) (128 - left - right);
    return;
}

// One clamped box-blur pass, quantized to RGBA8 before the next pass reads it. `flip` blurs along Y.
blur_cpu_pass :: (pixels: [] u8, width, height: s32, filter_dim: u32,
                  flip: bool) -> result: [] u8 {
    if width <= 0 || height <= 0 || filter_dim == 0 || filter_dim > 128 return .{};

    expected := cast(u64) width * cast(u64) height * 4;
    if cast(u64) pixels.count != expected return .{};

    left, _, _ := blur_filter_extent(filter_dim);
    inv_filter := 1.0 / cast(float32) filter_dim;
    array_resize(*result, pixels.count);

    for y: 0..height - 1 {
        for x: 0..width - 1 {
            coordinate := x;
            extent := width;
            if flip {
                coordinate = y;
                extent = height;
            }

            accumulated := float32.[0.0, 0.0, 0.0];

            for tap: 0..cast(s32) filter_dim - 1 {
                sample_coordinate := coordinate + tap - left;
                if sample_coordinate < 0 sample_coordinate = 0;
                if sample_coordinate >= extent sample_coordinate = extent - 1;

                sample_x := x;
                sample_y := y;
                if flip sample_y = sample_coordinate;
                else sample_x = sample_coordinate;

                source := (cast(s64) sample_y * width + sample_x) * 4;

                for channel: 0..2 {
                    accumulated[channel] += cast(float32) pixels[source + channel] / 255.0 * inv_filter;
                }
            }

            destination := (cast(s64) y * width + x) * 4;

            for channel: 0..2 {
                quantized := accumulated[channel] * 255.0 + 0.5;
                if quantized > 255.0 quantized = 255.0;
                result[destination + channel] = cast(u8) quantized;
            }

            result[destination + 3] = 255;
        }
    }

    return result;
}

// A mostly black image with directional colour impulses at the 117-column seam/row boundary and the
// final partial tile. Smaller fixtures use their centre and final pixel instead.
blur_impulse_fixture :: (width, height: s32) -> pixels: [] u8 {
    array_resize(*pixels, cast(s64) width * height * 4);

    for *pixels {
        if it_index % 4 == 3 it.* = 255;
    }

    seam_x := width / 2;
    seam_y := height / 2;
    if width > 117 && height > 4 {
        seam_x = 117;
        seam_y = 4;
    }

    red := (cast(s64) seam_y * width + seam_x) * 4;
    pixels[red] = 255;
    green := (cast(s64) (height - 1) * width + width - 1) * 4;
    pixels[green + 1] = 255;

    if width > 2 {
        blue := (cast(s64) (height - 1) * width + 1) * 4;
        pixels[blue + 2] = 255;
    }

    return pixels;
}

// Constant RGB with varying alpha, proving that every pass writes opaque alpha.
blur_constant_fixture :: (width, height: s32) -> pixels: [] u8 {
    array_resize(*pixels, cast(s64) width * height * 4);

    for y: 0..height - 1 {
        for x: 0..width - 1 {
            base := (cast(s64) y * width + x) * 4;
            pixels[base] = 17;
            pixels[base + 1] = 93;
            pixels[base + 2] = 201;
            pixels[base + 3] = cast(u8) (40 + (x + y) % 80);
        }
    }

    return pixels;
}

blur_make_fixture :: (width, height: s32, kind: Blur_Fixture_Kind) -> [] u8 {
    if kind == .CONSTANT return blur_constant_fixture(width, height);
    return blur_impulse_fixture(width, height);
}

// The first channel above tolerance, for actionable numeric failures.
blur_first_difference :: (actual, expected: [] u8, tolerance: u8) -> index: s64, actual_value: s32, expected_value: s32 {
    if actual.count != expected.count return -1, 0, 0;

    for index: 0..actual.count - 1 {
        if abs(cast(s32) actual[index] - cast(s32) expected[index]) > cast(s32) tolerance {
            return index, actual[index], expected[index];
        }
    }

    return -1, 0, 0;
}

// Channel mismatches and the maximum absolute channel error for two equal-sized RGBA8 buffers.
blur_compare :: (actual, expected: [] u8, tolerance: u8) -> mismatches: s64, max_error: s32 {
    if actual.count != expected.count return -1, 255;

    for index: 0..actual.count - 1 {
        difference := abs(cast(s32) actual[index] - cast(s32) expected[index]);
        if difference > max_error max_error = difference;
        if difference > cast(s32) tolerance mismatches += 1;
    }

    return;
}
