// Independent CPU oracle and deterministic fixtures for the bitpacked Game of Life smoke test.
// Packed storage is row-major: word (x / 32, y) holds logical cells x..x + 31, low bit first.

#import "Math";

gl_cells_per_word :: 32;
gl_brush_add :: 0;
gl_brush_delete :: 1;
gl_brush_random :: 2;

gl_point :: struct {
    x: float32;
    y: float32;
}

gl_stroke :: struct {
    start: gl_point;
    end: gl_point;
    radius: float32;
    mode: u32;
}

gl_cell :: struct {
    x: u32;
    y: u32;
}

// `words` is the initial state (or the expected random-init result); the other arrays hold the
// next two generations. The owner must call gl_fixture_free.
gl_fixture :: struct {
    label: string;
    size: u32;
    seed: u32;
    words: [] u32;
    after_one: [] u32;
    after_two: [] u32;
}

// A stationary stroke and its exact packed input/expectation. The owner must call
// gl_brush_fixture_free.
gl_brush_fixture :: struct {
    size: u32;
    seed: u32;
    words: [] u32;
    expected: [] u32;
    stroke: gl_stroke;
}

gl_size_valid :: (size: u32) -> bool {
    return size != 0 && size % gl_cells_per_word == 0;
}

gl_packed_width :: (size: u32) -> u32 {
    return size / gl_cells_per_word;
}

gl_word_count :: (size: u32) -> s64 {
    return cast(s64) gl_packed_width(size) * cast(s64) size;
}

gl_cell_count :: (size: u32) -> s64 {
    return cast(s64) size * cast(s64) size;
}

gl_words_valid :: (words: [] u32, size: u32) -> bool {
    return gl_size_valid(size) && words.count == gl_word_count(size);
}

gl_cells_valid :: (cells: [] u8, size: u32) -> bool {
    return gl_size_valid(size) && cells.count == gl_cell_count(size);
}

gl_get_cell :: (words: [] u32, size, x, y: u32) -> u32 {
    if !gl_words_valid(words, size) || x >= size || y >= size return 0;
    return gl_cell_unchecked(words, size, x, y);
}

gl_set_cell :: (words: [] u32, size, x, y, alive: u32) -> bool {
    if !gl_words_valid(words, size) || x >= size || y >= size || alive > 1 return false;
    gl_set_cell_unchecked(words, size, x, y, alive);
    return true;
}

// Tightly packs row-major logical cells. Any nonzero byte is alive; words are cleared first.
gl_pack_cells_into :: (cells: [] u8, size: u32, words: [] u32) -> bool {
    if !gl_cells_valid(cells, size) || !gl_words_valid(words, size) return false;

    for *words it.* = 0;
    for y: 0..size - 1 {
        for x: 0..size - 1 {
            if cells[cast(s64) y * size + x] == 0 continue;
            index := cast(s64) y * gl_packed_width(size) + (x >> 5);
            words[index] |= cast(u32) 1 << (x & 31);
        }
    }
    return true;
}

gl_pack_cells :: (cells: [] u8, size: u32) -> words: [] u32, success: bool {
    if !gl_cells_valid(cells, size) return words, false;
    array_resize(*words, gl_word_count(size));
    if !gl_pack_cells_into(cells, size, words) {
        array_reset(*words);
        return words, false;
    }
    return words, true;
}

gl_unpack_cells_into :: (words: [] u32, size: u32, cells: [] u8) -> bool {
    if !gl_words_valid(words, size) || !gl_cells_valid(cells, size) return false;

    for y: 0..size - 1 {
        for x: 0..size - 1 {
            cells[cast(s64) y * size + x] = cast(u8) gl_cell_unchecked(words, size, x, y);
        }
    }
    return true;
}

gl_unpack_cells :: (words: [] u32, size: u32) -> cells: [] u8, success: bool {
    if !gl_words_valid(words, size) return cells, false;
    array_resize(*cells, gl_cell_count(size));
    if !gl_unpack_cells_into(words, size, cells) {
        array_reset(*cells);
        return cells, false;
    }
    return cells, true;
}

// Exact WGSL u32 hash: every multiply and add wraps before the following xor/shift.
// Jai's >>> rotates; unsigned >> is the logical shift WGSL spells >>>.
gl_cell_hash :: (x, y, seed: u32) -> u32 {
    h := gl_u32_add(gl_u32_mul(x, 0x27d4_eb2d), gl_u32_add(gl_u32_mul(y, 0x1656_67b1), seed));
    h = gl_u32_mul(h ^ (h >> 15), 0x85eb_ca6b);
    h = gl_u32_mul(h ^ (h >> 13), 0xc2b2_ae35);
    return h ^ (h >> 16);
}

gl_random_init_into :: (destination: [] u32, size, seed: u32) -> bool {
    if !gl_words_valid(destination, size) return false;

    for y: 0..size - 1 {
        for word_x: 0..gl_packed_width(size) - 1 {
            packed: u32;
            for bit: 0..gl_cells_per_word - 1 {
                bit_u := cast(u32) bit;
                x := word_x * gl_cells_per_word + bit_u;
                if (gl_cell_hash(x, y, seed) & 1) != 0 packed |= cast(u32) 1 << bit_u;
            }
            destination[cast(s64) y * gl_packed_width(size) + word_x] = packed;
        }
    }
    return true;
}

gl_random_init :: (size, seed: u32) -> words: [] u32, success: bool {
    if !gl_size_valid(size) return words, false;
    array_resize(*words, gl_word_count(size));
    if !gl_random_init_into(words, size, seed) {
        array_reset(*words);
        return words, false;
    }
    return words, true;
}

// Independent unpacked B3/S23 oracle. It reads one logical cell at a time and wraps both axes;
// it does not share the GPU kernel's shifts, gathers or Wallace-tree arithmetic.
gl_step_into :: (current, destination: [] u32, size: u32) -> bool {
    if !gl_words_valid(current, size) || !gl_words_valid(destination, size) return false;
    if current.data == destination.data return false;

    for *destination it.* = 0;
    for y: 0..size - 1 {
        for x: 0..size - 1 {
            neighbours: u32;
            for dy: -1..1 {
                for dx: -1..1 {
                    if dx == 0 && dy == 0 continue;
                    nx := gl_wrap_coordinate(cast(s64) x + dx, size);
                    ny := gl_wrap_coordinate(cast(s64) y + dy, size);
                    neighbours += gl_cell_unchecked(current, size, nx, ny);
                }
            }

            alive := gl_cell_unchecked(current, size, x, y);
            if neighbours == 3 || (alive == 1 && neighbours == 2) {
                index := cast(s64) y * gl_packed_width(size) + (x >> 5);
                destination[index] |= cast(u32) 1 << (x & 31);
            }
        }
    }
    return true;
}

gl_step :: (current: [] u32, size: u32) -> destination: [] u32, success: bool {
    if !gl_words_valid(current, size) return destination, false;
    array_resize(*destination, current.count);
    if !gl_step_into(current, destination, size) {
        array_reset(*destination);
        return destination, false;
    }
    return destination, true;
}

gl_words_equal :: (a, b: [] u32) -> bool {
    if a.count != b.count return false;
    for index: 0..a.count - 1 {
        if a[index] != b[index] return false;
    }
    return true;
}

// Reference std.mix(0.5 / size, sqrt(2), radiusNorm), in the shader's f32 precision.
gl_brush_radius :: (radius_norm: float32, size: u32) -> float32 {
    if size == 0 return 0;
    half_pixel := 0.5 / cast(float32) size;
    maximum := sqrt(cast(float) 2.0);
    return half_pixel * (1.0 - radius_norm) + maximum * radius_norm;
}

// Distance to a segment, with the upstream zero-denominator case fixed for stationary strokes.
gl_segment_distance :: (p, a, b: gl_point) -> float32 {
    pa_x := p.x - a.x;
    pa_y := p.y - a.y;
    ba_x := b.x - a.x;
    ba_y := b.y - a.y;
    denominator := ba_x * ba_x + ba_y * ba_y;
    if denominator == 0 return sqrt(pa_x * pa_x + pa_y * pa_y);

    h := (pa_x * ba_x + pa_y * ba_y) / denominator;
    if h < 0 h = 0;
    if h > 1 h = 1;
    dx := pa_x - ba_x * h;
    dy := pa_y - ba_y * h;
    return sqrt(dx * dx + dy * dy);
}

// Tests logical cell centres against the stroke, preserving every unaffected packed bit.
gl_brush_into :: (current, destination: [] u32, size: u32, stroke: gl_stroke, seed: u32) -> bool {
    if !gl_words_valid(current, size) || !gl_words_valid(destination, size) return false;
    if current.data == destination.data || stroke.mode > gl_brush_random return false;

    for index: 0..destination.count - 1 destination[index] = current[index];
    radius := gl_brush_radius(stroke.radius, size);
    size_f := cast(float32) size;

    for y: 0..size - 1 {
        for x: 0..size - 1 {
            p := gl_point.{ x = (cast(float32) x + 0.5) / size_f, y = (cast(float32) y + 0.5) / size_f };
            if gl_segment_distance(p, stroke.start, stroke.end) > radius continue;

            index := cast(s64) y * gl_packed_width(size) + (x >> 5);
            bit := cast(u32) 1 << (x & 31);
            if stroke.mode == gl_brush_add {
                destination[index] |= bit;
            } else if stroke.mode == gl_brush_delete {
                destination[index] &= ~bit;
            } else if (gl_cell_hash(x, y, seed) & 1) != 0 {
                destination[index] |= bit;
            } else {
                destination[index] &= ~bit;
            }
        }
    }
    return true;
}

gl_brush :: (current: [] u32, size: u32, stroke: gl_stroke, seed: u32) -> destination: [] u32, success: bool {
    if !gl_words_valid(current, size) return destination, false;
    array_resize(*destination, current.count);
    if !gl_brush_into(current, destination, size, stroke, seed) {
        array_reset(*destination);
        return destination, false;
    }
    return destination, true;
}

gl_fixture_free :: (fixture: *gl_fixture) {
    array_reset(*fixture.words);
    array_reset(*fixture.after_one);
    array_reset(*fixture.after_two);
    fixture.label = "";
    fixture.size = 0;
    fixture.seed = 0;
}

gl_fixture_from_words :: (label: string, size, seed: u32, words: [] u32) -> fixture: gl_fixture {
    if !gl_words_valid(words, size) return;

    fixture.label = label;
    fixture.size = size;
    fixture.seed = seed;
    array_resize(*fixture.words, words.count);
    array_resize(*fixture.after_one, words.count);
    array_resize(*fixture.after_two, words.count);
    for index: 0..words.count - 1 fixture.words[index] = words[index];

    if !gl_step_into(fixture.words, fixture.after_one, size) ||
       !gl_step_into(fixture.after_one, fixture.after_two, size) {
        gl_fixture_free(*fixture);
    }
    return;
}

gl_fixture_from_cells :: (label: string, size, seed: u32, cells: [] gl_cell) -> fixture: gl_fixture {
    if !gl_size_valid(size) return;

    words: [] u32;
    array_resize(*words, gl_word_count(size));
    for cell: cells {
        if !gl_set_cell(words, size, cell.x, cell.y, 1) {
            array_free(words);
            return;
        }
    }
    fixture = gl_fixture_from_words(label, size, seed, words);
    array_free(words);
    return;
}

gl_seeded_fixture :: (label: string, size, seed: u32) -> gl_fixture {
    words, success := gl_random_init(size, seed);
    if !success return .{};
    fixture := gl_fixture_from_words(label, size, seed, words);
    array_free(words);
    return fixture;
}

gl_empty_fixture :: () -> gl_fixture {
    return gl_fixture_from_cells("empty", 32, 0, .{});
}

gl_block_fixture :: () -> gl_fixture {
    cells: [4] gl_cell = .[
        .{ x = 12, y = 12 }, .{ x = 13, y = 12 },
        .{ x = 12, y = 13 }, .{ x = 13, y = 13 },
    ];
    return gl_fixture_from_cells("block", 32, 0, cells);
}

gl_bit_boundary_blinker_fixture :: () -> gl_fixture {
    cells: [3] gl_cell = .[
        .{ x = 30, y = 16 }, .{ x = 31, y = 16 }, .{ x = 32, y = 16 },
    ];
    return gl_fixture_from_cells("bit-31-32-blinker", 64, 0, cells);
}

gl_horizontal_seam_fixture :: () -> gl_fixture {
    cells: [3] gl_cell = .[
        .{ x = 63, y = 16 }, .{ x = 0, y = 16 }, .{ x = 1, y = 16 },
    ];
    return gl_fixture_from_cells("horizontal-seam", 64, 0, cells);
}

gl_vertical_wrap_fixture :: () -> gl_fixture {
    cells: [3] gl_cell = .[
        .{ x = 15, y = 0 }, .{ x = 16, y = 0 }, .{ x = 17, y = 0 },
    ];
    return gl_fixture_from_cells("vertical-wrap", 32, 0, cells);
}

gl_fixed_seed_fixture :: () -> gl_fixture {
    return gl_seeded_fixture("fixed-seed", 32, 74565);
}

// 96 cells give three packed words per row: step has 13 excess X lanes and 10 excess Y lanes,
// while init/paint have five excess X lanes in their second workgroup.
gl_partial_workgroups_fixture :: () -> gl_fixture {
    return gl_seeded_fixture("partial-workgroups", 96, 31415);
}

gl_brush_fixture_free :: (fixture: *gl_brush_fixture) {
    array_free(fixture.words);
    array_free(fixture.expected);
    fixture.words = .{};
    fixture.expected = .{};
    fixture.size = 0;
    fixture.seed = 0;
    fixture.stroke = .{};
}

// The stationary midpoint stroke touches exactly cells (8,11) and (9,11) at radiusNorm zero.
// Their fixed-seed hash bits are 0 and 1, so random mode clears one and keeps the other.
gl_brush_fixture_new :: (mode: u32) -> fixture: gl_brush_fixture {
    if mode > gl_brush_random return;

    fixture.size = 32;
    fixture.seed = 1237;
    array_resize(*fixture.words, gl_word_count(fixture.size));
    array_resize(*fixture.expected, gl_word_count(fixture.size));
    gl_set_cell_unchecked(fixture.words, fixture.size, 2, 3, 1);
    gl_set_cell_unchecked(fixture.words, fixture.size, 31, 31, 1);
    for x: 8..9 {
        if mode != gl_brush_add gl_set_cell_unchecked(fixture.words, fixture.size, cast(u32) x, 11, 1);
    }
    for index: 0..fixture.words.count - 1 fixture.expected[index] = fixture.words[index];

    for x: 8..9 {
        value: u32;
        if mode == gl_brush_add value = 1;
        else if mode == gl_brush_delete value = 0;
        else value = gl_cell_hash(cast(u32) x, 11, fixture.seed) & 1;
        gl_set_cell_unchecked(fixture.expected, fixture.size, cast(u32) x, 11, value);
    }

    midpoint := gl_point.{ x = 9.0 / 32.0, y = 11.5 / 32.0 };
    fixture.stroke = .{ start = midpoint, end = midpoint, radius = 0, mode = mode };
    return;
}

gl_brush_add_fixture :: () -> gl_brush_fixture {
    return gl_brush_fixture_new(gl_brush_add);
}

gl_brush_delete_fixture :: () -> gl_brush_fixture {
    return gl_brush_fixture_new(gl_brush_delete);
}

gl_brush_random_fixture :: () -> gl_brush_fixture {
    return gl_brush_fixture_new(gl_brush_random);
}

#scope_file

gl_set_cell_unchecked :: (words: [] u32, size, x, y, alive: u32) {
    index := cast(s64) y * gl_packed_width(size) + (x >> 5);
    bit := cast(u32) 1 << (x & 31);
    if alive != 0 words[index] |= bit;
    else words[index] &= ~bit;
}

gl_cell_unchecked :: (words: [] u32, size, x, y: u32) -> u32 {
    index := cast(s64) y * gl_packed_width(size) + (x >> 5);
    return (words[index] >> (x & 31)) & 1;
}

gl_wrap_coordinate :: (value: s64, size: u32) -> u32 {
    wrapped := value % cast(s64) size;
    if wrapped < 0 wrapped += cast(s64) size;
    return cast(u32) wrapped;
}

gl_u32_mul :: (a, b: u32) -> u32 {
    return cast(u32) ((cast(u64) a * cast(u64) b) & 0xFFFF_FFFF);
}

gl_u32_add :: (a, b: u32) -> u32 {
    return cast(u32) ((cast(u64) a + cast(u64) b) & 0xFFFF_FFFF);
}
