// CPU oracle and deterministic signed matrix fixtures for the compute-pipeline example.

COMPUTE_TILE_SIZE :: 16;
COMPUTE_SENTINEL :: -1_234_567;

compute_matrix_capacity :: (rows, inner, cols: s32) -> s64 {
    a := cast(s64) rows * inner;
    b := cast(s64) inner * cols;
    c := cast(s64) rows * cols;
    capacity := a;
    if b > capacity capacity = b;
    if c > capacity capacity = c;
    return capacity;
}

compute_dimensions_valid :: (rows, inner, cols: s32) -> bool {
    if rows <= 0 || inner <= 0 || cols <= 0 return false;
    if cast(u64) (cast(s64) rows * inner) > 0xFFFF_FFFF ||
       cast(u64) (cast(s64) inner * cols) > 0xFFFF_FFFF ||
       cast(u64) (cast(s64) rows * cols) > 0xFFFF_FFFF return false;
    return compute_matrix_capacity(rows, inner, cols) <= 0xFFFF_FFFF;
}

// Fills the full fixed-capacity array, leaving a known sentinel in every unused tail element.
compute_fixture_matrix :: (values: [] s32, rows, inner, cols: s32, seed: s32,
                           second := false) -> bool {
    if !compute_dimensions_valid(rows, inner, cols) return false;
    if values.count != compute_matrix_capacity(rows, inner, cols) return false;

    for *values it.* = COMPUTE_SENTINEL;

    if second {
        for row: 0..inner - 1 {
            for col: 0..cols - 1 {
                values[row * cols + col] = (5 * row + 11 * col + seed + 3) % 17 - 8;
            }
        }
    } else {
        for row: 0..rows - 1 {
            for col: 0..inner - 1 {
                values[row * inner + col] = (11 * row + 7 * col + seed) % 13 - 6;
            }
        }
    }

    return true;
}

// Independent signed triple loop into caller-owned storage. The `s64` accumulator avoids host
// overflow before the checked small fixture values are narrowed back to the GPU's `i32` element type.
compute_cpu_multiply_into :: (first, second: [] s32, rows, inner, cols: s32,
                              destination: [] s32) -> bool {
    if !compute_dimensions_valid(rows, inner, cols) return false;
    if first.count < rows * inner || second.count < inner * cols return false;
    if destination.count != rows * cols return false;

    for row: 0..rows - 1 {
        for col: 0..cols - 1 {
            sum: s64;

            for k: 0..inner - 1 {
                sum += cast(s64) first[row * inner + k] * second[k * cols + col];
            }

            if sum < -0x8000_0000 || sum > 0x7FFF_FFFF return false;
            destination[row * cols + col] = cast(s32) sum;
        }
    }

    return true;
}

// Allocating convenience wrapper used by tests and smoke fixtures. Overflow frees the partial result.
compute_cpu_multiply :: (first, second: [] s32, rows, inner, cols: s32) -> result: [] s32, success: bool {
    if !compute_dimensions_valid(rows, inner, cols) return result, false;
    if first.count < rows * inner || second.count < inner * cols return result, false;

    array_resize(*result, rows * cols);

    if !compute_cpu_multiply_into(first, second, rows, inner, cols, result) {
        array_reset(*result);
        return result, false;
    }

    return result, true;
}

compute_arrays_equal :: (a, b: [] s32) -> bool {
    if a.count != b.count return false;
    for index: 0..a.count - 1 {
        if a[index] != b[index] return false;
    }
    return true;
}
