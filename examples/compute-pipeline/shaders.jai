// Static tiled multiplication and single-invocation increment kernels. TypeGPU supplies bindings.

MATRIX_COMPUTE_WGSL :: #string WGSL
fn matrix_index(row: u32, col: u32, columns: u32) -> u32 {
    return col + row * columns;
}

fn tile_index(row: u32, col: u32) -> u32 {
    return col + row * 16u;
}

var<workgroup> tile_a: array<i32, 256>;
var<workgroup> tile_b: array<i32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(local_invocation_id) local_id: vec3u,
        @builtin(workgroup_id) workgroup_id: vec3u) {
    let rows = dimensions.rows;
    let inner = dimensions.inner;
    let cols = dimensions.cols;
    let tile_count = (inner + 15u) / 16u;
    let global_row = workgroup_id.x * 16u + local_id.x;
    let global_col = workgroup_id.y * 16u + local_id.y;
    let local_row = local_id.x;
    let local_col = local_id.y;
    let local_index = tile_index(local_row, local_col);
    var accumulated: i32 = 0;

    for (var tile: u32 = 0u; tile < tile_count; tile += 1u) {
        let a_col = tile * 16u + local_col;
        var value_a: i32 = 0;
        if (global_row < rows && a_col < inner) {
            value_a = first_matrix[matrix_index(global_row, a_col, inner)];
        }
        tile_a[local_index] = value_a;

        let b_row = tile * 16u + local_row;
        var value_b: i32 = 0;
        if (b_row < inner && global_col < cols) {
            value_b = second_matrix[matrix_index(b_row, global_col, cols)];
        }
        tile_b[local_index] = value_b;

        workgroupBarrier();

        let effective_tile = min(16u, inner - tile * 16u);
        for (var k: u32 = 0u; k < effective_tile; k += 1u) {
            accumulated += tile_a[tile_index(local_row, k)] * tile_b[tile_index(k, local_col)];
        }

        workgroupBarrier();
    }

    if (global_row < rows && global_col < cols) {
        result_matrix[matrix_index(global_row, global_col, cols)] = accumulated;
    }
}
WGSL

INCREMENT_COMPUTE_WGSL :: #string WGSL
@compute @workgroup_size(1, 1, 1)
fn main() {
    counter[0] += 1u;
}
WGSL
