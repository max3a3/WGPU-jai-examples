// Static blur and presentation stages. TypeGPU prepends the shared-layout declarations.

BLUR_COMPUTE_WGSL :: #string WGSL
var<workgroup> tile_data: array<array<vec3f, 128>, 4>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) workgroup_id: vec3u,
        @builtin(local_invocation_id) local_id: vec3u) {
    let dims = vec2i(textureDimensions(inTexture));
    let filter_dim = settings.filter_dim;
    let left = (filter_dim - 1) / 2;
    let right = filter_dim - 1 - left;
    let inv_filter = 1.0 / f32(filter_dim);

    let base = vec2i(
        workgroup_id.xy * vec2u(settings.block_dim, 4u) +
        local_id.xy * vec2u(4u, 1u)
    ) - vec2i(left, 0);

    // Every invocation loads its 4x4 patch and reaches the barrier, even at partial image edges.
    for (var row: u32 = 0u; row < 4u; row += 1u) {
        for (var column: u32 = 0u; column < 4u; column += 1u) {
            var load_index = base + vec2i(i32(column), i32(row));
            if (flip != 0u) {
                load_index = load_index.yx;
            }

            let uv = (vec2f(load_index) + vec2f(0.5)) / vec2f(dims);
            tile_data[row][local_id.x * 4u + column] =
                textureSampleLevel(inTexture, blur_sampler, uv, 0.0).rgb;
        }
    }

    workgroupBarrier();

    for (var row: u32 = 0u; row < 4u; row += 1u) {
        for (var column: u32 = 0u; column < 4u; column += 1u) {
            var write_index = base + vec2i(i32(column), i32(row));
            if (flip != 0u) {
                write_index = write_index.yx;
            }

            let center = i32(local_id.x * 4u + column);
            if (center >= left && center < 128 - right &&
                all(write_index >= vec2i(0)) && all(write_index < dims)) {
                var accumulated = vec3f(0.0);
                for (var tap: i32 = 0; tap < filter_dim; tap += 1) {
                    let shared_index = center + tap - left;
                    accumulated += tile_data[row][u32(shared_index)] * inv_filter;
                }
                textureStore(outTexture, write_index, vec4f(accumulated, 1.0));
            }
        }
    }
}
WGSL

BLUR_FRAGMENT_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn main(input: VertexOutput) -> @location(0) vec4f {
    let scale_x = max(aspect, 1.0);
    let scale_y = max(1.0 / aspect, 1.0);
    let uv = vec2f(
        (input.uv.x - 0.5) * scale_x + 0.5,
        (input.uv.y - 0.5) * scale_y + 0.5
    );

    // Clamp before the sample so implicit derivatives stay uniform across the letterbox branch.
    let sampled = textureSample(blur_texture, blur_sampler, clamp(uv, vec2f(0.0), vec2f(1.0)));
    let outside = uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0;
    return select(sampled, vec4f(0.05, 0.05, 0.05, 1.0), outside);
}
WGSL
