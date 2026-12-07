// Reference pick compute entry: one invocation loads the selected ID texel into the scalar result.
// TypeGPU prepends the shared-layout declarations for `ids`, `pixel` and `result`.

@compute @workgroup_size(1)
fn main() {
    result[0] = textureLoad(ids, vec2i(pixel.x, pixel.y), 0).x;
}
