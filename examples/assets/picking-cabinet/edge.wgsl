// Full-screen outline. The mask is the selected geometry's white silhouette; every pixel outside
// it within two pixels of a mask texel becomes orange, and everything else is discarded.

@fragment
fn main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pos = vec2i(position.xy);
    let size = vec2i(textureDimensions(mask, 0));

    if (textureLoad(mask, pos, 0).a > 0.0) {
        discard;
    }

    let start = max(pos - vec2i(2), vec2i(0));
    let end = min(pos + vec2i(2), size - vec2i(1));
    var hit = false;
    for (var y = start.y; y <= end.y; y = y + 1) {
        for (var x = start.x; x <= end.x; x = x + 1) {
            if (textureLoad(mask, vec2i(x, y), 0).a > 0.0) {
                hit = true;
            }
        }
    }

    if (!hit) {
        discard;
    }
    return vec4f(1.0, 0.5, 0.0, 1.0);
}
