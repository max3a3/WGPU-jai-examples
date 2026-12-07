// Static Game of Life WGSL. Pipeline factories prepend group 0 bindings current, next,
// tgpu_sampler and source, plus the group 1 uniforms each composed source names.
//
// Helpers and entry fragments are composed at compile time, so the client owns no joined strings.

String :: #import "String";

// Cheap deterministic per-cell hash; only the low bit is used as a coin flip.
GOL_HASH_WGSL :: #string WGSL
fn cellHash(x: u32, y: u32, seed: u32) -> u32 {
    var h = x * 0x27d4eb2du + y * 0x165667b1u + seed;
    h = (h ^ (h >> 15u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}
WGSL

GOL_SHIFT_WGSL :: #string WGSL
fn shiftLeft(center: u32, left: u32) -> u32 {
    return (center << 1u) | (left >> 31u);
}

fn shiftRight(center: u32, right: u32) -> u32 {
    return (center >> 1u) | (right << 31u);
}
WGSL

// Distance from p to the segment a-b. A stationary stroke has zero length.
GOL_BRUSH_WGSL :: #string WGSL
fn sdLine(p: vec2f, a: vec2f, b: vec2f) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let baLengthSquared = dot(ba, ba);
    var h = 0.0;
    if (baLengthSquared > 0.0) {
        h = clamp(dot(pa, ba) / baLengthSquared, 0.0, 1.0);
    }
    return length(pa - ba * h);
}

fn getBrushRadius(radiusNorm: f32, size: f32) -> f32 {
    let halfPixelRadius = 0.5 / size;
    let maxRadius = sqrt(2.0);
    return mix(halfPixelRadius, maxRadius, radiusNorm);
}
WGSL

GOL_DISPLAY_HELPERS_WGSL :: #string WGSL
// Signed distance to a rounded box with half-extents b and corner radius r.
fn sdRoundedBox2d(p: vec2f, b: vec2f, r: f32) -> f32 {
    let q = abs(p) - b + vec2f(r);
    return length(max(q, vec2f(0.0))) +
           min(max(q.x, q.y), 0.0) - r;
}

// Reads one cell out of the packed state texture.
fn sampleBitpacked(sampleUv: vec2f, size: f32) -> u32 {
    // Clamp pixel coordinates before integer conversion so UV 1 stays on the final cell.
    let pixelCoord = clamp(sampleUv * size, vec2f(0.0), size - vec2f(1.0));
    let cellCoord = vec2u(pixelCoord);
    let cellX = cellCoord.x;
    let cellY = cellCoord.y;
    let packedX = cellX >> 5u;
    let bitIndex = cellX & 31u;
    let packed = textureLoad(source, vec2i(i32(packedX), i32(cellY))).x;
    return (packed >> bitIndex) & 1u;
}
WGSL

GOL_RANDOM_INIT_WGSL :: #string WGSL
// Seed every packed texel with 32 random bits, one per cell.
@compute @workgroup_size(8, 8, 1)
fn randomInit(@builtin(global_invocation_id) gid: vec3u) {
    let gameSize = game_size;
    let packedWidth = gameSize >> 5u;
    if (gid.x >= packedWidth || gid.y >= gameSize) {
        return;
    }

    var packed = 0u;
    for (var i: u32 = 0u; i < 32u; i += 1u) {
        if ((cellHash(gid.x * 32u + i, gid.y, seed) & 1u) == 1u) {
            packed = packed | (1u << i);
        }
    }

    textureStore(next, vec2i(i32(gid.x), i32(gid.y)), vec4u(packed, 0u, 0u, 0u));
}
WGSL

GOL_STEP_WGSL :: #string WGSL
// One step of Conway's rules for 32 cells at once. Four gathers fetch the 3x3 packed
// neighbourhood; shifts align rows and a Wallace tree counts eight neighbours per bit.
@compute @workgroup_size(16, 16, 1)
fn bitpackedStep(@builtin(global_invocation_id) gid: vec3u) {
    let gameSize = game_size;
    let packedWidth = gameSize >> 5u;
    if (gid.x >= packedWidth || gid.y >= gameSize) {
        return;
    }

    let texelSize = vec2f(1.0 / f32(packedWidth), 1.0 / f32(gameSize));
    let uv = vec2f(f32(gid.x), f32(gid.y)) * texelSize;

    let g1 = textureGather(0u, current, tgpu_sampler, uv);
    let g2 = textureGather(0u, current, tgpu_sampler, uv + vec2f(texelSize.x, 0.0));
    let g3 = textureGather(0u, current, tgpu_sampler, uv + vec2f(0.0, texelSize.y));
    let g4 = textureGather(0u, current, tgpu_sampler, uv + texelSize);

    // Gather layout relative to uv: .w=(x,y) .z=(x+1,y) .x=(x,y+1) .y=(x+1,y+1).
    let tl = g1.w;
    let tc = g1.z;
    let tr = g2.z;
    let ml = g1.x;
    let mc = g1.y;
    let mr = g2.y;
    let bl = g3.x;
    let bc = g3.y;
    let br = g4.y;

    let nw = shiftLeft(tc, tl);
    let n = tc;
    let ne = shiftRight(tc, tr);
    let w = shiftLeft(mc, ml);
    let e = shiftRight(mc, mr);
    let sw = shiftLeft(bc, bl);
    let s = bc;
    let se = shiftRight(bc, br);

    // Full adders: three inputs become a sum bit and a carry bit.
    let l1SumA = nw ^ n ^ ne;
    let l1CarryA = (nw & n) | (ne & (nw ^ n));
    let l1SumB = w ^ e ^ sw;
    let l1CarryB = (w & e) | (sw & (w ^ e));
    let l1SumC = s ^ se;
    let l1CarryC = s & se;

    let bit0 = l1SumA ^ l1SumB ^ l1SumC;
    let l2CarryA = (l1SumA & l1SumB) | (l1SumC & (l1SumA ^ l1SumB));
    let l2SumB = l1CarryA ^ l1CarryB ^ l1CarryC;
    let l2CarryB = (l1CarryA & l1CarryB) | (l1CarryC & (l1CarryA ^ l1CarryB));
    let bit1 = l2CarryA ^ l2SumB;
    let l3CarryA = l2CarryA & l2SumB;
    let bit2 = l2CarryB ^ l3CarryA;
    let bit3 = l2CarryB & l3CarryA;

    // Survive on 2 or 3 neighbours, or be born on exactly 3.
    let nextValue = bit1 & ~bit2 & ~bit3 & (bit0 | mc);
    textureStore(next, vec2i(i32(gid.x), i32(gid.y)), vec4u(nextValue, 0u, 0u, 0u));
}
WGSL

GOL_PAINT_WGSL :: #string WGSL
// Paint the brush stroke into the packed state, keeping untouched bits.
@compute @workgroup_size(8, 8, 1)
fn paintStroke(@builtin(global_invocation_id) gid: vec3u) {
    let gameSize = game_size;
    let packedWidth = gameSize >> 5u;
    if (gid.x >= packedWidth || gid.y >= gameSize) {
        return;
    }

    let size = f32(gameSize);
    let radius = getBrushRadius(stroke.radius, size);
    let currentWord = textureLoad(current, vec2u(gid.x, gid.y), 0).x;

    var affectedMask = 0u;
    var newValues = 0u;
    for (var i: u32 = 0u; i < 32u; i += 1u) {
        let cellX = f32(gid.x) * 32.0 + f32(i) + 0.5;
        let cellY = f32(gid.y) + 0.5;
        let uv = vec2f(cellX, cellY) / size;

        if (sdLine(uv, stroke.start, stroke.end) <= radius) {
            let bit = 1u << i;
            affectedMask = affectedMask | bit;

            if (stroke.mode == 0u) {
                newValues = newValues | bit;
            } else if (stroke.mode == 2u) {
                if ((cellHash(gid.x * 32u + i, gid.y, seed) & 1u) == 1u) {
                    newValues = newValues | bit;
                }
            }
        }
    }

    let result = (currentWord & (affectedMask ^ 0xffffffffu)) | (newValues & affectedMask);
    textureStore(next, vec2i(i32(gid.x), i32(gid.y)), vec4u(result, 0u, 0u, 0u));
}
WGSL

GOL_DISPLAY_WGSL :: #string WGSL
// This interface must match TypeGPU's fullScreenTriangle vertex output.
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@fragment
fn main(input: VertexOutput) -> @location(0) vec4f {
    let size = f32(game_size);
    let uv = input.uv;

    let halfView = 0.5 / zoom.level;
    let clampedCenter = clamp(
        vec2f(zoom.centerX, zoom.centerY),
        vec2f(halfView),
        vec2f(1.0 - halfView)
    );

    let minimapMin = vec2f(0.78, 0.78);
    let minimapMax = vec2f(0.98, 0.98);
    let minimapSize = 0.2;

    let inMinimap = zoom.enabled == 1u &&
                    uv.x >= minimapMin.x && uv.x <= minimapMax.x &&
                    uv.y >= minimapMin.y && uv.y <= minimapMax.y;

    if (inMinimap) {
        let localUv = (uv - minimapMin) / minimapSize;

        let edgeDist = sdRoundedBox2d(localUv - vec2f(0.5), vec2f(0.5), 0.02);
        if (edgeDist > -0.02) {
            let alpha = 1.0 - smoothstep(0.0, 0.02, edgeDist);
            return vec4f(0.5, 0.5, 0.5, alpha);
        }

        let viewSize = 1.0 / zoom.level;
        let dist = sdRoundedBox2d(localUv - clampedCenter, vec2f(viewSize / 2.0), 0.01);

        let borderWidth = 0.015;
        if (dist > -borderWidth && dist < borderWidth) {
            let borderColor = mix(
                vec4f(0.769, 0.392, 1.0, 1.0),
                vec4f(0.114, 0.447, 0.941, 1.0),
                localUv.x
            );
            let alpha = 1.0 - smoothstep(0.0, borderWidth, abs(dist));
            return vec4f(borderColor.x, borderColor.y, borderColor.z, alpha);
        }

        let value = sampleBitpacked(localUv, size);
        let alive = vec4f(localUv.x / 2.5, localUv.y / 2.5, (1.0 - localUv.x) / 2.5, 0.8);
        return select(vec4f(0.0, 0.0, 0.0, 0.8), alive, value == 1u);
    }

    var sampleUv = vec2f(uv);
    if (zoom.enabled == 1u) {
        sampleUv = (uv - vec2f(0.5)) / zoom.level + clampedCenter;
    }

    let value = sampleBitpacked(sampleUv, size);
    let alive = normalize(
        vec4f(sampleUv.x / 1.5, sampleUv.y / 1.5, 1.0 - sampleUv.x / 1.5, 1.0)
    );
    return select(vec4f(0.0), alive, value == 1u);
}
WGSL

// One composed stage source per pipeline: helpers first, then its single entry point.
GOL_INIT_SOURCE :: #run String.join(GOL_HASH_WGSL, "\n", GOL_RANDOM_INIT_WGSL);

GOL_STEP_SOURCE :: #run String.join(GOL_SHIFT_WGSL, "\n", GOL_STEP_WGSL);

GOL_PAINT_SOURCE :: #run String.join(GOL_HASH_WGSL, "\n", GOL_BRUSH_WGSL, "\n", GOL_PAINT_WGSL);

GOL_DISPLAY_SOURCE :: #run String.join(GOL_DISPLAY_HELPERS_WGSL, "\n", GOL_DISPLAY_WGSL);
