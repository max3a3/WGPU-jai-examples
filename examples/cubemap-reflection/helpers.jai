// Shader math shared by the subdivision compute source, plus the CPU half-float packing used for
// the seed icosphere. Mirrors helpers.ts.

#import "Math";
#import "Float16";
f16 :: #import "Float16";

HELPER_WGSL :: #string WGSL
fn unpack_vec2u(packed: vec2u) -> vec4f {
    return vec4f(unpack2x16float(packed.x), unpack2x16float(packed.y));
}

fn pack_vec2u(value: vec4f) -> vec2u {
    return vec2u(pack2x16float(value.xy), pack2x16float(value.zw));
}

fn average_normal(v1: vec4f, v2: vec4f, v3: vec4f) -> vec4f {
    let edge1 = v2.xyz - v1.xyz;
    let edge2 = v3.xyz - v1.xyz;
    return vec4f(normalize(cross(edge1, edge2)), 0.0);
}

fn calculate_midpoint(v1: vec4f, v2: vec4f) -> vec4f {
    return vec4f((v1.xyz + v2.xyz) * 0.5, 1.0);
}
WGSL

// Two float16 values in one u32: x in the low half, y in the high half (pack2x16float order).
pack_half2 :: (x, y: float) -> u32 {
    low := cast(u32) cast,force(u16) f16.float32_to_float16(x);
    high := cast(u32) cast,force(u16) f16.float32_to_float16(y);
    return low | (high << 16);
}

unpack_half2 :: (packed: u32) -> Vector2 {
    return .{
        f16.float16_to_float32(cast,force(f16.Float16) cast(u16) (packed & 0xffff)),
        f16.float16_to_float32(cast,force(f16.Float16) cast(u16) (packed >> 16)),
    };
}

pack_vertex :: (position: Vector3, normal: Vector4) -> ComputeVertex {
    return .{
        position_xy = pack_half2(position.x, position.y),
        position_zw = pack_half2(position.z, 1.0),
        normal_xy = pack_half2(normal.x, normal.y),
        normal_zw = pack_half2(normal.z, normal.w),
    };
}
