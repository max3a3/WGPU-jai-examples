// WGSL snippets shared by the simulation and render stages, mirroring `tgsl-helpers.ts`.
// Compose them with the stage source; each file owns its own copy of the relevant helper.

PROJECT_POINT_ON_LINE_WGSL :: #string WGSL
fn projectPointOnLine(point: vec3f, line: Line3) -> vec3f {
    let pointVector = point - line.origin;
    let projection = dot(pointVector, line.dir);
    return line.origin + line.dir * projection;
}
WGSL

POS_AND_NORMAL_WGSL :: #string WGSL
struct PosAndNormal {
    position: vec3f,
    normal: vec3f,
};
WGSL

APPLY_SIN_WAVE_WGSL :: #string WGSL
fn applySinWave(index: u32, vertex: PosAndNormal, time: f32) -> PosAndNormal {
    let a = -60.1;
    let b = 0.8;
    let c = 6.1;

    var posMod = vec3f(0.0, 0.0, 0.0);
    posMod.z = sin(f32(index) + (time / a + vertex.position.x) / b) / c;

    let coeff = cos(f32(index) + (time / a + vertex.position.x) / b) / c;
    let newOX = normalize(vec3f(1.0, 0.0, coeff));
    let newOZ = vec3f(-newOX.z, 0.0, newOX.x);
    let newNormalXZ = newOX * vertex.normal.x + newOZ * vertex.normal.z;

    let wavedNormal = vec3f(newNormalXZ.x, vertex.normal.y, newNormalXZ.z);
    let wavedPosition = vertex.position + posMod;

    return PosAndNormal(wavedPosition, wavedNormal);
}
WGSL
