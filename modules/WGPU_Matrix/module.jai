// A Jai port of the `mat4` surface of wgpu-matrix.
//
// Matrices are 16 floats in column-major order, exactly as WGSL reads a `mat4x4f` and as
// wgpu-matrix stores its `Float32Array`. A `Mat4` can therefore be uploaded to a uniform with no
// transpose:
//
// ```jai,no_run
// wgpu_matrix :: #import "WGPU_Matrix";
//
// Camera :: struct {
//     view: wgpu_matrix.Mat4,
//     projection: wgpu_matrix.Mat4,
// }
// ```
//
// Vectors are Math's `Vector3` and `Vector4`; the module has no vector type of its own. `*` on two
// matrices multiplies them, and `M * Vector4` transforms a column vector.
//
// ```jai,no_run
// view := wgpu_matrix.lookAt(eye, target, Vector3.{ 0, 1, 0 });
// projection := wgpu_matrix.perspective(PI / 4, aspect, 0.1, 1000);
// view_projection := projection * view;
// clip := view_projection * xyzw(world.x, world.y, world.z, 1);
// ```
//
// The function names, argument order and numeric formulas follow the upstream implementation.
// Every function returns its result by value; the upstream optional destination argument is not
// needed in Jai, so `mat4.translate(m, v, dst)` becomes `dst = translate(m, v)`.
//
// Not ported: the mat3/quat/vec2/vec4 APIs, the vector constructors and operators (Math already
// provides them), `fromQuat`, `fromMat3`, `getRotation`, `aim` and `cameraAim`. `axisRotation` and
// `rotation` cover axis-angle rotation.
#import "Math";

#load "mat4_core.jai";
#load "mat4_transform.jai";
#load "mat4_projection.jai";
