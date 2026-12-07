// Shared cabinet vertex entry. TypeGPU prepends the shared-layout declarations for `obj` and
// `camera`; this file is separate from the fragment source because each stage gets its own
// generated declarations.

struct CabinetVertexInput {
    @location(0) position: vec3f,
    @location(1) color: vec4f,
};

struct CabinetVertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
};

@vertex
fn main(input: CabinetVertexInput) -> CabinetVertexOutput {
    var output: CabinetVertexOutput;
    output.position = camera.viewProjection * obj.world * vec4f(input.position, 1.0);
    output.color = input.color;
    return output;
}
