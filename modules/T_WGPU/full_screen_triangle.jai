// The shared three-vertex full-screen triangle stage. It takes no vertex buffer or attributes and
// produces framebuffer UVs with (0,0) at the top-left and (1,1) at the bottom-right.

fullScreenTriangle :: () -> VertexFn {
    source := #string WGSL
        struct VertexOutput {
            @builtin(position) position: vec4f,
            @location(0) uv: vec2f,
        };

        @vertex
        fn main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
            var positions = array<vec2f, 3>(
                vec2f(-1.0, -1.0),
                vec2f( 3.0, -1.0),
                vec2f(-1.0,  3.0),
            );
            var uvs = array<vec2f, 3>(
                vec2f(0.0,  1.0),
                vec2f(2.0,  1.0),
                vec2f(0.0, -1.0),
            );
            var output: VertexOutput;
            output.position = vec4f(positions[vertex_index], 0.0, 1.0);
            output.uv = uvs[vertex_index];
            return output;
        }
    WGSL

    return vertexFn(source);
}
