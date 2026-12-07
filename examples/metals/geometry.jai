// CPU-only radius-0.8 sphere from webgpu-utils' createSphereVertices. The returned dynamic arrays
// belong to the caller; generation does not create or upload any GPU resources.
#import "Basic";
#import "Math";

mg_SUBDIVISIONS_AXIS :: 48;
mg_SUBDIVISIONS_HEIGHT :: 24;
mg_VERTICES_AROUND :: mg_SUBDIVISIONS_AXIS + 1;
mg_VERTEX_COUNT :: mg_VERTICES_AROUND * (mg_SUBDIVISIONS_HEIGHT + 1);
mg_INDEX_COUNT :: mg_SUBDIVISIONS_AXIS * mg_SUBDIVISIONS_HEIGHT * 6;
mg_RADIUS :: cast(float64) 0.8;
mg_PI :: cast(float64) 3.141592653589793238462643383279502884;

mg_Vertex :: struct {
    position: Vector3;
    normal: Vector3;
}

#assert size_of(mg_Vertex) == 24;

mg_Sphere :: struct {
    vertices: [..] mg_Vertex;
    indices: [..] u16;
    vertex_count: s64;
    index_count: s64;
}

mg_create_sphere :: () -> sphere: mg_Sphere {
    array_resize(*sphere.vertices, mg_VERTEX_COUNT, false);
    array_resize(*sphere.indices, mg_INDEX_COUNT, false);
    sphere.vertex_count = sphere.vertices.count;
    sphere.index_count = sphere.indices.count;

    // TypeScript computes in JS doubles and stores Float32; preserve that rounding boundary.
    for latitude: 0..mg_SUBDIVISIONS_HEIGHT {
        for longitude: 0..mg_SUBDIVISIONS_AXIS {
            u := cast(float64) longitude / cast(float64) mg_SUBDIVISIONS_AXIS;
            v := cast(float64) latitude / cast(float64) mg_SUBDIVISIONS_HEIGHT;
            theta := (2 * mg_PI) * u;
            phi := mg_PI * v;
            sin_theta := sin(theta);
            cos_theta := cos(theta);
            sin_phi := sin(phi);
            cos_phi := cos(phi);
            ux := cos_theta * sin_phi;
            uy := cos_phi;
            uz := sin_theta * sin_phi;
            vertex := mg_Vertex.{
                position = xyz(cast(float32) (mg_RADIUS * ux),
                               cast(float32) (mg_RADIUS * uy),
                               cast(float32) (mg_RADIUS * uz)),
                normal = xyz(cast(float32) ux, cast(float32) uy, cast(float32) uz),
            };
            sphere.vertices[latitude * mg_VERTICES_AROUND + longitude] = vertex;
        }
    }

    // Upstream emits indices longitude-major and retains the degenerate pole triangles.
    index_cursor: s64;
    for longitude: 0..mg_SUBDIVISIONS_AXIS - 1 {
        for latitude: 0..mg_SUBDIVISIONS_HEIGHT - 1 {
            a := cast(u16) (latitude * mg_VERTICES_AROUND + longitude);
            b := cast(u16) (latitude * mg_VERTICES_AROUND + longitude + 1);
            c := cast(u16) ((latitude + 1) * mg_VERTICES_AROUND + longitude);
            d := cast(u16) ((latitude + 1) * mg_VERTICES_AROUND + longitude + 1);
            sphere.indices[index_cursor] = a;
            sphere.indices[index_cursor + 1] = b;
            sphere.indices[index_cursor + 2] = c;
            sphere.indices[index_cursor + 3] = c;
            sphere.indices[index_cursor + 4] = b;
            sphere.indices[index_cursor + 5] = d;
            index_cursor += 6;
        }
    }

    return sphere;
}

mg_release_sphere :: (sphere: *mg_Sphere) {
    array_reset(*sphere.vertices);
    array_reset(*sphere.indices);
    sphere.* = .{};
}
