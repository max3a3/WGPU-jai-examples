// Non-indexed unit-cube geometry, mirroring geometry.ts.
//
// Six faces expand to 36 vertices in the source's face and corner order. Positions span -0.5..+0.5
// and each vertex repeats its face normal.


VERTS_PER_CUBE :: 36;

create_cube_geometry :: () -> vertices: [..]Vertex {
    faces: [6][3] float = .[
        float.[0, 0, 1],
        float.[0, 0, -1],
        float.[0, 1, 0],
        float.[0, -1, 0],
        float.[1, 0, 0],
        float.[-1, 0, 0],
    ];

    corners: [6][2] float = .[
        float.[-1, -1],
        float.[1, -1],
        float.[1, 1],
        float.[-1, -1],
        float.[1, 1],
        float.[-1, 1],
    ];

    for normal: faces {
        abs_n: [3] float = .[abs(normal[0]), abs(normal[1]), abs(normal[2])];

        tangent: [3] float;
        bitangent: [3] float;

        if abs_n[2] == 1.0 {
            tangent = .[1, 0, 0];
            bitangent = .[0, 1, 0];
        } else if abs_n[1] == 1.0 {
            tangent = .[1, 0, 0];
            bitangent = .[0, 0, 1];
        } else {
            tangent = .[0, 0, 1];
            bitangent = .[0, 1, 0];
        }

        center: [3] float = .[normal[0] * 0.5, normal[1] * 0.5, normal[2] * 0.5];

        for corner: corners {
            u := corner[0];
            v := corner[1];

            array_add(*vertices, Vertex.{
                position = .{
                    center[0] + (tangent[0] * u + bitangent[0] * v) * 0.5,
                    center[1] + (tangent[1] * u + bitangent[1] * v) * 0.5,
                    center[2] + (tangent[2] * u + bitangent[2] * v) * 0.5,
                },
                normal = .{ normal[0], normal[1], normal[2] },
            });
        }
    }

    return vertices;
}
