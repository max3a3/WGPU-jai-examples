// Point-light scene geometry and animation. Section order follows
// `ts-reference/point-light.ts`: box geometry, scene boxes, model matrices, shadow faces and the
// PCF disk. This file is CPU-only so the tests can load it without a GPU.
#import "Basic";
#import "Math";
#import "WGPU_Matrix";

POINT_LIGHT_ORBITING_CUBES :: 10;
POINT_LIGHT_STATIC_CUBES :: 2;
POINT_LIGHT_INSTANCE_COUNT :: 12;

POINT_LIGHT_CUBE_VERTEX_COUNT :: 24;
POINT_LIGHT_CUBE_INDEX_COUNT :: 36;

POINT_LIGHT_PCF_SAMPLES :: 32;
POINT_LIGHT_SHADOW_FAR :: 100.0;
POINT_LIGHT_DISK_RADIUS :: 0.01;
POINT_LIGHT_NORMAL_BIAS_BASE :: 0.027;
POINT_LIGHT_NORMAL_BIAS_SLOPE :: 0.335;

// Two vec3f at offsets 0 and 12: a 24-byte reflected vertex record.
Point_Light_Vertex :: struct {
    position: [3] float32;
    normal: [3] float32;
}

// A model matrix as four vec4f columns, matching the instance vertex stream.
Point_Light_Instance :: struct {
    column1: [4] float32;
    column2: [4] float32;
    column3: [4] float32;
    column4: [4] float32;
}

Point_Light_Box :: struct {
    position: Vector3;
    rotation: Vector3;
    scale: Vector3;
}

Point_Light_Geometry :: struct {
    vertices: [POINT_LIGHT_CUBE_VERTEX_COUNT] Point_Light_Vertex;
    indices: [POINT_LIGHT_CUBE_INDEX_COUNT] u16;
    vertex_count: s64;
    index_count: s64;
}

// The unit cube in [-0.5, 0.5]: four vertices per face with a shared face normal, and the
// reference's `0, 1, 2, 1, 3, 2` winding per face.
point_light_box_geometry :: () -> Point_Light_Geometry {
    geometry: Point_Light_Geometry;

    point_light_add_face(*geometry, 2, 1, 0, -1, 1, 1);   // +X
    point_light_add_face(*geometry, 2, 1, 0, 1, 1, -1);   // -X
    point_light_add_face(*geometry, 0, 2, 1, 1, 1, 1);    // +Y
    point_light_add_face(*geometry, 0, 2, 1, 1, -1, -1);  // -Y
    point_light_add_face(*geometry, 0, 1, 2, 1, 1, 1);    // +Z
    point_light_add_face(*geometry, 0, 1, 2, -1, 1, -1);  // -Z

    return geometry;
}

// Two static boxes (the slab and the floor) followed by ten orbiting cubes.
point_light_initial_boxes :: () -> [POINT_LIGHT_INSTANCE_COUNT] Point_Light_Box {
    boxes: [POINT_LIGHT_INSTANCE_COUNT] Point_Light_Box;

    boxes[0].scale = xyz(3, 1, 0.2);
    boxes[1].position = xyz(0, -0.5, 0);
    boxes[1].scale = xyz(10, 0.1, 10);

    for index: 0..POINT_LIGHT_ORBITING_CUBES - 1 {
        angle := cast(float) index / cast(float) POINT_LIGHT_ORBITING_CUBES * 2.0 * PI;
        box_index := POINT_LIGHT_STATIC_CUBES + index;

        boxes[box_index].position = xyz(cos(angle) * 4.0, 0.5, sin(angle) * 4.0);
        boxes[box_index].scale = xyz(0.5, 0.5, 0.5);
    }

    return boxes;
}

// Animates the ten orbiting cubes; the slab and floor stay put.
point_light_update_boxes :: (boxes: *[POINT_LIGHT_INSTANCE_COUNT] Point_Light_Box, time: float) {
    for index: 0..POINT_LIGHT_ORBITING_CUBES - 1 {
        box_index := POINT_LIGHT_STATIC_CUBES + index;
        offset := cast(float) index / cast(float) POINT_LIGHT_ORBITING_CUBES * 2.0 * PI;
        angle := time * 0.5 + offset;
        radius := 4.0 + sin(time * 2.0 + offset * 3.0) * 0.5;

        boxes.*[box_index].position = xyz(cos(angle) * radius,
                                          2.0 + sin(time * 1.5 + offset * 2.0) * 1.5,
                                          sin(angle) * radius);
        boxes.*[box_index].rotation = xyz(time, time * 0.5, 0);
    }
}

// The reference model matrix: translation * rotationZ * rotationY * rotationX * scale.
point_light_model_matrix :: (box: Point_Light_Box) -> Mat4 {
    model := translation(box.position);
    model = multiply(model, rotationZ(box.rotation.z));
    model = multiply(model, rotationY(box.rotation.y));
    model = multiply(model, rotationX(box.rotation.x));

    return multiply(model, scaling(box.scale));
}

// The four model columns as the instance vertex stream uploads them.
point_light_instance :: (model: Mat4) -> Point_Light_Instance {
    instance: Point_Light_Instance;
    instance.column1 = .[model.values[0], model.values[1], model.values[2], model.values[3]];
    instance.column2 = .[model.values[4], model.values[5], model.values[6], model.values[7]];
    instance.column3 = .[model.values[8], model.values[9], model.values[10], model.values[11]];
    instance.column4 = .[model.values[12], model.values[13], model.values[14], model.values[15]];

    return instance;
}

// Fills the instance records for the current boxes.
point_light_fill_instances :: (boxes: *[POINT_LIGHT_INSTANCE_COUNT] Point_Light_Box,
                               instances: *[POINT_LIGHT_INSTANCE_COUNT] Point_Light_Instance) {
    for index: 0..POINT_LIGHT_INSTANCE_COUNT - 1 {
        instances.*[index] = point_light_instance(point_light_model_matrix(boxes.*[index]));
    }
}

// The light's fixed world position.
point_light_position :: () -> Vector3 {
    return xyz(4.5, 1.0, 4.0);
}

Point_Light_Face :: struct {
    direction: Vector3;
    up: Vector3;
}

// Cube faces in the reference's layer order: -X, +X, +Y, -Y, +Z, -Z.
point_light_faces :: () -> [6] Point_Light_Face {
    faces: [6] Point_Light_Face;

    faces[0].direction = xyz(-1, 0, 0);
    faces[0].up = xyz(0, 1, 0);
    faces[1].direction = xyz(1, 0, 0);
    faces[1].up = xyz(0, 1, 0);
    faces[2].direction = xyz(0, 1, 0);
    faces[2].up = xyz(0, 0, -1);
    faces[3].direction = xyz(0, -1, 0);
    faces[3].up = xyz(0, 0, 1);
    faces[4].direction = xyz(0, 0, 1);
    faces[4].up = xyz(0, 1, 0);
    faces[5].direction = xyz(0, 0, -1);
    faces[5].up = xyz(0, 1, 0);

    return faces;
}

// One 90 degree view-projection per face, all looking outward from `light`.
point_light_shadow_matrices :: (light: Vector3, far: float = POINT_LIGHT_SHADOW_FAR) -> [6] Mat4 {
    matrices: [6] Mat4;
    faces := point_light_faces();

    for index: 0..5 {
        face := faces[index];
        view := lookAt(light, light + face.direction, face.up);
        projection := perspective(PI / 2.0, 1.0, 0.1, far);
        matrices[index] = multiply(projection, view);
    }

    return matrices;
}

// The golden-angle disk used by the PCF taps. Entries past `count` stay zero so a smaller variant
// fits the uniform array sized for the bound `POINT_LIGHT_PCF_SAMPLES`.
point_light_pcf_samples :: (count: s64 = POINT_LIGHT_PCF_SAMPLES) -> [POINT_LIGHT_PCF_SAMPLES][4] float32 {
    samples: [POINT_LIGHT_PCF_SAMPLES][4] float32;

    for index: 0..count - 1 {
        theta := cast(float) index * cast(float) 2.3999632;
        radius := sqrt(cast(float) index / cast(float) count);
        samples[index] = .[cos(theta) * radius, sin(theta) * radius, 0, 0];
    }

    return samples;
}

#scope_file

// One cube face. `u`, `v` and `w` pick the position axes; `depth` is the face's half extent sign.
point_light_add_face :: (geometry: *Point_Light_Geometry, u, v, w: s32, udir, vdir, depth: float) {
    vertex_offset := geometry.vertex_count;

    for iy: 0..1 {
        for ix: 0..1 {
            vertex: Point_Light_Vertex;
            vertex.position[u] = (cast(float) ix - 0.5) * udir;
            vertex.position[v] = (cast(float) iy - 0.5) * vdir;
            vertex.position[w] = 0.5 * point_light_sign(depth);
            vertex.normal[w] = point_light_sign(depth);
            geometry.vertices[vertex_offset] = vertex;
            vertex_offset += 1;
        }
    }

    base := cast(u16) geometry.vertex_count;
    pattern := u16.[0, 1, 2, 1, 3, 2];

    for offset: pattern {
        geometry.indices[geometry.index_count] = base + offset;
        geometry.index_count += 1;
    }

    geometry.vertex_count += 4;
}

point_light_sign :: (value: float) -> float {
    if value < 0 return -1.0;
    return 1.0;
}
