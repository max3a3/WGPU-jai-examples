// Perspective picking ray from an NDC cursor position, matching Raycast.castMouse and
// Camera.unproject: unproject (ndc_x, ndc_y, 0.5) through the inverse projection and the camera's
// world matrix, then aim from the camera position. Mesh intersection stays with the caller.

Ray :: struct {
    origin: Vec3;
    direction: Vec3;
}

cast_mouse_ray :: (camera: *Camera, ndc_x, ndc_y: float) -> ray: Ray {
    ray.origin = camera.world_position;

    target := transform_point_mat4(wm.inverse(camera.projection_matrix),
                                   .{ ndc_x, ndc_y, 0.5 });
    target = transform_point_mat4(camera.transform.world_matrix, target);
    ray.direction = target - ray.origin;

    length_direction := length(ray.direction);
    if length_direction > 0.0 ray.direction = ray.direction / length_direction;

    return ray;
}

// One mesh whose local bounds the ray enters. `local_point` is in the mesh's local space and
// `point`/`distance` are world space, measured from the ray origin.
Bounds_Hit :: struct {
    mesh: *Mesh;
    local_point: Vec3;
    point: Vec3;
    distance: float;
}

// Fills `out` with every mesh whose bounds the ray enters, nearest first. Input order breaks ties.
// `max_distance` is a world-space cutoff; zero means unlimited. The cutoff and the hit distance use
// the same world measurement, so scaling the input direction does not change the result. Skips dead
// or null meshes, missing or infinite bounds, instance-stream geometry (base bounds cannot describe
// the offsets) and non-invertible world transforms. Every exit, including a failed query, clears
// `out`. Mesh world matrices must be current.
intersect_bounds :: (ray: Ray, meshes: [] *Mesh, out: *[..]Bounds_Hit,
                     max_distance := 0.0) -> bool {
    if !out return false;
    array_resize(out, 0);

    if !is_finite(ray.origin.x) || !is_finite(ray.origin.y) || !is_finite(ray.origin.z) ||
       !is_finite(ray.direction.x) || !is_finite(ray.direction.y) ||
       !is_finite(ray.direction.z) {
        log_error("OGPU: a bounds query needs a finite ray");
        return false;
    }

    if !is_finite(max_distance) || max_distance < 0.0 {
        log_error("OGPU: a bounds query needs a finite nonnegative distance cutoff");
        return false;
    }

    if length_squared(ray.direction) == 0.0 {
        log_error("OGPU: a bounds query needs a nonzero direction");
        return false;
    }

    for mesh: meshes {
        if !mesh || !mesh.alive || !mesh.geometry || !mesh.geometry.alive continue;
        if mesh.geometry.has_instance_stream continue;
        if mesh.indirect.buffer continue;

        bounds := mesh.geometry.bounds;
        if !is_finite(bounds.radius) continue;

        world := mesh.world_matrix;
        determinant := wm.determinant(world);
        if !is_finite(determinant) || determinant == 0.0 continue;

        inverse := wm.inverse(world);
        local_origin := transform_point_mat4(inverse, ray.origin);
        direction_unscaled := transform_direction_mat4(inverse, ray.direction);
        direction_length := length(direction_unscaled);
        if direction_length == 0.0 || !is_finite(direction_length) continue;
        local_direction := direction_unscaled / direction_length;

        local_distance: float;
        hit := false;

        inside: bool;
        if mesh.geometry.raycast_as_sphere {
            inside = length(local_origin - bounds.center) <= bounds.radius;
        } else {
            inside = local_origin.x >= bounds.min.x && local_origin.x <= bounds.max.x &&
                     local_origin.y >= bounds.min.y && local_origin.y <= bounds.max.y &&
                     local_origin.z >= bounds.min.z && local_origin.z <= bounds.max.z;
        }

        if inside {
            local_distance = 0.0;
            hit = true;
        } else if mesh.geometry.raycast_as_sphere {
            local_distance, hit = intersect_sphere_bounds(bounds, local_origin, local_direction);
        } else {
            local_distance, hit = intersect_box_bounds(bounds, local_origin, local_direction);
        }

        if !hit continue;

        local_point := local_origin + local_direction * local_distance;
        world_point := transform_point_mat4(world, local_point);
        if !vec3_finite(world_point) || !vec3_finite(local_point) continue;

        world_distance := length(world_point - ray.origin);
        if !is_finite(world_distance) continue;
        if max_distance > 0.0 && world_distance > max_distance continue;

        array_add(out, Bounds_Hit.{
            mesh = mesh,
            local_point = local_point,
            point = world_point,
            distance = world_distance,
        });
    }

    for index: 1..out.count - 1 {
        current := out.data[index];
        previous := index - 1;

        while previous >= 0 && out.data[previous].distance > current.distance {
            out.data[previous + 1] = out.data[previous];
            previous -= 1;
        }

        out.data[previous + 1] = current;
    }

    return true;
}

#scope_file

// wgpu-matrix vec3.transformMat4: an implicit w = 1, a divide by the resulting w, and a fallback
// to 1 for a zero homogeneous coordinate.
transform_point_mat4 :: (m: Mat4, v: Vec3) -> Vec3 {
    values := m.values;
    w := values[3] * v.x + values[7] * v.y + values[11] * v.z + values[15];
    if w == 0.0 w = 1.0;

    return .{
        (values[0] * v.x + values[4] * v.y + values[8] * v.z + values[12]) / w,
        (values[1] * v.x + values[5] * v.y + values[9] * v.z + values[13]) / w,
        (values[2] * v.x + values[6] * v.y + values[10] * v.z + values[14]) / w,
    };
}

vec3_finite :: (v: Vec3) -> bool {
    return is_finite(v.x) && is_finite(v.y) && is_finite(v.z);
}

transform_direction_mat4 :: (m: Mat4, v: Vec3) -> Vec3 {
    values := m.values;

    return .{
        values[0] * v.x + values[4] * v.y + values[8] * v.z,
        values[1] * v.x + values[5] * v.y + values[9] * v.z,
        values[2] * v.x + values[6] * v.y + values[10] * v.z,
    };
}

// The nearest nonnegative entry into the sphere. The caller handles an origin already inside.
intersect_sphere_bounds :: (bounds: Geometry_Bounds, origin, direction: Vec3) -> t: float, hit: bool {
    offset := bounds.center - origin;
    tca := dot_product(offset, direction);
    perpendicular := offset - direction * tca;
    perpendicular_squared := dot_product(perpendicular, perpendicular);
    radius_squared := bounds.radius * bounds.radius;

    if perpendicular_squared > radius_squared return 0.0, false;

    half_chord := sqrt(max(0.0, radius_squared - perpendicular_squared));
    near := tca - half_chord;
    far := tca + half_chord;

    if near < 0.0 && far < 0.0 return 0.0, false;
    if near < 0.0 return far, true;

    return near, true;
}

// Inclusive slab test. Zero direction components must lie inside their slab, which handles the
// zero-thickness quad without multiplying by infinity.
intersect_box_bounds :: (bounds: Geometry_Bounds, origin, direction: Vec3) -> t: float, hit: bool {
    t_min := -FLOAT32_INFINITY;
    t_max := FLOAT32_INFINITY;

    if !box_slab(origin.x, direction.x, bounds.min.x, bounds.max.x, *t_min, *t_max) return 0.0, false;
    if !box_slab(origin.y, direction.y, bounds.min.y, bounds.max.y, *t_min, *t_max) return 0.0, false;
    if !box_slab(origin.z, direction.z, bounds.min.z, bounds.max.z, *t_min, *t_max) return 0.0, false;

    if t_max < 0.0 return 0.0, false;
    if t_min >= 0.0 return t_min, true;

    return t_max, true;
}

box_slab :: (origin, direction, low, high: float, t_min: *float, t_max: *float) -> bool {
    if direction == 0.0 return origin >= low && origin <= high;

    near := (low - origin) / direction;
    far := (high - origin) / direction;
    if near > far {
        swap := near;
        near = far;
        far = swap;
    }

    t_min.* = max(t_min.*, near);
    t_max.* = min(t_max.*, far);

    return t_min.* <= t_max.*;
}
