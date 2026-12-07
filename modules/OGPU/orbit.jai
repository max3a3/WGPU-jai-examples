// Orbit.js' perspective dolly controls. Native event ownership stays with the caller.
Orbit :: struct {
    camera: *Camera;
    target: Vec3;
    ease := 0.25;
    inertia := 0.85;
    rotate_speed := 0.1;
    zoom_speed := 1.0;
    pan_speed := 0.1;
    min_distance := 0.0;
    max_distance := FLOAT32_INFINITY;
    min_polar_angle := 0.0;
    max_polar_angle := PI;
    min_azimuth_angle := -FLOAT32_INFINITY;
    max_azimuth_angle := FLOAT32_INFINITY;
    radius, phi, theta: float;
    target_radius, target_phi, target_theta: float;
    delta_radius := 1.0;
    delta_phi, delta_theta: float;
    pan_delta: Vec3;
}

init_orbit :: (orbit: *Orbit, camera: *Camera, target: Vec3 = .{}) {
    orbit.* = .{};
    orbit.camera = camera;
    orbit.target = target;
    force_orbit_position(orbit);
}

force_orbit_position :: (orbit: *Orbit) {
    offset := orbit.camera.position - orbit.target;
    orbit.radius = max(0.0001, length(offset));
    orbit.theta = atan2(offset.x, offset.z);
    orbit.phi = acos(clamp(offset.y / orbit.radius, -1.0, 1.0));
    orbit.target_radius = orbit.radius;
    orbit.target_theta = orbit.theta;
    orbit.target_phi = orbit.phi;
    look_at(orbit.camera, orbit.target);
}

rotate_orbit :: (orbit: *Orbit, dx, dy, viewport_height: float) {
    if viewport_height <= 0 return;
    orbit.delta_theta -= 2 * PI * dx * orbit.rotate_speed / viewport_height;
    orbit.delta_phi -= 2 * PI * dy * orbit.rotate_speed / viewport_height;
}

// Positive browser deltaY (or downward middle drag) dollies away; magnitude is ignored upstream.
dolly_orbit :: (orbit: *Orbit, delta_y: float) {
    scale := pow(0.95, orbit.zoom_speed);
    if delta_y > 0 orbit.delta_radius /= scale;
    if delta_y < 0 orbit.delta_radius *= scale;
}

pan_orbit :: (orbit: *Orbit, dx, dy, viewport_height: float) {
    if viewport_height <= 0 return;
    camera := orbit.camera;
    distance := length(orbit.target - camera.position) * tan(camera.fov_degrees * PI / 360.0);
    // Orbit.js uses the camera's last composed local right/up columns at event time.
    m := camera.matrix.values;
    factor := 2 * distance * orbit.pan_speed / viewport_height;
    orbit.pan_delta += Vec3.{ m[0], m[1], m[2] } * (-dx * factor);
    orbit.pan_delta += Vec3.{ m[4], m[5], m[6] } * (dy * factor);
}

update_orbit :: (orbit: *Orbit) {
    orbit.target_radius = clamp(orbit.target_radius * orbit.delta_radius,
                                orbit.min_distance, orbit.max_distance);
    orbit.target_theta = clamp(orbit.target_theta + orbit.delta_theta,
                               orbit.min_azimuth_angle, orbit.max_azimuth_angle);
    orbit.target_phi = clamp(orbit.target_phi + orbit.delta_phi,
                             orbit.min_polar_angle + 0.0001, orbit.max_polar_angle - 0.0001);
    orbit.phi += (orbit.target_phi - orbit.phi) * orbit.ease;
    orbit.theta += (orbit.target_theta - orbit.theta) * orbit.ease;
    orbit.radius += (orbit.target_radius - orbit.radius) * orbit.ease;
    orbit.target += orbit.pan_delta;

    sin_phi_radius := orbit.radius * sin(max(0.000001, orbit.phi));
    set_position(*orbit.camera.transform, orbit.target + Vec3.{
        sin_phi_radius * sin(orbit.theta),
        orbit.radius * cos(orbit.phi),
        sin_phi_radius * cos(orbit.theta),
    });
    look_at(orbit.camera, orbit.target);

    orbit.delta_theta *= orbit.inertia;
    orbit.delta_phi *= orbit.inertia;
    orbit.pan_delta *= orbit.inertia;
    orbit.delta_radius = 1;
}
