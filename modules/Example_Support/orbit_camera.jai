#import "Math";
#import "WGPU_Matrix";

Orbit_Settings :: struct {
    sensitivity: float = 0.005;
    pitch_limit: float = PI / 2 - 0.01;
    min_radius: float = 1;
    max_radius: float; // Zero leaves the upper end unbounded.
    fov: float = PI / 4;
    near: float = 0.1;
    far: float = 1000;
}

Orbit_Camera :: struct {
    settings: Orbit_Settings;
    target: Vector3;
    radius, yaw, pitch: float;
    aspect: float = 1;
    projection: Mat4;
    projection_valid := false;
}

orbit_start :: (eye, target: Vector3, aspect: float, settings: Orbit_Settings = .{}) -> Orbit_Camera {
    camera: Orbit_Camera;
    camera.settings = settings;
    camera.target = target;
    offset := eye - target;
    camera.radius = length(offset);

    if camera.radius > 0 {
        camera.yaw = atan2(offset.x, offset.z);
        camera.pitch = asin(clamp_scalar(offset.y / camera.radius, -1, 1));
    } else {
        camera.radius = settings.min_radius;
    }

    orbit_set_aspect(*camera, ifx aspect > 0 then aspect else 1);
    return camera;
}

orbit_set_aspect :: (camera: *Orbit_Camera, aspect: float) {
    if aspect <= 0 || (camera.projection_valid && camera.aspect == aspect) return;

    camera.aspect = aspect;
    camera.projection = perspective(camera.settings.fov, aspect, camera.settings.near, camera.settings.far);
    camera.projection_valid = true;
}

orbit_eye :: (camera: Orbit_Camera) -> Vector3 {
    planar := camera.radius * cos(camera.pitch);
    return camera.target + xyz(planar * sin(camera.yaw), camera.radius * sin(camera.pitch),
                               planar * cos(camera.yaw));
}

orbit_view :: (camera: Orbit_Camera) -> Mat4 {
    return lookAt(orbit_eye(camera), camera.target, xyz(0, 1, 0));
}

orbit_drag :: (camera: *Orbit_Camera, dx, dy: float) {
    camera.yaw -= dx * camera.settings.sensitivity;
    limit := camera.settings.pitch_limit;
    camera.pitch = clamp_scalar(camera.pitch + dy * camera.settings.sensitivity, -limit, limit);
}

orbit_zoom :: (camera: *Orbit_Camera, delta: float) {
    camera.radius = max(camera.settings.min_radius, camera.radius + delta);
    if camera.settings.max_radius > 0 camera.radius = min(camera.settings.max_radius, camera.radius);
}

// Moves the camera target in its screen-space right/up basis.
camera_translate :: (camera: *Orbit_Camera, dx, dy: float) {
    scale := camera.radius * 0.001;
    right := xyz(cos(camera.yaw), 0, -sin(camera.yaw));
    up := xyz(-sin(camera.yaw) * sin(camera.pitch), cos(camera.pitch),
              -cos(camera.yaw) * sin(camera.pitch));
    camera.target += right * (-dx * scale) + up * (dy * scale);
}

clamp_scalar :: (value, low, high: float) -> float {
    if value < low return low;
    if value > high return high;
    return value;
}
