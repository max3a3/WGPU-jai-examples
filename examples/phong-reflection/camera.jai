// Orbit camera for the phong-reflection example. The parameters match
// `ts-reference/phong-reflection.ts` and the `common/setup-orbit-camera` helper: yaw and pitch are
// derived from the initial eye minus the target, the view comes from `wgpu-matrix`'s `lookAt`, and
// the projection is cached until the drawable aspect changes.
#import "Basic";
#import "Math";
#import "WGPU_Matrix";

// Orbit controls.
PHONG_PITCH_LIMIT :: PI / 2 - 0.01;

PHONG_MIN_ZOOM :: 8;

PHONG_MAX_ZOOM :: 40;

phong_camera_support :: #import "Example_Support";

// Eye position (w = 1) and the combined view-projection matrix: 80 bytes, offsets 0 and 16.
Phong_Camera_Data :: struct {
    position: [4] float32;
    view_projection: Mat4;
}

phong_camera_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Camera", 80, .[
        tgpu.uniformVec4f("position", 0),
        tgpu.uniformMat4x4f("view_projection", 16),
    ]);
}

Phong_Camera :: phong_camera_support.Orbit_Camera;

phong_camera_start :: (eye, target: Vector3, aspect: float) -> Phong_Camera {
    return phong_camera_support.orbit_start(eye, target, aspect, .{ pitch_limit = PHONG_PITCH_LIMIT, min_radius = PHONG_MIN_ZOOM, max_radius = PHONG_MAX_ZOOM });
}

phong_camera_data :: (camera: Phong_Camera) -> Phong_Camera_Data {
    data: Phong_Camera_Data;
    eye := phong_camera_support.orbit_eye(camera);

    data.position = float32.[eye.x, eye.y, eye.z, 1.0];
    data.view_projection = multiply(camera.projection, phong_camera_support.orbit_view(camera));

    return data;
}

phong_camera_zoom :: (camera: *Phong_Camera, wheel_delta: s32) {
    phong_camera_support.orbit_zoom(camera, phong_clamp(-cast(float) wheel_delta, -60.0, 60.0) * 0.05);
}

#scope_file
tgpu :: #import "T_WGPU";

phong_clamp :: (value, low, high: float) -> float {
    if value < low return low;
    if value > high return high;
    return value;
}
