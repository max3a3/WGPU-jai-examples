// Orbit camera for the point-light example. The parameters match `ts-reference/point-light.ts`:
// the eye starts at (9, 8, -9), the target is the origin and the view comes from `wgpu-matrix`'s
// `lookAt`. The projection is cached until the drawable aspect changes.
#import "Basic";
#import "Math";
#import "WGPU_Matrix";

POINT_LIGHT_PITCH_LIMIT :: PI / 2 - 0.1;

POINT_LIGHT_MAX_ZOOM :: 60;

POINT_LIGHT_INITIAL_EYE :: xyz(9, 8, -9);

point_light_camera_support :: #import "Example_Support";

// One mat4x4f: 64 bytes, one column-major view-projection.
Point_Light_Camera_Data :: struct {
    view_projection: Mat4;
}

point_light_camera_record :: () -> tgpu.Uniform_Record {
    return tgpu.uniformRecord("Camera", 64, .[
        tgpu.uniformMat4x4f("view_projection", 0),
    ]);
}

Point_Light_Camera :: point_light_camera_support.Orbit_Camera;

point_light_camera_start :: (eye, target: Vector3, aspect: float) -> Point_Light_Camera {
    return point_light_camera_support.orbit_start(eye, target, aspect, .{
        pitch_limit = POINT_LIGHT_PITCH_LIMIT,
        max_radius = POINT_LIGHT_MAX_ZOOM,
    });
}

point_light_camera_data :: (camera: Point_Light_Camera) -> Point_Light_Camera_Data {
    data: Point_Light_Camera_Data;
    data.view_projection = multiply(camera.projection, point_light_camera_support.orbit_view(camera));

    return data;
}

point_light_camera_zoom :: (camera: *Point_Light_Camera, wheel_delta: s32) {
    point_light_camera_support.orbit_zoom(camera, -cast(float) wheel_delta * 0.01);
}

#scope_file
tgpu :: #import "T_WGPU";
