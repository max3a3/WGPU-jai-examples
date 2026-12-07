// Fixed camera, cached projection and per-frame model values for Metals.
#import "Math";
#import "WGPU_Matrix";

METALS_CAMERA_POSITION :: xyz(0, 0, 3.8);
METALS_CAMERA_TARGET :: xyz(0, 0, 0);
METALS_CAMERA_UP :: xyz(0, 1, 0);
METALS_CAMERA_UNIFORM :: float32.[
    METALS_CAMERA_POSITION.x, METALS_CAMERA_POSITION.y, METALS_CAMERA_POSITION.z, 1,
];
METALS_LIGHT_DIRECTION :: float32.[0.4, 0.8, 1, 0];
METALS_FOV_Y :: PI / 3.0;
METALS_NEAR :: 0.1;
METALS_FAR :: 100.0;

// Host names match the WGSL variables. Reflected uploads insert the steel cameraPosition gap;
// callers do not carry a dummy padding member.
Scene_Values :: struct {
    model: Mat4;
    viewProjection: Mat4;
    lightDirection: [4] float32;
}

Metals_Camera :: struct {
    view: Mat4;
    view_projection: Mat4;
    width: s32;
    height: s32;
}

metals_camera_start :: (width, height: s32) -> camera: Metals_Camera {
    if width <= 0 width = 1;
    if height <= 0 height = 1;
    camera.view = lookAt(METALS_CAMERA_POSITION, METALS_CAMERA_TARGET, METALS_CAMERA_UP);
    camera.width = width;
    camera.height = height;
    projection := perspective(METALS_FOV_Y, cast(float) width / cast(float) height, METALS_NEAR, METALS_FAR);
    camera.view_projection = projection * camera.view;
    return camera;
}

metals_camera_refresh :: (camera: *Metals_Camera, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;
    if camera.width == width && camera.height == height return true;

    projection := perspective(METALS_FOV_Y, cast(float) width / cast(float) height, METALS_NEAR, METALS_FAR);
    camera.view_projection = projection * camera.view;
    camera.width = width;
    camera.height = height;
    return true;
}

metals_model :: (time_seconds: float) -> Mat4 {
    model := rotateX(IDENTITY, time_seconds * 0.15);
    return rotateY(model, time_seconds * 0.5);
}

metals_scene_values :: (camera: *Metals_Camera, time_seconds: float) -> scene: Scene_Values {
    scene.model = metals_model(time_seconds);
    scene.viewProjection = camera.view_projection;
    scene.lightDirection = METALS_LIGHT_DIRECTION;
    return scene;
}
