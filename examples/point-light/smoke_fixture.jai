// Per-face shadow fixture for the point-light smoke. One arm per cube face places a blocker
// between the light and a receiver slab and renders the main pass from between them. A working
// face leaves the centre shadowed; a missing, swapped or mirrored face leaves it lit.
#import "Basic";
#import "Math";
#import "Extensions/WebGPU";

SMOKE_SHADOW_RGB :: s32.[26, 13, 8];

SMOKE_LIT_RGB :: s32.[255, 140, 87];

// Renders one shadowed arm and one unoccluded control per face, then measures the PCF penumbra.
smoke_shadow_faces :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                       scene: *Point_Light_Scene, frame: *Point_Light_Frame,
                       checks: *s64, failures: *s64) -> bool {
    faces := point_light_faces();
    centre_base := ((cast(s64) frame.height / 2) * frame.width + frame.width / 2) * 4;

    for index: 0..5 {
        direction := faces[index].direction;
        u, v := point_light_arm_basis(direction);

        if !point_light_upload_arm(root, scene, direction, u, v, xyz(0, 0, 0)) return false;
        if !tgpu.write(root, scene.camera, point_light_arm_camera(direction, u, v,
                                                                 frame.width, frame.height)) {
            return false;
        }

        shadowed := smoke_render(instance, device, root, scene, frame);
        defer array_free(shadowed);

        check(checks, failures, shadowed.count == frame.width * frame.height * 4,
              "face %: the shadowed frame has % bytes", index, shadowed.count);

        if shadowed.count != frame.width * frame.height * 4 return false;

        shadowed_ok := pixel_near(shadowed, centre_base, SMOKE_SHADOW_RGB, 14);
        centre := pixel_at(shadowed, frame.width, frame.width / 2, frame.height / 2);

        check(checks, failures, shadowed_ok,
              "face % is lit at the centre (%, %, %); its radial depth is missing, swapped or mirrored",
              index, centre[0], centre[1], centre[2]);

        // Control: the blocker is off the light-receiver ray, so the same pixel is lit.
        if !point_light_upload_arm(root, scene, direction, u, v, u * 3.0) return false;

        control := smoke_render(instance, device, root, scene, frame);
        defer array_free(control);

        lit_ok := control.count == shadowed.count &&
                  pixel_near(control, centre_base, SMOKE_LIT_RGB, 20) &&
                  frames_differ(shadowed, control, 4) > 0;

        check(checks, failures, lit_ok, "face %: the unoccluded control is not lit", index);

        if index == 0 {
            // A widened disk makes the penumbra measurable; the reference radius is restored below.
            wide := point_light_initial_shadow_params();
            wide.disk_radius = 0.05;

            if !tgpu.write(root, scene.shadow_params, wide) return false;
            if !point_light_upload_arm(root, scene, direction, u, v, xyz(0, 0, 0)) return false;

            penumbra := smoke_render(instance, device, root, scene, frame);
            defer array_free(penumbra);

            intermediate := intermediate_pixels(penumbra, frame.width, frame.height);

            check(checks, failures, intermediate > 0,
                  "PCF produced no intermediate visibility pixels (% of % pixels)",
                  intermediate, frame.width * frame.height);

            if !tgpu.write(root, scene.shadow_params, point_light_initial_shadow_params()) return false;
        }
    }

    return true;
}
