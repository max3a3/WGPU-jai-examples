// Required-override coverage for the point-light smoke. The default scene runs at 100 / 32; this
// rebuilds the three pipelines at 200 / 16 with matching face projections and disk, renders, and
// restores the defaults. A dropped or misdirected override either fails pipeline creation (the
// overrides have no defaults) or changes the frame.
#import "Extensions/WebGPU";

SMOKE_VARIANT_SHADOW_FAR :: 200.0;

SMOKE_VARIANT_PCF_SAMPLES :: 16;

// Writes the six face cameras and the sample disk for the scene's current far plane and count.
smoke_write_shadow_inputs :: (root: *tgpu.Root, scene: *Point_Light_Scene) -> bool {
    matrices := point_light_shadow_matrices(point_light_position(), scene.shadow_far);

    for index: 0..5 {
        data: Point_Light_Camera_Data;
        data.view_projection = matrices[index];

        if !tgpu.write(root, scene.face_cameras[index], data) return false;
    }

    samples: Point_Light_Samples;
    samples.items = point_light_pcf_samples(scene.pcf_samples);

    return tgpu.write(root, scene.samples, samples);
}

// Releases and recreates all three pipelines for the scene's current constant inputs, then rebinds
// the states.
smoke_rebuild_pipelines :: (root: *tgpu.Root, scene: *Point_Light_Scene) -> bool {
    tgpu.release(*scene.shadow_pipeline);
    tgpu.release(*scene.scene_pipeline);
    tgpu.release(*scene.marker_pipeline);

    if !smoke_write_shadow_inputs(root, scene) return false;

    return create_point_light_pipelines(root, scene);
}

smoke_pipeline_constants :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                             scene: *Point_Light_Scene, frame: *Point_Light_Frame,
                             checks: *s64, failures: *s64) -> bool {
    aspect := cast(float) frame.width / cast(float) frame.height;

    if !write_point_light_instances(root, scene, 0.0) return false;
    if !write_point_light_camera(root, scene, aspect) return false;

    default_frame := smoke_render(instance, device, root, scene, frame);
    defer array_free(default_frame);

    #if tgpu.LEDGER_DEBUG {
        before := tgpu.rootLiveCount(root);
    }

    scene.shadow_far = SMOKE_VARIANT_SHADOW_FAR;
    scene.pcf_samples = SMOKE_VARIANT_PCF_SAMPLES;

    if !smoke_rebuild_pipelines(root, scene) return false;

    check(checks, failures, scene.shadow_pipeline.pipeline != null &&
                           scene.scene_pipeline.pipeline != null &&
                           scene.marker_pipeline.pipeline != null,
          "the 200 / 16 pipelines were not created");

    variant_frame := smoke_render(instance, device, root, scene, frame);
    defer array_free(variant_frame);

    check(checks, failures, variant_frame.count == default_frame.count &&
                           covered_pixels(variant_frame) > 2000 &&
                           has_warm_pixel(variant_frame),
          "the 200 / 16 variant did not render the lit scene");
    check(checks, failures, frames_differ(default_frame, variant_frame, 2) > 0,
          "the SHADOW_FAR and PCF_SAMPLES overrides did not change the frame");

    scene.shadow_far = POINT_LIGHT_SHADOW_FAR;
    scene.pcf_samples = POINT_LIGHT_PCF_SAMPLES;

    if !smoke_rebuild_pipelines(root, scene) return false;

    restored := smoke_render(instance, device, root, scene, frame);
    defer array_free(restored);

    check(checks, failures, restored.count == default_frame.count &&
                           frames_differ(default_frame, restored, 0) == 0,
          "restoring the 100 / 32 constants did not reproduce the frame");

    #if tgpu.LEDGER_DEBUG {
        check(checks, failures, tgpu.rootLiveCount(root) == before,
              "the pipeline rebuild changed the live record count from % to %", before,
              tgpu.rootLiveCount(root));
    }

    return true;
}

#scope_file

tgpu :: #import "T_WGPU";
