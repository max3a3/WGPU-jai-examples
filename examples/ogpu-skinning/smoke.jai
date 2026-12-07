#import "Basic"()(MEMORY_DEBUGGER = true, VISUALIZE_MEMORY_DEBUGGER = false);
#import "Math";
#import "Extensions/WebGPU";
support :: #import "Example_Support";
#load "skinning.jai";
#load "input.jai";

checks, failures: s64;

main :: () {
    ok := run_smoke();
    report := make_leak_report();
    count, bytes: s64;
    for summary: report.sorted_summaries {
        count += summary.count;
        bytes += summary.bytes;
    }
    if count != 0 log_leak_report(report);
    print("ogpu skinning smoke memory: % allocations, % bytes leaked\n", count, bytes);
    deinit(*report);
    if !ok || count != 0 exit(1);
}

run_smoke :: () -> bool {
    instance := wgpuCreateInstance(null);
    if !instance return false;
    defer wgpuInstanceRelease(instance);
    adapter := webgpu_request_adapter(instance);
    if !adapter return false;
    defer wgpuAdapterRelease(adapter);
    device := support.request_device(instance, adapter);
    if !device return false;
    defer wgpuDeviceRelease(device);
    queue := wgpuDeviceGetQueue(device);
    defer wgpuQueueRelease(queue);

    wgpuDevicePushErrorScope(device, .Validation);
    ok := run_checks(instance, device, queue);
    error_type, message := webgpu_pop_error_scope(instance, device);
    check(error_type == .NoError, "WebGPU validation: %: %", error_type, message);
    print("ogpu skinning smoke: % checks, % failed\n", checks, failures);
    return ok && failures == 0;
}

run_checks :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue) -> bool {
    gpu: ogpu.GPU_Context;
    if !ogpu.init_gpu_context(*gpu, device, queue) return false;

    rig, rig_ok := load_snout_rig(SKINNING_RIG_ASSET);
    defer free_snout_rig(*rig);
    if !check(rig_ok, "could not decode the Snout rig") return false;
    check_shapes(*rig);

    if !check_parented_fixture(instance, device, queue, *gpu) return false;
    if !check_animation_fixture() return false;
    if !check_animation_init_safety() return false;
    if !check_animation_inputs() return false;
    if !check_skin_validation(device, *gpu) return false;

    client: Skinning;
    defer deinit(*client);
    if !check(init(*client, .{ device = device, queue = queue, format = .RGBA8Unorm },
                   320, 240), "client init failed") return false;
    check_reflection(*client);
    check_animation_parity(*client, *rig);
    check(client.skin.pose_dirty && !ogpu.skin_recording_pending(*client.skin),
          "a fresh skin is not dirty");
    check(!ogpu.skin_commit(*client.skin) && client.skin.pose_dirty,
          "commit without a recorded pose cleared the dirty state");
    check_skin_oracle(instance, device, queue, *client, *rig);

    return check_frames(instance, device, queue, *client);
}

// Production shapes from the Snout files.
check_shapes :: (rig: *Snout_Rig_File) {
    check(rig.position.count == 126_900 && rig.normal.count == 126_900 && rig.uv.count == 84600,
          "rig vertex arrays differ");
    check(rig.skinIndex.count == 169_200 && rig.skinWeight.count == 169_200,
          "skin attribute arrays differ");
    check(rig.rig.bones.count == 70 && rig.rig.bindPose.position.count == 210 &&
          rig.rig.bindPose.quaternion.count == 280 && rig.rig.bindPose.scale.count == 210,
          "rig bone arrays differ");
    for bone: rig.rig.bones {
        check(bone.parent == -1, "'%' unexpectedly has a parent", bone.name);
    }
    clip, clip_ok := load_snout_animation(SKINNING_ANIM_ASSET);
    defer free_snout_animation(*clip);
    check(clip_ok && clip.frames.count == 11, "animation frame count differs");
    if clip_ok && clip.frames.count == 11 {
        check(clip.frames[0].position.count == 210 && clip.frames[0].quaternion.count == 280 &&
              clip.frames[0].scale.count == 210, "animation frame arrays differ");
    }
}

// A parented rig with an ancestor and authored inverse binds; Snout is all roots.
Skin_Fixture :: struct {
    skin: ogpu.Skin;
    data: ogpu.Skin_Data;
    arrays: Fixture_Arrays;
    proxy: ogpu.Transform;
    cache: ogpu.Layout_Cache;
}

// Owns the fixture's attribute storage so the skin's borrowed slices stay valid.
Fixture_Arrays :: struct {
    position, normal, weight, bind_position, bind_quaternion, bind_scale: [..] float;
    bone_index: [..] u32;
}

check_parented_fixture :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                           gpu: ogpu.GPU_Context) -> bool {
    fixture: Skin_Fixture;
    defer {
        ogpu.destroy_skin(*fixture.skin);
        ogpu.destroy_layout_cache(*fixture.cache);
        free_fixture_data(*fixture.data, *fixture.arrays);
        ogpu.deinit_transform(*fixture.proxy);
    }

    if !check(ogpu.init_layout_cache(*fixture.cache, *gpu), "fixture cache failed") return false;
    build_fixture_data(*fixture.data, *fixture.arrays);

    code, loaded := load_asset(SKINNING_COMPUTE_ASSET);
    defer array_free(code);
    if !check(loaded, "missing skin compute asset") return false;

    if !check(ogpu.init_skin(*fixture.skin, *gpu, .{
        label = "fixture", data = *fixture.data, code = cast(string) code,
        cache = *fixture.cache,
    }), "fixture skin init failed") return false;

    check(fixture.skin.pose_transforms.count == 3 &&
          fixture.skin.pose_transforms[0] == fixture.skin.ancestors[0] &&
          fixture.skin.pose_transforms[1] == fixture.skin.bones[0],
          "pose transform order differs");
    check(abs(fixture.skin.inverse_bind[0].values[0] - 1.0) < 0.0001,
          "authored inverse bind was not used");

    unparented: [..] float;
    defer array_free(unparented);
    array_resize(*unparented, fixture.skin.bone_matrices.count);

    check(ogpu.skin_update_bones(*fixture.skin) == .UPLOADED, "fixture bind pose did not upload");
    for value, index: fixture.skin.bone_matrices unparented[index] = value;

    ogpu.init_transform(*fixture.proxy);
    ogpu.set_position(*fixture.proxy, .{ 0, -1, 0 });
    ogpu.set_scale(*fixture.proxy, .{ 0.01, 0.01, 0.01 });
    ogpu.update_matrix_world(*fixture.proxy, true);
    if !check(ogpu.set_parent(*fixture.skin.root, *fixture.proxy), "fixture parenting failed") return false;

    check(ogpu.skin_update_bones(*fixture.skin) == .UPLOADED, "fixture pose did not upload");
    for value, index: fixture.skin.bone_matrices {
        check(abs(value - unparented[index]) < 0.0005,
              "skin matrix % moved with the mesh transform: % vs %", index, value, unparented[index]);
    }

    options := ogpu.Skin_Options.{
        label = "fixture", data = *fixture.data, code = cast(string) code, cache = *fixture.cache,
    };
    check(!ogpu.init_skin(*fixture.skin, *gpu, options), "live skin re-init was accepted");
    check(fixture.skin.alive && fixture.skin.kernel.pipeline != null,
          "a refused re-init damaged the live skin");

    if !check_fixture_seam(instance, device, queue, *fixture) return false;

    ogpu.destroy_skin(*fixture.skin);
    check(!fixture.skin.alive, "destroyed skin stayed alive");
    check(ogpu.init_skin(*fixture.skin, *gpu, options), "re-init after teardown failed");

    return true;
}

// The clip fixture wraps over the whole frame count, clamps when not looping, and rejects a frame
// whose arrays do not match its transforms.
check_animation_fixture :: () -> bool {
    transforms: [2] ogpu.Transform;
    defer {
        ogpu.deinit_transform(*transforms[0]);
        ogpu.deinit_transform(*transforms[1]);
    }
    ogpu.init_transform(*transforms[0]);
    ogpu.init_transform(*transforms[1]);

    positions: [3][6] float = .[
        .[0, 0, 0, 0, 0, 0],
        .[3, 0, 0, 0, 0, 0],
        .[0, 4, 0, 0, 0, 0],
    ];
    scales: [3][6] float = .[
        .[1, 1, 1, 1, 1, 1],
        .[2, 2, 2, 1, 1, 1],
        .[1, 1, 1, 1, 1, 1],
    ];
    quaternions: [3][8] float = .[
        .[0, 0, 0, 1, 0, 0, 0, 1],
        .[0, 0, 0.7071068, 0.7071068, 0, 0, 0, 1],
        .[0, 0, 1, 0, 0, 0, 0, 1],
    ];

    clip: ogpu.Animation_Clip;
    defer array_free(clip.frames);
    for frame: 0..2 {
        array_add(*clip.frames, ogpu.Animation_Keyframe.{
            position = positions[frame], quaternion = quaternions[frame], scale = scales[frame],
        });
    }

    pointer_array: [2]*ogpu.Transform = .[*transforms[0], *transforms[1]];
    animation: ogpu.Animation;
    defer ogpu.destroy_animation(*animation);
    if !check(ogpu.init_animation(*animation, .{
        label = "fixture", clip = *clip, transforms = pointer_array,
    }), "fixture animation init failed") return false;
    ogpu.animation_set_fps(*animation, 1.0);

    animation.elapsed = 0;
    ogpu.animation_update(*animation, 1.0, true);
    check_close(transforms[0].position.x, 0.0, 0.0001, "fixture frame 0");
    check_close(transforms[1].position.x, 0.0, 0.0001, "fixture frame 0 target 1");

    animation.elapsed = 0.5;
    ogpu.animation_update(*animation, 1.0, true);
    check_close(transforms[0].position.x, 1.5, 0.0001, "fixture half frame");
    check_close(transforms[0].scale.x, 1.5, 0.0001, "fixture half-frame scale");

    // 2.5 wraps over three frames: frame 2 -> frame 0.
    animation.elapsed = 2.5;
    ogpu.animation_update(*animation, 1.0, true);
    check_close(transforms[0].position.x, 0.0, 0.0001, "fixture seam x");
    check_close(transforms[0].position.y, 2.0, 0.0001, "fixture seam y");

    animation.loop = false;
    animation.elapsed = 9.0;
    ogpu.animation_update(*animation, 1.0, true);
    check_close(transforms[0].position.y, 4.0, 0.0001, "non-looping clamp");

    mismatched: ogpu.Animation_Clip;
    defer array_free(mismatched.frames);
    array_add(*mismatched.frames, ogpu.Animation_Keyframe.{
        position = positions[0], quaternion = quaternions[0], scale = .[1, 1, 1],
    });
    broken: ogpu.Animation;
    defer ogpu.destroy_animation(*broken);
    check(!ogpu.init_animation(*broken, .{
        label = "broken", clip = *mismatched, transforms = pointer_array,
    }), "a mismatched animation frame was accepted");

    return true;
}


// Initialization and cleanup: a failed init leaves an empty object, live re-init is refused, and a
// destroyed animation can be initialized again.
check_animation_init_safety :: () -> bool {
    transforms: [2] ogpu.Transform;
    defer {
        ogpu.deinit_transform(*transforms[0]);
        ogpu.deinit_transform(*transforms[1]);
    }
    ogpu.init_transform(*transforms[0]);
    ogpu.init_transform(*transforms[1]);

    positions: [6] float = .[0, 0, 0, 0, 0, 0];
    clip: ogpu.Animation_Clip;
    defer array_free(clip.frames);
    array_add(*clip.frames, ogpu.Animation_Keyframe.{
        position = positions, quaternion = float.[0, 0, 0, 1, 0, 0, 0, 1],
        scale = float.[1, 1, 1, 1, 1, 1],
    });

    valid: [2]*ogpu.Transform = .[*transforms[0], *transforms[1]];
    options := ogpu.Animation_Options.{ label = "safe", clip = *clip, transforms = valid };
    animation: ogpu.Animation;
    defer ogpu.destroy_animation(*animation);

    if !check(ogpu.init_animation(*animation, options), "safe animation init failed") return false;
    check(!ogpu.init_animation(*animation, options), "live animation re-init was accepted");
    check(animation.alive && animation.transforms.count == 2 && animation.clip == *clip,
          "a refused re-init damaged the live animation");

    ogpu.destroy_animation(*animation);
    check(!animation.alive && animation.transforms.count == 0 && animation.transforms.data == null,
          "destroy did not clear the animation");
    check(ogpu.init_animation(*animation, options), "re-init after teardown failed");

    partial: ogpu.Animation;
    defer ogpu.destroy_animation(*partial);
    bad_targets: [2]*ogpu.Transform = .[*transforms[0], null];
    check(!ogpu.init_animation(*partial, .{
        label = "partial", clip = *clip, transforms = bad_targets,
    }), "a null target was accepted");
    check(!partial.alive && partial.transforms.count == 0 && partial.transforms.data == null,
          "a failed init left a populated transform array");
    ogpu.destroy_animation(*partial);
    check(partial.transforms.data == null, "destroying an empty animation changed it");

    return true;
}

// Playback inputs: paused fps, the lower clamp, invalid state, zero blend weight and two-clip blends.
check_animation_inputs :: () -> bool {
    transforms: [2] ogpu.Transform;
    defer {
        ogpu.deinit_transform(*transforms[0]);
        ogpu.deinit_transform(*transforms[1]);
    }
    ogpu.init_transform(*transforms[0]);
    ogpu.init_transform(*transforms[1]);

    clip: ogpu.Animation_Clip;
    defer array_free(clip.frames);
    for frame: 0..2 {
        positions: [3][6] float = .[
            .[0, 0, 0, 0, 0, 0],
            .[3, 0, 0, 0, 0, 0],
            .[0, 4, 0, 0, 0, 0],
        ];
        array_add(*clip.frames, ogpu.Animation_Keyframe.{
            position = positions[frame], quaternion = float.[0, 0, 0, 1, 0, 0, 0, 1],
            scale = float.[1, 1, 1, 1, 1, 1],
        });
    }

    pointer_array: [2]*ogpu.Transform = .[*transforms[0], *transforms[1]];
    animation: ogpu.Animation;
    defer ogpu.destroy_animation(*animation);
    if !check(ogpu.init_animation(*animation, .{
        label = "inputs", clip = *clip, transforms = pointer_array,
    }), "inputs animation init failed") return false;

    ogpu.animation_set_fps(*animation, 0.0);
    fps, fps_ok := ogpu.animation_fps(*animation);
    check(fps_ok && fps == 0.0, "a set fps of 0 did not report as paused");

    animation.loop = false;
    animation.elapsed = -1.0;
    check(ogpu.animation_update(*animation, 1.0, true), "lower-clamp update failed");
    check_close(transforms[0].position.x, 0.0, 0.0001, "negative elapsed did not clamp to frame 0");

    animation.elapsed = FLOAT32_NAN;
    check(!ogpu.animation_update(*animation, 1.0, true), "non-finite elapsed was sampled");

    animation.elapsed = 0.0;
    animation.loop = true;
    check(!ogpu.animation_update(*animation, 0.0, false), "zero blend weight was sampled");

    // Two clips: the first forces its pose, the second blends by its share of the running total.
    zero_clip: ogpu.Animation_Clip;
    ten_clip: ogpu.Animation_Clip;
    defer array_free(zero_clip.frames);
    defer array_free(ten_clip.frames);
    zero_position: [6] float;
    ten_position: [6] float = .[10, 0, 0, 0, 0, 0];
    array_add(*zero_clip.frames, ogpu.Animation_Keyframe.{
        position = zero_position, quaternion = float.[0, 0, 0, 1, 0, 0, 0, 1],
        scale = float.[1, 1, 1, 1, 1, 1],
    });
    array_add(*ten_clip.frames, ogpu.Animation_Keyframe.{
        position = ten_position, quaternion = float.[0, 0, 0, 1, 0, 0, 0, 1],
        scale = float.[1, 1, 1, 1, 1, 1],
    });

    first: ogpu.Animation;
    second: ogpu.Animation;
    defer ogpu.destroy_animation(*first);
    defer ogpu.destroy_animation(*second);
    if !check(ogpu.init_animation(*first, .{
        label = "zero", clip = *zero_clip, transforms = pointer_array,
    }) && ogpu.init_animation(*second, .{
        label = "ten", clip = *ten_clip, transforms = pointer_array,
    }), "blend animations failed") return false;

    first.weight = 1.0;
    second.weight = 1.0;
    ogpu.animation_update(*first, 1.0, true);
    ogpu.animation_update(*second, 2.0, false);
    check_close(transforms[0].position.x, 5.0, 0.0001, "equal two-clip blend");

    first.weight = 0.25;
    second.weight = 0.75;
    ogpu.animation_update(*first, 0.25, true);
    ogpu.animation_update(*second, 1.0, false);
    check_close(transforms[0].position.x, 7.5, 0.0001, "weighted two-clip blend");

    return true;
}

// The nonuniform parented fixture at the clip seam, with values generated independently from the
// JS Animation/matrix math. Exercises palette entries and deformed vertices through the GPU path.
check_fixture_seam :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                       fixture: Skin_Fixture) -> bool {
    positions: [3][6] float = .[
        .[1, 0, 0, 0, 0, 0],
        .[3, 0, 0, 1, 1, 0],
        .[0, 4, 0, 2, 0, 1],
    ];
    scales: [3][6] float = .[
        .[1, 1, 1, 1, 1, 1],
        .[2, 2, 2, 1, 1, 1],
        .[1, 1, 1, 0.5, 1, 2],
    ];
    quaternions: [3][8] float = .[
        .[0, 0.2588190, 0, 0.9659258, 0, 0, 0, 1],
        .[0.5, 0, 0, 0.8660254, 0, 0, 0.3826834, 0.9238795],
        .[0, 0, 0.7071068, 0.7071068, 0, 1, 0, 0],
    ];

    clip: ogpu.Animation_Clip;
    defer array_free(clip.frames);
    for frame: 0..2 {
        array_add(*clip.frames, ogpu.Animation_Keyframe.{
            position = positions[frame], quaternion = quaternions[frame], scale = scales[frame],
        });
    }

    animation: ogpu.Animation;
    defer ogpu.destroy_animation(*animation);
    if !check(ogpu.init_animation(*animation, .{
        label = "fixture-seam", clip = *clip, transforms = fixture.skin.bones,
    }), "seam animation init failed") return false;
    ogpu.animation_set_fps(*animation, 1.0);
    ogpu.skin_add_animation(*fixture.skin, *animation);

    animation.elapsed = 2.5;
    if !check(ogpu.skin_update(*fixture.skin), "seam skin update failed") return false;

    check_close(fixture.skin.bones[0].position.x, 0.5, 0.0001, "seam bone 0 x");
    check_close(fixture.skin.bones[0].position.y, 2.0, 0.0001, "seam bone 0 y");
    check_close(fixture.skin.bones[1].position.z, 0.5, 0.0001, "seam bone 1 z");
    check_close(fixture.skin.bones[1].scale.x, 0.75, 0.0001, "seam bone 1 scale x");
    check_quat(fixture.skin.bones[0].quaternion, .[0, 0.1410709, 0.3854130, 0.9118968],
               "seam bone 0 quaternion");
    check_quat(fixture.skin.bones[1].quaternion, .[0, 0.7071068, 0, 0.7071068],
               "seam bone 1 quaternion");

    expected_palette: [2][16] float = .[
        .[0.663112, 0.702914, -0.257284, 0, -0.702914, 0.702914, 0.108741, 0,
          0.257284, 0.108741, 0.960198, 0, 0.5, 2, 5, 1],
        .[-0.192963, -0.081556, -0.720148, 0, -0.702914, 0.702914, 0.108741, 0,
          0.994668, 1.054371, -0.385926, 0, 1.291754, 2.757284, 5.222815, 1],
    ];
    for bone: 0..1 {
        for component: 0..15 {
            check_close(fixture.skin.bone_matrices[bone * 16 + component],
                        expected_palette[bone][component], 0.001,
                        tprint("seam palette %/%", bone, component));
        }
    }

    expected_positions: [4][3] float = .[
        .[0.500000, 2.000000, 5.000000],
        .[1.130951, 2.689321, 4.622691],
        .[-0.202914, 2.702914, 5.108741],
        .[1.054013, 3.973791, 5.018568],
    ];
    expected_normals: [4][3] float = .[
        .[-0.702914, 0.702914, 0.108741],
        .[0.138593, 0.269901, -0.848791],
        .[0.257284, 0.108741, 0.960198],
        .[0.142479, 0.961287, -0.407405],
    ];

    positions_bytes, positions_ok := read_storage(instance, device, queue,
                                                  fixture.skin.skinned_position.buffer,
                                                  fixture.skin.skinned_position.byte_size);
    defer array_free(positions_bytes);
    normals_bytes, normals_ok := read_storage(instance, device, queue,
                                              fixture.skin.skinned_normal.buffer,
                                              fixture.skin.skinned_normal.byte_size);
    defer array_free(normals_bytes);
    if !check(positions_ok && normals_ok, "fixture readback failed") return false;

    for vertex: 0..3 {
        for component: 0..2 {
            check_close(float_at(positions_bytes, vertex * 3 + component),
                        expected_positions[vertex][component], 0.001,
                        tprint("seam position %/%", vertex, component));
            check_close(float_at(normals_bytes, vertex * 3 + component),
                        expected_normals[vertex][component], 0.001,
                        tprint("seam normal %/%", vertex, component));
        }
    }

    // The label getter and same-label replacement keep one insertion-order slot.
    check(ogpu.skin_get_animation(*fixture.skin, "fixture-seam") == *animation,
          "skin animation getter failed");
    replacement_clip: ogpu.Animation_Clip;
    defer array_free(replacement_clip.frames);
    zeros: [6] float;
    array_add(*replacement_clip.frames, ogpu.Animation_Keyframe.{
        position = zeros, quaternion = float.[0, 0, 0, 1, 0, 0, 0, 1],
        scale = float.[1, 1, 1, 1, 1, 1],
    });
    replacement: ogpu.Animation;
    defer ogpu.destroy_animation(*replacement);
    if !check(ogpu.init_animation(*replacement, .{
        label = "fixture-seam", clip = *replacement_clip, transforms = fixture.skin.bones,
    }), "replacement animation init failed") return false;
    ogpu.skin_add_animation(*fixture.skin, *replacement);
    check(fixture.skin.animations.count == 1 &&
          ogpu.skin_get_animation(*fixture.skin, "fixture-seam") == *replacement,
          "same-label replacement changed the slot");

    return true;
}

check_quat :: (actual: ogpu.Quat, expected: [4]float, message: string) -> bool {
    dot := actual.x * expected[0] + actual.y * expected[1] + actual.z * expected[2] +
           actual.w * expected[3];
    return check(abs(dot) > 0.9999, "%: got (%, %, %, %)", message, actual.x, actual.y, actual.z,
                 actual.w);
}

// Malformed rigs fail before any GPU allocation.
check_skin_validation :: (device: WGPUDevice, gpu: ogpu.GPU_Context) -> bool {
    cache: ogpu.Layout_Cache;
    defer ogpu.destroy_layout_cache(*cache);
    if !ogpu.init_layout_cache(*cache, *gpu) return false;

    code, loaded := load_asset(SKINNING_COMPUTE_ASSET);
    defer array_free(code);
    if !check(loaded, "missing skin compute asset") return false;

    short: ogpu.Skin_Data;
    short_arrays: Fixture_Arrays;
    defer free_fixture_data(*short, *short_arrays);
    build_fixture_data(*short, *short_arrays);
    short.normal.count = 3;

    bad_index: ogpu.Skin_Data;
    bad_arrays: Fixture_Arrays;
    defer free_fixture_data(*bad_index, *bad_arrays);
    build_fixture_data(*bad_index, *bad_arrays);
    bad_index.bone_index[3] = 99;

    cycle: ogpu.Skin_Data;
    cycle_arrays: Fixture_Arrays;
    defer free_fixture_data(*cycle, *cycle_arrays);
    build_fixture_data(*cycle, *cycle_arrays);
    cycle.bones[0].parent = 1;

    cases: [3]*ogpu.Skin_Data = .[*short, *bad_index, *cycle];
    labels: [3] string = .["short arrays", "bad index", "parent cycle"];

    for data, index: cases {
        skin: ogpu.Skin;
        defer ogpu.destroy_skin(*skin);
        check(!ogpu.init_skin(*skin, *gpu, .{
            label = labels[index], data = data, code = cast(string) code, cache = *cache,
        }), "'%' malformed rig was accepted", labels[index]);
    }

    return true;
}

check_reflection :: (client: *Skinning) {
    check(client.character_geometry.vertex_count == 42300 &&
          client.character_geometry.instance_count == 1 &&
          client.character_geometry.index_buffer == null &&
          client.character_geometry.buffers.count == 3,
          "character geometry is not a non-indexed bind-pose mesh");
    check(client.floor_geometry.vertex_count == 4 && client.floor_geometry.index_count == 6 &&
          client.floor_geometry.primitive_kind == .PLANE,
          "shadow plane differs");

    shader := client.character_shader;
    check(shader.bindings.count == 4, "character shader does not bind four resources");
    if shader.bindings.count == 4 {
        check_binding(shader, "positionBuffer", 0, .STORAGE_READ, .BUFFER, .Vertex, 4);
        check_binding(shader, "normalBuffer", 1, .STORAGE_READ, .BUFFER, .Vertex, 4);
        check_binding(shader, "textureSampler", 2, .UNIFORM, .SAMPLER, .Fragment, 0);
        check_binding(shader, "tMap", 3, .UNIFORM, .TEXTURE_2D, .Fragment, 0);
    }

    floor := client.floor_shader;
    check(floor.bindings.count == 2, "floor shader does not bind two resources");
    if floor.bindings.count == 2 {
        check_binding(floor, "shadowSampler", 0, .UNIFORM, .SAMPLER, .Fragment, 0);
        check_binding(floor, "tMap", 1, .UNIFORM, .TEXTURE_2D, .Fragment, 0);
    }

    layout := client.skin.kernel.layout;
    check(layout.entries.count == 7, "skin group does not hold seven bindings");
    expected: [7][2]s32 = .[.[0, 1], .[1, 1], .[2, 1], .[3, 1], .[5, 1], .[6, 2], .[7, 2]];
    for entry, index: layout.entries {
        if index >= 7 break;
        check(entry.binding == cast(u32) expected[index][0] &&
              cast(s32) entry.buffer_kind == expected[index][1],
              "skin binding % differs", index);
        check(entry.visibility == .Compute && entry.resource_kind == .BUFFER,
              "skin binding % visibility/kind differs", index);
    }
    check(client.skin.position.byte_size == 507_600 && client.skin.normal.byte_size == 507_600 &&
          client.skin.weight.byte_size == 676_800 && client.skin.bone_index.byte_size == 676_800 &&
          client.skin.bone_matrix_buffer.byte_size == 4480 &&
          client.skin.skinned_position.byte_size == 507_600,
          "skin storage ranges differ");
    check(client.skin.workgroups == 661 && client.skin.vertex_count == 42300,
          "skin dispatch shape differs");
}

check_binding :: (shader: ogpu.Shader, name: string, binding: u32, buffer_kind: ogpu.Bind_Buffer_Kind,
                  resource_kind: ogpu.Bind_Resource_Kind, visibility: WGPUShaderStage, stride: u64) {
    for candidate: shader.bindings {
        if candidate.name != name continue;
        check(candidate.binding == binding && candidate.buffer_kind == buffer_kind &&
              candidate.resource_kind == resource_kind && candidate.visibility == visibility &&
              candidate.storage_stride == stride,
              "binding '%' differs", name);
        return;
    }
    check(false, "binding '%' is not active", name);
}

// Snout local transforms at fixed elapsed values, matching the JS Animation math.
check_animation_parity :: (client: *Skinning, rig: *Snout_Rig_File) {
    expected: [4][2][3] float = .[
        .[.[-87.9967, 125.9077, 55.6253], .[-4.7503, 212.8345, 58.7323]],
        .[.[-87.3441, 125.79825, 55.74555], .[-4.8726, 212.8607, 58.6586]],
        .[.[-87.9967, 125.9077, 55.6253], .[-4.7503, 212.8345, 58.7323]],
        .[.[-87.9967, 125.9077, 55.6253], .[-4.7503, 212.8345, 58.7323]],
    ];
    elapsed: [4] float = .[0.0, 0.5, 10.0, 10.5];
    bones: [2] s64 = .[34, 69];

    for time, time_index: elapsed {
        client.animation.elapsed = time;
        ogpu.animation_update(*client.animation, 1.0, true);

        for bone_index, slot: bones {
            transform := client.skin.bones[bone_index];
            for component: 0..2 {
                check_close(transform.position.component[component],
                            expected[time_index][slot][component], 0.001,
                            tprint("bone % position at %", bone_index, time));
            }
            check_close(transform.scale.x, 1.0, 0.0001, "Snout bone scale");
        }
    }
}

// Weighted positions and cofactor normals, computed independently of the shader.
check_skin_oracle :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                      client: *Skinning, rig: *Snout_Rig_File) {
    // Reference values generated independently from the JS Animation and matrix math.
    elapsed: [2] float = .[0.0, 0.5];
    sample: [3] s64 = .[0, 21149, 42299];
    expected_positions: [2][3][3] float = .[
        .[.[-1.715275, 205.53705, 53.40731], .[-70.781715, 138.86897, 58.054413],
          .[-2.283691, 168.44789, 101.97726]],
        .[.[-1.830010, 205.60358, 53.282917], .[-70.110725, 138.73021, 58.19643],
          .[-2.359270, 167.6818, 101.384445]],
    ];
    expected_normals: [2][3][3] float = .[
        .[.[0.206442, -0.823471, -0.528464], .[-0.164818, -0.367345, 0.663809],
          .[-0.598722, -0.261233, 0.757193]],
        .[.[0.207298, -0.819562, -0.534183], .[-0.161433, -0.373097, 0.661412],
          .[-0.598436, -0.272999, 0.753320]],
    ];
    expected_palette: [2][2][3] float = .[
        .[.[-219.83943, 237.93259, -102.971695], .[0.005300, -27.32524, 47.13192]],
        .[.[-219.98523, 239.25693, -101.14916], .[0.123737, -27.207500, 45.386673]],
    ];
    expected_row0: [2][3] float = .[
        .[-0.904082, 0.426898, 0.020983],
        .[-0.903749, 0.427026, 0.029586],
    ];
    palette_bones: [2] s64 = .[34, 69];

    for time, pose: elapsed {
        client.animation.elapsed = time;
        if !check(ogpu.skin_update(*client.skin), "production skin update failed") return;

        for bone, slot: palette_bones {
            for component: 0..2 {
                check_close(client.skin.bone_matrices[bone * 16 + 12 + component],
                            expected_palette[pose][slot][component], 0.01,
                            tprint("palette %/% translation %", bone, component, time));
            }
        }
        for component: 0..2 {
            check_close(client.skin.bone_matrices[34 * 16 + component],
                        expected_row0[pose][component], 0.01,
                        tprint("palette 34 row 0/% at %", component, time));
        }

        positions, positions_ok := read_storage(instance, device, queue,
                                                client.skin.skinned_position.buffer,
                                                client.skin.skinned_position.byte_size);
        defer array_free(positions);
        normals, normals_ok := read_storage(instance, device, queue,
                                            client.skin.skinned_normal.buffer,
                                            client.skin.skinned_normal.byte_size);
        defer array_free(normals);
        if !check(positions_ok && normals_ok, "skin readback failed") return;

        for vertex, vertex_index: sample {
            for component: 0..2 {
                check_close(float_at(positions, vertex * 3 + component),
                            expected_positions[pose][vertex_index][component], 0.02,
                            tprint("skinned position % at vertex % (%)", component, vertex, time));
                check_close(float_at(normals, vertex * 3 + component),
                            expected_normals[pose][vertex_index][component], 0.02,
                            tprint("skinned normal % at vertex % (%)", component, vertex, time));
            }

            // Keep the in-app weighted-sum/cofactor oracle as a second, independent reading.
            expected_position := cpu_skin_position(vertex, rig, client.skin.bone_matrices);
            expected_normal := cpu_skin_normal(vertex, rig, client.skin.bone_matrices);
            for component: 0..2 {
                check_close(float_at(positions, vertex * 3 + component),
                            expected_position.component[component], 0.02,
                            tprint("oracle position % at vertex %", component, vertex));
                check_close(float_at(normals, vertex * 3 + component),
                            expected_normal.component[component], 0.02,
                            tprint("oracle normal % at vertex %", component, vertex));
            }
        }
    }
}

check_frames :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue,
                 client: *Skinning) -> bool {
    target, target_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{ width = 320, height = 240 });
    if !check(target_ok, "offscreen target failed") return false;
    defer ogpu.destroy_offscreen_target(*target);

    // A failed palette upload keeps the last queued palette and retries the identical pose.
    client.animation.elapsed += 0.25;
    mirror_before: [..] float;
    defer array_free(mirror_before);
    array_resize(*mirror_before, client.skin.bone_matrices.count);
    for value, index: client.skin.bone_matrices mirror_before[index] = value;

    client.skin.bone_matrix_buffer.usage = .Storage;
    dispatch_before := client.skin.dispatches;
    check(!ogpu.skin_update(*client.skin), "a failed palette upload was reported as success");
    check(!client.skin.pending_recording && client.skin.dispatches == dispatch_before,
          "a failed palette upload recorded a dispatch");
    for value, index: client.skin.bone_matrices {
        check(value == mirror_before[index], "a failed upload moved the CPU palette mirror");
    }
    client.skin.bone_matrix_buffer.usage = .Storage | .CopyDst;
    check(ogpu.skin_update(*client.skin), "the retry of the same pose failed");
    check(client.skin.dispatches == dispatch_before + 1, "the retry did not dispatch");
    check(client.skin.palette_uploads >= 2, "the retry did not upload the palette");

    ogpu.renderer_set_time(*client.renderer, 0.0, 1.0 / 60.0);
    client.animation.elapsed = 0.0;

    passes := client.renderer.passes;
    submits := client.renderer.submits;
    draws := client.renderer.draws;
    vertex_draws := client.renderer.vertex_draws;
    indexed_draws := client.renderer.indexed_draws;
    dispatches := client.skin.dispatches;

    check(update(client, *target) == .DRAWN, "first frame failed");
    check(client.renderer.passes == passes + 1 && client.renderer.submits == submits + 1 &&
          client.renderer.presents == 0,
          "frame counters differ");
    check(client.renderer.draws == draws + 2 && client.renderer.vertex_draws == vertex_draws + 1 &&
          client.renderer.indexed_draws == indexed_draws + 1,
          "a frame did not draw one non-indexed and one indexed mesh");
    check(client.skin.dispatches == dispatches + 1, "the first frame did not skin");

    first_pixels := webgpu_read_texture(instance, device, queue, target.texture, target.width,
                                        target.height);
    defer array_free(first_pixels);
    check_visuals(first_pixels, target.width, target.height);

    // An unchanged pose draws both meshes without another dispatch.
    dispatches = client.skin.dispatches;
    check(ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, *target,
                                     skin_pre_render, client) == .DRAWN, "unchanged frame failed");
    if ogpu.skin_recording_pending(*client.skin) ogpu.skin_commit(*client.skin);
    check(client.skin.dispatches == dispatches, "an unchanged pose re-dispatched the skin");

    // A recorded but unsubmitted pass keeps the pose dirty, so the next frame retries it.
    client.animation.elapsed += 3.0;
    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    check(encoder != null, "retry encoder failed");
    if encoder {
        check(ogpu.skin_update(*client.skin, encoder), "retry recording failed");
        check(client.skin.pose_dirty && ogpu.skin_recording_pending(*client.skin),
              "an unsubmitted recording cleared the dirty pose");
        check(!ogpu.skin_update(*client.skin, encoder),
              "a second pose was recorded while one was outstanding");
        wgpuCommandEncoderRelease(encoder);
    }
    ogpu.skin_abandon_recording(*client.skin);
    check(!ogpu.skin_recording_pending(*client.skin) && client.skin.pose_dirty,
          "abandoning cleared the dirty pose");
    dispatches = client.skin.dispatches;
    check(ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, *target,
                                     skin_pre_render, client) == .DRAWN, "retry frame failed");
    if ogpu.skin_recording_pending(*client.skin) ogpu.skin_commit(*client.skin);
    check(client.skin.dispatches == dispatches + 1, "the retry did not re-dispatch the skin");

    // A different pose changes the pixels.
    client.animation.elapsed = 5.0;
    check(update(client, *target) == .DRAWN, "posed frame failed");
    second_pixels := webgpu_read_texture(instance, device, queue, target.texture, target.width,
                                         target.height);
    defer array_free(second_pixels);
    check(pose_pixels_differ(first_pixels, second_pixels) > 200, "two poses render the same");

    // A null target and a failed callback discard the frame without submit or present.
    submits = client.renderer.submits;
    check(ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, null,
                                     skin_pre_render, *client) == .FAILED, "a null target drew");
    check(ogpu.renderer_render_scene(*client.renderer, *client.scene, *client.camera, *target,
                                     fail_pre_render, *client) == .FAILED, "a failed callback drew");
    check(client.renderer.submits == submits, "a discarded frame submitted");

    // Suspension draws and skins nothing; restoring keeps drawing.
    updates := client.updates;
    dispatches = client.skin.dispatches;
    check(handle_resize(client, 0, 0) && update(client, *target) == .SUSPENDED &&
          client.updates == updates && client.skin.dispatches == dispatches,
          "a suspended frame drew or skinned");

    color_view := client.color_texture.view.view;
    shadow_view := client.shadow_texture.view.view;
    sampler := client.sampler.native_sampler;
    palette := client.skin.bone_matrix_buffer.buffer;
    resized, resized_ok := ogpu.create_offscreen_target(*client.renderer.gpu, .{ width = 200, height = 120 });
    if !check(resized_ok, "resize target failed") return true;
    defer ogpu.destroy_offscreen_target(*resized);
    check(handle_resize(client, 200, 120) && update(client, *resized) == .DRAWN,
          "resized frame failed");
    check(client.renderer.depth_width == 200 && client.renderer.depth_height == 120,
          "resize used a stale depth attachment");
    check(client.color_texture.view.view == color_view && client.shadow_texture.view.view == shadow_view &&
          client.sampler.native_sampler == sampler && client.skin.bone_matrix_buffer.buffer == palette,
          "resize replaced shared resources");

    // Missing assets fail setup; teardown of the partial client stays safe.
    bad: Skinning;
    defer deinit(*bad);
    check(!init(*bad, .{ device = device, queue = queue, format = .RGBA8Unorm }, 64, 64,
                .{ rig_path = "assets/ogpu/skinning/missing.json" }),
          "a missing rig path was accepted");

    return true;
}

fail_pre_render :: (encoder: WGPUCommandEncoder, userdata: *void) -> bool {
    return false;
}

check_visuals :: (pixels: [] u8, width, height: s32) {
    check(is_white(pixels_at(pixels, 0)), "background is not opaque white");

    character_pixels, shadow_pixels: s64;
    for index: 0..width * height - 1 {
        pixel := pixels_at(pixels, index);
        if is_white(pixel) continue;
        if colourful(pixel) character_pixels += 1;
        else if is_grey(pixel) shadow_pixels += 1;
    }

    check(character_pixels > 500, "textured character is not visible (% pixels)", character_pixels);
    check(shadow_pixels > 100, "baked shadow is not visible (% pixels)", shadow_pixels);
    centre := pixels_at(pixels, (height / 2) * width + width / 2);
    check(colourful(centre), "the character does not occlude the floor at the centre");
}

colourful :: (pixel: *u8) -> bool {
    high := cast(s32) max(pixel[0], max(pixel[1], pixel[2]));
    low := cast(s32) min(pixel[0], min(pixel[1], pixel[2]));
    return high - low > 12;
}

is_grey :: (pixel: *u8) -> bool {
    return abs(cast(s32) pixel[0] - cast(s32) pixel[1]) < 8 &&
           abs(cast(s32) pixel[1] - cast(s32) pixel[2]) < 8 &&
           pixel[0] > 20 && pixel[0] < 245;
}

is_white :: (pixel: *u8) -> bool {
    return pixel[0] > 248 && pixel[1] > 248 && pixel[2] > 248;
}

pixels_at :: (pixels: [] u8, index: s64) -> *u8 {
    return pixels.data + index * 4;
}

pose_pixels_differ :: (first, second: [] u8) -> s64 {
    differing: s64;
    for index: 0..first.count / 4 - 1 {
        a := pixels_at(first, index);
        b := pixels_at(second, index);
        if a[0] != b[0] || a[1] != b[1] || a[2] != b[2] differing += 1;
    }
    return differing;
}

read_storage :: (instance: WGPUInstance, device: WGPUDevice, queue: WGPUQueue, buffer: WGPUBuffer,
                 byte_size: u64) -> bytes: [..] u8, success: bool {
    staging_desc: WGPUBufferDescriptor;
    staging_desc.size = byte_size;
    staging_desc.usage = .MapRead | .CopyDst;
    staging := wgpuDeviceCreateBuffer(device, *staging_desc);
    if !staging return bytes, false;
    defer wgpuBufferRelease(staging);

    encoder := wgpuDeviceCreateCommandEncoder(device, null);
    if !encoder return bytes, false;
    defer wgpuCommandEncoderRelease(encoder);

    wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, staging, 0, byte_size);
    commands := wgpuCommandEncoderFinish(encoder, null);
    if !commands return bytes, false;
    defer wgpuCommandBufferRelease(commands);
    wgpuQueueSubmit(queue, 1, *commands);

    if !webgpu_map_buffer(instance, staging, .Read, 0, byte_size) return bytes, false;
    mapped := wgpuBufferGetConstMappedRange(staging, 0, byte_size);
    if !mapped {
        wgpuBufferUnmap(staging);
        return bytes, false;
    }
    array_resize(*bytes, cast(s64) byte_size);
    memcpy(bytes.data, mapped, cast(s64) byte_size);
    wgpuBufferUnmap(staging);

    return bytes, true;
}

// --- CPU skinning oracle -----------------------------------------------------

cpu_skin_position :: (vertex: s64, rig: *Snout_Rig_File, palette: [] float) -> ogpu.Vec3 {
    matrix := cpu_skin_matrix(vertex, rig, palette);
    position := ogpu.Vec3.{ rig.position[vertex * 3], rig.position[vertex * 3 + 1],
                       rig.position[vertex * 3 + 2] };
    return ogpu.mat4_transform_point(matrix, position);
}

// skin.wgsl's cofactor normal: columns are cross(c1,c2), cross(c2,c0), cross(c0,c1).
cpu_skin_normal :: (vertex: s64, rig: *Snout_Rig_File, palette: [] float) -> ogpu.Vec3 {
    matrix := cpu_skin_matrix(vertex, rig, palette);
    m := matrix.values;
    c0 := ogpu.Vec3.{ m[0], m[1], m[2] };
    c1 := ogpu.Vec3.{ m[4], m[5], m[6] };
    c2 := ogpu.Vec3.{ m[8], m[9], m[10] };
    cx := cross_product(c1, c2);
    cy := cross_product(c2, c0);
    cz := cross_product(c0, c1);
    cof := ogpu.Mat3.{
        x = .{ cx.x, cx.y, cx.z, 0 },
        y = .{ cy.x, cy.y, cy.z, 0 },
        z = .{ cz.x, cz.y, cz.z, 0 },
    };
    return ogpu.mat3_mul_vector(cof, .{ rig.normal[vertex * 3], rig.normal[vertex * 3 + 1],
                                   rig.normal[vertex * 3 + 2] });
}

float_at :: (bytes: [] u8, index: s64) -> float {
    value: float;
    memcpy(*value, bytes.data + index * 4, 4);
    return value;
}

cpu_skin_matrix :: (vertex: s64, rig: *Snout_Rig_File, palette: [] float) -> ogpu.Mat4 {
    matrix: ogpu.Mat4;
    for lane: 0..3 {
        weight := rig.skinWeight[vertex * 4 + lane];
        if weight == 0 continue;
        bone := rig.skinIndex[vertex * 4 + lane];
        for component: 0..15 {
            matrix.values[component] += palette[bone * 16 + component] * weight;
        }
    }
    return matrix;
}

// --- fixtures ----------------------------------------------------------------

build_fixture_data :: (data: *ogpu.Skin_Data, owner: *Fixture_Arrays) {
    for value: float.[0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1] array_add(*owner.position, value);
    for value: float.[0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1] array_add(*owner.normal, value);
    for value: float.[1, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 1, 0, 0, 0.25, 0.25, 0.25, 0.25]
        array_add(*owner.weight, value);
    for value: u32.[0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1] array_add(*owner.bone_index, value);
    for value: float.[0, 0, 0, 2, 0, 0] array_add(*owner.bind_position, value);
    for value: float.[0, 0, 0, 1, 0, 0, 0, 1] array_add(*owner.bind_quaternion, value);
    for value: float.[1, 2, 0.5, 1, 1, 1] array_add(*owner.bind_scale, value);

    data.position = owner.position;
    data.normal = owner.normal;
    data.weight = owner.weight;
    data.bone_index = owner.bone_index;
    data.bind_position = owner.bind_position;
    data.bind_quaternion = owner.bind_quaternion;
    data.bind_scale = owner.bind_scale;

    for parent, index: s32.[-1, 0] {
        array_add(*data.bones, ogpu.Skin_Bone.{ name = tprint("fixture_%", index), parent = parent });
    }

    array_add(*data.ancestors, ogpu.Skin_Ancestor.{
        name = "armature", position = .{ 0, 0, 5 }, quaternion = .{}, scale = .{ 1, 1, 1 },
    });

    identity: [16] float = float.[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    for 0..1 {
        for value: identity array_add(*data.inverse_bind, value);
    }
}

free_fixture_data :: (data: ogpu.Skin_Data, owner: Fixture_Arrays) {
    array_free(owner.position);
    array_free(owner.normal);
    array_free(owner.weight);
    array_free(owner.bone_index);
    array_free(owner.bind_position);
    array_free(owner.bind_quaternion);
    array_free(owner.bind_scale);
    array_free(data.bones);
    array_free(data.ancestors);
    array_free(data.inverse_bind);
}

check_close :: (actual, expected, epsilon: float, message: string) -> bool {
    return check(abs(actual - expected) <= epsilon, "%: % vs %", message, actual, expected);
}

check :: (ok: bool, message: string, args: ..Any) -> bool {
    checks += 1;
    if !ok {
        failures += 1;
        print("FAIL: %\n", tprint(message, ..args));
    }
    return ok;
}
