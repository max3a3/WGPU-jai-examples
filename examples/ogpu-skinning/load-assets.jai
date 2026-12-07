// Snout asset decoding: the rig and clip JSON shapes, conversion into OGPU skin/animation data, and
// JPEG decoding into RGBA8 upload bytes. GPU work stays in the client so the shapes stay testable.
//
// Decoded files own their arrays; a skin and its geometry borrow them only during initialization,
// while an animation clip borrows its frames for as long as it plays.

#import "Basic";
#import "Extensions/Assets";
Json :: #import "Extensions/Json";
skin_ogpu :: #import "OGPU";

Rig_Bone_File :: struct {
    name: string;
    parent: s32;
}

Rig_Pose_File :: struct {
    position: [] float;
    quaternion: [] float;
    scale: [] float;
}

Rig_Skeleton_File :: struct {
    bones: [..] Rig_Bone_File;
    bindPose: Rig_Pose_File;
}

// Field names match the upstream JSON keys exactly.
Snout_Rig_File :: struct {
    position: [] float;
    normal: [] float;
    uv: [] float;
    skinIndex: [] u32;
    skinWeight: [] float;
    rig: Rig_Skeleton_File;
}

Snout_Anim_File :: struct {
    frames: [..] Rig_Pose_File;
}

load_snout_rig :: (path: string) -> rig: Snout_Rig_File, success: bool {
    return load_json_file(Snout_Rig_File, path);
}

load_snout_animation :: (path: string) -> clip: Snout_Anim_File, success: bool {
    return load_json_file(Snout_Anim_File, path);
}

// Converts the decoded rig into the shared skin input. Names and arrays stay borrowed.
build_skin_data :: (rig: *Snout_Rig_File) -> data: skin_ogpu.Skin_Data {
    data.position = rig.position;
    data.normal = rig.normal;
    data.weight = rig.skinWeight;
    data.bone_index = rig.skinIndex;
    data.bind_position = rig.rig.bindPose.position;
    data.bind_quaternion = rig.rig.bindPose.quaternion;
    data.bind_scale = rig.rig.bindPose.scale;

    for bone: rig.rig.bones {
        array_add(*data.bones, skin_ogpu.Skin_Bone.{ name = bone.name, parent = bone.parent });
    }

    return data;
}

free_skin_data :: (data: *skin_ogpu.Skin_Data) {
    array_free(data.bones);
}

// Borrows the decoded frame arrays; the file must outlive every animation using the clip.
build_animation_clip :: (anim: *Snout_Anim_File) -> clip: skin_ogpu.Animation_Clip {
    for frame: anim.frames {
        array_add(*clip.frames, skin_ogpu.Animation_Keyframe.{
            position = frame.position,
            quaternion = frame.quaternion,
            scale = frame.scale,
        });
    }

    return clip;
}

free_animation_clip :: (clip: *skin_ogpu.Animation_Clip) {
    array_free(clip.frames);
}

free_snout_rig :: (rig: *Snout_Rig_File) {
    Json.free_json(rig);
}

free_snout_animation :: (anim: *Snout_Anim_File) {
    Json.free_json(anim);
}

#scope_file

load_json_file :: ($T: Type, path: string) -> value: T, success: bool {
    bytes, found := load_asset(path);

    if !found {
        log_error("OGPU Skinning: could not read '%'", path);
        return .{}, false;
    }

    defer array_free(bytes);

    error: Json.Json_Error;
    value, error = Json.from_json(T, cast(string) bytes);
    defer Json.free_json(*error);

    if error.kind != .NONE {
        log_error("OGPU Skinning: % is invalid at line %, column % (%): %", path, error.line,
                  error.column, error.path, error.message);
        Json.free_json(*value);
        return .{}, false;
    }

    return value, true;
}
