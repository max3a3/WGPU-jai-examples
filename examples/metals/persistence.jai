// Persist the eleven editable values, independent of the UI's rounded colors.
Json :: #import "Extensions/Json";
Assets :: #import "Extensions/Assets";

METALS_SETTINGS_PATH :: "material.json";

Metals_Settings :: struct {
    baseColor: [3] float32;
    scratchColor: [3] float32;
    scratchScale: float32;
    scratchWidth: float32;
    specularStrength: float32;
    shininess: float32;
    normalStrength: float32;
}

metals_settings :: (controls: *Metals_Controls) -> Metals_Settings {
    v := controls.values;
    return .{
        baseColor = .[v[METALS_BASE_R], v[METALS_BASE_G], v[METALS_BASE_B]],
        scratchColor = .[v[METALS_SCRATCH_R], v[METALS_SCRATCH_G], v[METALS_SCRATCH_B]],
        scratchScale = v[METALS_SCRATCH_SCALE],
        scratchWidth = v[METALS_SCRATCH_WIDTH],
        specularStrength = v[METALS_SPECULAR],
        shininess = v[METALS_SHININESS],
        normalStrength = v[METALS_RELIEF],
    };
}

metals_save_settings :: (controls: *Metals_Controls) -> bool {
    json := Json.to_json(metals_settings(controls), pretty = true);
    defer free(json);
    return mui.post_json(METALS_SETTINGS_PATH, json);
}

metals_decode_settings :: (controls: *Metals_Controls, text: string) -> bool {
    s, err := Json.from_json(Metals_Settings, text, .{deny_unknown_fields = true});
    if err.kind != .NONE return false;

    values := float32.[s.baseColor[0], s.baseColor[1], s.baseColor[2],
                       s.scratchColor[0], s.scratchColor[1], s.scratchColor[2],
                       s.scratchScale, s.scratchWidth, s.specularStrength,
                       s.shininess, s.normalStrength];
    for value, i: values {
        if !(value >= METALS_CONTROL_MIN[i] && value <= METALS_CONTROL_MAX[i]) return false;
    }
    controls.values = values;
    return true;
}

metals_load_settings :: (controls: *Metals_Controls) -> bool {
    bytes, ok := Assets.load_asset(METALS_SETTINGS_PATH);
    if !ok return false;
    defer array_free(bytes);
    if bytes.count == 0 return false;
    return metals_decode_settings(controls, cast(string) bytes);
}
