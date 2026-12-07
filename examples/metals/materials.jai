// Native material controls and the host record packed into the reflected steel uniform.
Steel_Values :: struct {
    baseColor: [4] float32;
    scratchColor: [4] float32;
    scratchScale: float32;
    scratchWidth: float32;
    specularStrength: float32;
    shininess: float32;
    normalStrength: float32;
    cameraPosition: [4] float32;
}

// One ordered list: six RGB channels followed by the five Tweakpane numbers.
METALS_BASE_R :: 0;
METALS_BASE_G :: 1;
METALS_BASE_B :: 2;
METALS_SCRATCH_R :: 3;
METALS_SCRATCH_G :: 4;
METALS_SCRATCH_B :: 5;
METALS_SCRATCH_SCALE :: 6;
METALS_SCRATCH_WIDTH :: 7;
METALS_SPECULAR :: 8;
METALS_SHININESS :: 9;
METALS_RELIEF :: 10;
METALS_CONTROL_COUNT :: 11;

METALS_CONTROL_NAMES :: string.[
    "base R", "base G", "base B", "scratch R", "scratch G", "scratch B",
    "scratch scale", "scratch width", "specular", "shininess", "relief",
];
METALS_CONTROL_MIN :: float32.[0, 0, 0, 0, 0, 0, 5, 0, 0, 2, 0];
METALS_CONTROL_MAX :: float32.[1, 1, 1, 1, 1, 1, 80, 0.15, 2, 128, 0.01];
METALS_CONTROL_STEP :: float32.[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 1, 0.005, 0.05, 1, 0.0005];

Metals_Controls :: struct {
    values: [METALS_CONTROL_COUNT] float32;
    selected: s32;
}

default_metals_controls :: () -> controls: Metals_Controls {
    controls.values = float32.[
        0.48, 0.53, 0.58, 0.25, 0.28, 0.31, 30, 0.06, 0.75, 32, 0.001,
    ];
    return controls;
}

metals_select_control :: (controls: *Metals_Controls, index: s32) {
    if index >= 0 && index < METALS_CONTROL_COUNT controls.selected = index;
}

metals_cycle_control :: (controls: *Metals_Controls, direction: s32) {
    controls.selected += direction;
    if controls.selected < 0 controls.selected += METALS_CONTROL_COUNT;
    if controls.selected >= METALS_CONTROL_COUNT controls.selected -= METALS_CONTROL_COUNT;
}

metals_adjust_selected :: (controls: *Metals_Controls, direction: s32) {
    index := controls.selected;
    if index < 0 || index >= METALS_CONTROL_COUNT return;

    value := controls.values[index] + METALS_CONTROL_STEP[index] * cast(float32) direction;
    if value < METALS_CONTROL_MIN[index] value = METALS_CONTROL_MIN[index];
    if value > METALS_CONTROL_MAX[index] value = METALS_CONTROL_MAX[index];
    controls.values[index] = value;
}

metals_control_name :: (index: s32) -> string {
    if index < 0 || index >= METALS_CONTROL_COUNT return "invalid";
    return METALS_CONTROL_NAMES[index];
}

metals_material :: (controls: *Metals_Controls) -> steel: Steel_Values {
    steel.baseColor = .[controls.values[METALS_BASE_R], controls.values[METALS_BASE_G],
                       controls.values[METALS_BASE_B], 1];
    steel.scratchColor = .[controls.values[METALS_SCRATCH_R], controls.values[METALS_SCRATCH_G],
                           controls.values[METALS_SCRATCH_B], 1];
    steel.scratchScale = controls.values[METALS_SCRATCH_SCALE];
    steel.scratchWidth = controls.values[METALS_SCRATCH_WIDTH];
    steel.specularStrength = controls.values[METALS_SPECULAR];
    steel.shininess = controls.values[METALS_SHININESS];
    steel.normalStrength = controls.values[METALS_RELIEF];
    steel.cameraPosition = METALS_CAMERA_UNIFORM;
    return steel;
}
