// Inline WGSL for the fluid simulation and display, mirroring the helper and stage order in the
// reference. The shared layout supplies the struct and binding declarations.

// ---- Compute -------------------------------------------------------------------------------

FLUID_COMPUTE_WGSL :: #string WGSL
const SOURCE_RATE = 20u;
const MAX_WATER_LEVEL_UNPRESSURIZED = 255u;
const MAX_WATER_LEVEL = 0x00ffffffu;
const MAX_PRESSURE = 12u;

fn get_index(coord: vec2u) -> u32 {
    return coord.y * simParams.width + coord.x;
}

fn is_in_bounds(coord: vec2u) -> bool {
    return coord.x < simParams.width && coord.y < simParams.height;
}

fn is_boundary(coord: vec2u) -> bool {
    return coord.x == 0u || coord.y == 0u ||
           coord.x == simParams.width - 1u || coord.y == simParams.height - 1u;
}

fn get_flags(coord: vec2u) -> u32 {
    return flags[get_index(coord)];
}

fn get_water_level(coord: vec2u) -> u32 {
    return currentWater[get_index(coord)];
}

fn is_flow_blocked(coord: vec2u) -> bool {
    return !is_in_bounds(coord) || get_flags(coord) == 1u;
}

fn is_drain_target(coord: vec2u) -> bool {
    return !is_in_bounds(coord) || get_flags(coord) == 3u || is_boundary(coord);
}

fn can_store_water(coord: vec2u) -> bool {
    return !is_drain_target(coord) && get_flags(coord) != 1u;
}

fn get_target_water_level(coord: vec2u) -> u32 {
    if (is_drain_target(coord)) {
        return 0u;
    }
    return get_water_level(coord);
}

fn add_next_water(coord: vec2u, amount: u32) {
    if (amount == 0u || !can_store_water(coord)) {
        return;
    }

    let index = get_index(coord);
    let previous = atomicAdd(&nextWater[index], amount);
    if (previous > MAX_WATER_LEVEL) {
        atomicMin(&nextWater[index], MAX_WATER_LEVEL);
        return;
    }

    if (amount > MAX_WATER_LEVEL - previous) {
        atomicMin(&nextWater[index], MAX_WATER_LEVEL);
    }
}

fn subtract_next_water(coord: vec2u, amount: u32) {
    if (amount == 0u) {
        return;
    }
    atomicSub(&nextWater[get_index(coord)], amount);
}

fn clear_next_water(coord: vec2u) {
    atomicStore(&nextWater[get_index(coord)], 0u);
}

fn apply_flow(origin: vec2u, dest: vec2u, amount: u32) {
    subtract_next_water(origin, amount);
    if (!is_drain_target(dest)) {
        add_next_water(dest, amount);
    }
}

fn get_stable_state_below(upper: u32, lower: u32) -> u32 {
    let totalMass = upper + lower;
    if (totalMass <= MAX_WATER_LEVEL_UNPRESSURIZED) {
        return totalMass;
    }
    if (totalMass >= MAX_WATER_LEVEL_UNPRESSURIZED * 2u && upper > lower) {
        return totalMass / 2u + MAX_PRESSURE;
    }
    return MAX_WATER_LEVEL_UNPRESSURIZED;
}

fn handle_cell_flags(coord: vec2u) -> bool {
    let cellFlags = get_flags(coord);

    if (cellFlags == 1u || cellFlags == 3u || is_boundary(coord)) {
        clear_next_water(coord);
        return true;
    }

    if (cellFlags == 2u) {
        add_next_water(coord, SOURCE_RATE);
    }

    return false;
}

fn flow_down(coord: vec2u, remainingWater: ptr<function, u32>) {
    if ((*remainingWater) == 0u || coord.y == 0u) {
        return;
    }

    let dest = vec2u(coord.x, coord.y - 1u);
    if (is_flow_blocked(dest)) {
        return;
    }

    let targetWater = get_target_water_level(dest);
    let stable = get_stable_state_below((*remainingWater), targetWater);
    if (targetWater >= stable) {
        return;
    }

    let flow = min(stable - targetWater, simParams.viscosity);
    apply_flow(coord, dest, flow);
    (*remainingWater) -= flow;
}

fn flow_sideways_to(coord: vec2u, dest: vec2u, remainingWater: ptr<function, u32>,
                    waterLevelBefore: u32) {
    if ((*remainingWater) == 0u || is_flow_blocked(dest)) {
        return;
    }

    let flowRaw = i32(waterLevelBefore) - i32(get_target_water_level(dest));
    if (flowRaw <= 0) {
        return;
    }

    let change = max(min(4u, (*remainingWater)), u32(flowRaw / 4));
    let flow = min(change, simParams.viscosity);
    apply_flow(coord, dest, flow);
    (*remainingWater) -= flow;
}

fn flow_left(coord: vec2u, remainingWater: ptr<function, u32>, waterLevelBefore: u32) {
    if (coord.x == 0u) {
        return;
    }
    flow_sideways_to(coord, vec2u(coord.x - 1u, coord.y), remainingWater, waterLevelBefore);
}

fn flow_right(coord: vec2u, remainingWater: ptr<function, u32>, waterLevelBefore: u32) {
    if (coord.x >= simParams.width - 1u) {
        return;
    }
    flow_sideways_to(coord, vec2u(coord.x + 1u, coord.y), remainingWater, waterLevelBefore);
}

fn flow_up(coord: vec2u, remainingWater: ptr<function, u32>) {
    if ((*remainingWater) == 0u || coord.y >= simParams.height - 1u) {
        return;
    }

    let dest = vec2u(coord.x, coord.y + 1u);
    if (is_flow_blocked(dest)) {
        return;
    }

    let stable = get_stable_state_below(get_target_water_level(dest), (*remainingWater));
    if (stable >= (*remainingWater)) {
        return;
    }

    let flow = min((*remainingWater) - stable, simParams.viscosity);
    apply_flow(coord, dest, flow);
    (*remainingWater) -= flow;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= simParams.width || gid.y >= simParams.height) {
        return;
    }

    let coord = vec2u(gid.x, gid.y);
    if (handle_cell_flags(coord)) {
        return;
    }

    var remainingWater = get_water_level(coord);
    if (remainingWater == 0u) {
        return;
    }

    flow_down(coord, &remainingWater);

    let waterLevelBefore = remainingWater;
    flow_left(coord, &remainingWater, waterLevelBefore);
    flow_right(coord, &remainingWater, waterLevelBefore);

    flow_up(coord, &remainingWater);
}
WGSL

// ---- Display -------------------------------------------------------------------------------

FLUID_DISPLAY_WGSL :: #string WGSL
// This interface must match TypeGPU's fullScreenTriangle vertex output.
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn get_index(coord: vec2u) -> u32 {
    return coord.y * simParams.width + coord.x;
}

fn get_flags(coord: vec2u) -> u32 {
    return flags[get_index(coord)];
}

fn get_water_level(coord: vec2u) -> u32 {
    return currentWater[get_index(coord)];
}

fn coord_from_uv(uv: vec2f) -> vec2u {
    let clampedUv = saturate(uv);
    let gridUv = vec2f(clampedUv.x, 1.0 - clampedUv.y);
    let resolution = vec2f(f32(simParams.width), f32(simParams.height));
    return vec2u(min(gridUv * resolution, resolution - 1.0));
}

@fragment
fn main(input: VertexOutput) -> @location(0) vec4f {
    let coord = coord_from_uv(input.uv);
    let cellFlags = get_flags(coord);

    if (cellFlags == 1u) {
        return vec4f(0.5, 0.5, 0.5, 1.0);
    }
    if (cellFlags == 2u) {
        return vec4f(0.0, 1.0, 0.0, 1.0);
    }
    if (cellFlags == 3u) {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }

    let normalized = min(f32(get_water_level(coord)) / 255.0, 1.0);
    if (normalized == 0.0) {
        return vec4f(1.0, 1.0, 1.0, 1.0);
    }

    let w = 1.0 / (1.0 + exp(-(normalized - 0.2) * 10.0));
    // The reference blends (0, 0, w, w) over opaque white.
    return vec4f(1.0 - w, 1.0 - w, 1.0, 1.0);
}
WGSL
