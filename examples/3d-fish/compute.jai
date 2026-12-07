// The simulation compute stage, mirroring `compute.ts`. Constants are generated from `params.jai`
// so CPU and shader values cannot drift; the array length is the logical fish count.
#import "Basic";
String :: #import "String";

FISH_PARAMS_WGSL :: #run tprint(#string WGSL
const aquariumSize = vec3f(%, %, %);
const wallRepulsionDistance = %;
const wallRepulsionStrength = %;
const mouseRayRepulsionDistance = %;
const mouseRayRepulsionStrength = %;
WGSL,
    AQUARIUM_SIZE.x, AQUARIUM_SIZE.y, AQUARIUM_SIZE.z,
    FISH_WALL_REPULSION_DISTANCE, FISH_WALL_REPULSION_STRENGTH,
    FISH_MOUSE_RAY_REPULSION_DISTANCE, FISH_MOUSE_RAY_REPULSION_STRENGTH);

FISH_SIMULATE_WGSL :: #string WGSL
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let fishCount = arrayLength(&currentFishData);
    let fishIndex = id.x;
    if fishIndex >= fishCount { return; }

    let fishData = currentFishData[fishIndex];
    var separation = vec3f(0.0, 0.0, 0.0);
    var alignment = vec3f(0.0, 0.0, 0.0);
    var alignmentCount = 0u;
    var cohesion = vec3f(0.0, 0.0, 0.0);
    var cohesionCount = 0u;
    var wallRepulsion = vec3f(0.0, 0.0, 0.0);
    var rayRepulsion = vec3f(0.0, 0.0, 0.0);

    // Squared thresholds avoid a square root per pair. Directions load only in the alignment
    // branch, and the CPU reference uses the same squared comparisons.
    let separationDist2 = fishBehavior.separationDist * fishBehavior.separationDist;
    let alignmentDist2 = fishBehavior.alignmentDist * fishBehavior.alignmentDist;
    let cohesionDist2 = fishBehavior.cohesionDist * fishBehavior.cohesionDist;

    for (var i = 0u; i < fishCount; i += 1u) {
        if i == fishIndex { continue; }

        let otherPosition = currentFishData[i].position;
        let delta = fishData.position - otherPosition;
        let dist2 = dot(delta, delta);

        if dist2 < separationDist2 {
            separation += delta;
        }
        if dist2 < alignmentDist2 {
            alignment = alignment + currentFishData[i].direction;
            alignmentCount = alignmentCount + 1u;
        }
        if dist2 < cohesionDist2 {
            cohesion = cohesion + otherPosition;
            cohesionCount = cohesionCount + 1u;
        }
    }

    if alignmentCount > 0u {
        alignment = alignment / f32(alignmentCount);
    }
    if cohesionCount > 0u {
        cohesion = cohesion / f32(cohesionCount) - fishData.position;
    }

    for (var axis = 0u; axis < 3u; axis += 1u) {
        var repulsion = vec3f(0.0, 0.0, 0.0);
        repulsion[axis] = 1.0;

        let axisAquariumSize = aquariumSize[axis] / 2.0;
        let axisPosition = fishData.position[axis];
        let distanceToWall = wallRepulsionDistance;

        if axisPosition > axisAquariumSize - distanceToWall {
            let strength = axisPosition - (axisAquariumSize - distanceToWall);
            wallRepulsion = wallRepulsion - repulsion * strength;
        }

        if axisPosition < -axisAquariumSize + distanceToWall {
            let strength = -axisAquariumSize + distanceToWall - axisPosition;
            wallRepulsion = wallRepulsion + repulsion * strength;
        }
    }

    // The pointer line is inactive until a valid sample sets a direction.
    if dot(mouseRay.dir, mouseRay.dir) > 0.0 {
        let projection = projectPointOnLine(fishData.position, mouseRay);
        let diff = fishData.position - projection;
        let diffLength = length(diff);

        if diffLength > 0.0 {
            let limit = mouseRayRepulsionDistance;
            let strength = pow(2.0, clamp(limit - diffLength, 0.0, limit)) - 1.0;
            rayRepulsion = normalize(diff) * strength;
        }
    }

    var direction = fishData.direction;
    direction += separation * fishBehavior.separationStr;
    direction += alignment * fishBehavior.alignmentStr;
    direction += cohesion * fishBehavior.cohesionStr;
    direction += wallRepulsion * wallRepulsionStrength;
    direction += rayRepulsion * mouseRayRepulsionStrength;

    let previousSpeed = clamp(length(fishData.direction), 0.0, 0.01);
    let directionLength = length(direction);

    if directionLength > 0.0 {
        direction = normalize(direction) * previousSpeed;
    } else {
        direction = vec3f(0.0, 0.0, 0.0);
    }

    let translation = direction * (min(999.0, timePassed) / 8.0);

    // Write only the moving fields; the destination keeps reset's scale, variant and flags.
    nextFishData[fishIndex].position = fishData.position + translation;
    nextFishData[fishIndex].direction = direction;
}
WGSL

FISH_COMPUTE_SOURCE :: #run String.join(FISH_PARAMS_WGSL, "\n", PROJECT_POINT_ON_LINE_WGSL, "\n",
                                        FISH_SIMULATE_WGSL);
