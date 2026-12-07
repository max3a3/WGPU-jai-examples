struct Uniforms {
  model: mat4x4f,
  viewProjection: mat4x4f,
  lightDirection: vec4f,
};

@group(0) @binding(0) var<uniform> uni: Uniforms;

struct VertexInput {
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
};

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) normal: vec3f,
  @location(1) worldPosition: vec3f,
  @location(2) localPosition: vec3f,
};

@vertex
fn vs(input: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let worldPosition = uni.model * vec4f(input.position, 1.0);
  out.position = uni.viewProjection * worldPosition;
  out.normal = (uni.model * vec4f(input.normal, 0.0)).xyz;
  out.worldPosition = worldPosition.xyz;
  out.localPosition = input.position;
  return out;
}

fn reliefNormal(worldPosition: vec3f, surfaceNormal: vec3f, heightGradient: vec2f, strength: f32) -> vec3f {
  let normal = normalize(surfaceNormal);
  let positionX = dpdx(worldPosition);
  let positionY = dpdy(worldPosition);
  let tangentX = cross(positionY, normal);
  let tangentY = cross(normal, positionX);
  let determinant = dot(positionX, tangentX);
  let gradient = (tangentX * heightGradient.x + tangentY * heightGradient.y) *
    sign(determinant) / max(abs(determinant), 0.00000001);
  return normalize(normal - gradient * strength);
}
