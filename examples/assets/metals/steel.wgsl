struct SteelUniforms {
  baseColor: vec4f,
  scratchColor: vec4f,
  scratchScale: f32,
  scratchWidth: f32,
  specularStrength: f32,
  shininess: f32,
  normalStrength: f32,
  cameraPosition: vec4f,
};

@group(1) @binding(0) var<uniform> steel: SteelUniforms;

fn steelHash(p: vec2f) -> f32 {
  var v = fract(p * vec2f(443.8975, 397.2973));
  v += dot(v, v + vec2f(19.19));
  return fract(v.x * v.y);
}

fn steelNoise(p: vec2f) -> f32 {
  let cell = floor(p);
  var f = fract(p);
  f = f * f * (vec2f(3.0) - 2.0 * f);
  let a = steelHash(cell);
  let b = steelHash(cell + vec2f(1.0, 0.0));
  let c = steelHash(cell + vec2f(0.0, 1.0));
  let d = steelHash(cell + vec2f(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn steelFbm(p: vec2f) -> f32 {
  var value = 0.0;
  var amplitude = 0.5;
  var frequency = 1.0;
  for (var index = 0; index < 6; index++) {
    value += amplitude * steelNoise(p * frequency);
    frequency *= 2.0;
    amplitude *= 0.5;
  }
  return value;
}

fn steelDirectionalNoise(p: vec2f, angle: f32) -> f32 {
  let c = cos(angle);
  let s = sin(angle);
  let rotated = vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
  return steelNoise(rotated * vec2f(0.1, 8.0));
}

fn steelScratches(p: vec2f) -> f32 {
  return steelDirectionalNoise(p * 3.0, 0.1) * 0.4 +
    steelDirectionalNoise(p * 5.0 + vec2f(3.7), 0.3) * 0.3 +
    steelDirectionalNoise(p * 4.0 + vec2f(7.1), -0.15) * 0.2 +
    steelDirectionalNoise(p * 10.0 + vec2f(1.3), 0.05) * 0.1;
}

fn steelCircularMarks(p: vec2f) -> f32 {
  let angle = atan2(p.y, p.x);
  return steelNoise(vec2f(angle * 10.0, length(p) * 20.0));
}

fn steelHeight(p: vec2f) -> f32 {
  let noise = steelScratches(p);
  let circular = steelCircularMarks(p);
  let width = clamp(steel.scratchWidth * 4.0, 0.0, 0.6);
  let scratches = smoothstep(0.5 - width, 0.5 + width, noise * 0.92 + circular * 0.08);
  return select(0.0, scratches, steel.scratchWidth >= 0.0001);
}

@fragment
fn steelFs(input: VertexOutput) -> @location(0) vec4f {
  // The shared vertex shader assumes uniform model scale.
  let modelRotation = mat3x3f(uni.model[0].xyz, uni.model[1].xyz, uni.model[2].xyz);
  let localNormal = abs(normalize(transpose(modelRotation) * input.normal));
  let weights = localNormal * localNormal;
  let blend = weights / max(dot(weights, vec3f(1.0)), 0.0001);
  let uvScale = steel.scratchScale * 0.12;
  let pattern = steelHeight(input.localPosition.yz * uvScale) * blend.x +
    steelHeight(input.localPosition.xz * uvScale) * blend.y +
    steelHeight(input.localPosition.xy * uvScale) * blend.z;
  let height = pattern;
  let surfaceNormal = reliefNormal(
    input.worldPosition, input.normal, vec2f(dpdx(height), dpdy(height)), steel.normalStrength,
  );
  let baseVariation = (
    steelFbm(input.localPosition.yz * 2.0) * blend.x +
    steelFbm(input.localPosition.xz * 2.0) * blend.y +
    steelFbm(input.localPosition.xy * 2.0) * blend.z
  ) * 0.05;
  let color = mix(steel.baseColor.rgb, steel.scratchColor.rgb, pattern * 0.65) +
    vec3f(baseVariation, baseVariation * 0.8, baseVariation * 1.1);
  let normal = normalize(surfaceNormal);
  let viewDirection = normalize(steel.cameraPosition.xyz - input.worldPosition);
  let light = normalize(uni.lightDirection.xyz);
  let fill = normalize(vec3f(-0.3, -0.5, 0.8));
  let halfway = normalize(light + viewDirection);
  let fillHalfway = normalize(fill + viewDirection);
  let diffuse = max(dot(normal, light), 0.0);
  let fillDiffuse = max(dot(normal, fill), 0.0) * 0.3;
  let broadSpecular = pow(max(dot(normal, halfway), 0.0), max(steel.shininess * 0.625, 2.0));
  let tightSpecular = pow(max(dot(normal, halfway), 0.0), steel.shininess);
  let fillSpecular = pow(max(dot(normal, fillHalfway), 0.0), max(steel.shininess * 1.25, 2.0)) * 0.3;
  let specular = (tightSpecular * 0.7 + broadSpecular * 0.15 + fillSpecular) *
    steel.specularStrength;
  let fresnel = pow(1.0 - max(dot(normal, viewDirection), 0.0), 3.0);
  var shaded = color * (0.25 + diffuse * 0.5 + fillDiffuse) +
    vec3f(1.0, 0.98, 0.95) * specular +
    vec3f(0.7, 0.72, 0.75) * fresnel * 0.15;
  shaded = shaded / (shaded + vec3f(1.0));
  return vec4f(
    shaded,
    steel.baseColor.a,
  );
}
