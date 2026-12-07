// Vertex and fragment stages, the render pipeline, depth targets and the floor/fish draw recording,
// mirroring `render.ts`.
#import "Basic";
#import "Extensions/WebGPU";

FISH_RENDER_PARAMS_WGSL :: #run tprint(#string WGSL
const lightColor = vec3f(%, %, %);
const lightDirection = vec3f(%, %, %);
const backgroundColor = vec3f(%, %, %);
WGSL,
    LIGHT_COLOR.x, LIGHT_COLOR.y, LIGHT_COLOR.z,
    LIGHT_DIRECTION.x, LIGHT_DIRECTION.y, LIGHT_DIRECTION.z,
    BACKGROUND_COLOR.x, BACKGROUND_COLOR.y, BACKGROUND_COLOR.z);

FISH_VERTEX_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) canvasPosition: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) textureUV: vec2f,
    @location(3) variant: f32,
    @location(4) @interpolate(flat) applySeaFog: u32,
    @location(5) @interpolate(flat) applySeaDesaturation: u32,
};

fn rotationZ(angle: f32) -> mat4x4f {
    let c = cos(angle);
    let s = sin(angle);
    return mat4x4f(
        vec4f(c, s, 0.0, 0.0),
        vec4f(-s, c, 0.0, 0.0),
        vec4f(0.0, 0.0, 1.0, 0.0),
        vec4f(0.0, 0.0, 0.0, 1.0),
    );
}

fn rotationY(angle: f32) -> mat4x4f {
    let c = cos(angle);
    let s = sin(angle);
    return mat4x4f(
        vec4f(c, 0.0, -s, 0.0),
        vec4f(0.0, 1.0, 0.0, 0.0),
        vec4f(s, 0.0, c, 0.0),
        vec4f(0.0, 0.0, 0.0, 1.0),
    );
}

fn scaling(scale: f32) -> mat4x4f {
    return mat4x4f(
        vec4f(scale, 0.0, 0.0, 0.0),
        vec4f(0.0, scale, 0.0, 0.0),
        vec4f(0.0, 0.0, scale, 0.0),
        vec4f(0.0, 0.0, 0.0, 1.0),
    );
}

fn translation(offset: vec3f) -> mat4x4f {
    return mat4x4f(
        vec4f(1.0, 0.0, 0.0, 0.0),
        vec4f(0.0, 1.0, 0.0, 0.0),
        vec4f(0.0, 0.0, 1.0, 0.0),
        vec4f(offset, 1.0),
    );
}

@vertex
fn main(input: VertexInput, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
    let currentModelData = modelData[instanceIndex];

    var wavedVertex = PosAndNormal(input.modelPosition, input.modelNormal);
    if currentModelData.applySinWave == 1u {
        wavedVertex = applySinWave(instanceIndex, wavedVertex, currentTime);
    }

    // A degenerate direction keeps a finite orientation.
    var direction = vec3f(1.0, 0.0, 0.0);
    if length(currentModelData.direction) > 0.0 {
        direction = normalize(currentModelData.direction);
    }

    // Rotate the model so it aligns with its direction of movement.
    let yaw = -atan2(direction.z, direction.x) + 3.141592653589793;
    let pitch = asin(clamp(-direction.y, -1.0, 1.0));

    let worldPosition = translation(currentModelData.position)
        * rotationY(yaw)
        * rotationZ(pitch)
        * scaling(currentModelData.scale)
        * vec4f(wavedVertex.position, 1.0);

    let worldNormal = normalize((rotationY(yaw) * rotationZ(pitch) * vec4f(wavedVertex.normal, 1.0)).xyz);
    let canvasPosition = camera.projection * camera.view * worldPosition;

    var output: VertexOutput;
    output.canvasPosition = canvasPosition;
    output.worldPosition = worldPosition.xyz;
    output.worldNormal = worldNormal;
    output.textureUV = input.textureUV;
    output.variant = currentModelData.variant;
    output.applySeaFog = currentModelData.applySeaFog;
    output.applySeaDesaturation = currentModelData.applySeaDesaturation;
    return output;
}
WGSL

// Colour helpers shared by the fragment stage and the fixed-input smoke probe.
FISH_COLOR_HELPERS_WGSL :: #string WGSL
// RGB and HSV keep the upstream [0, 1] hue convention. Negative hue wraps once; saturation and
// value outside [0, 1] pass through the same linear arithmetic.
fn rgbToHsv(color: vec3f) -> vec3f {
    let maxc = max(color.r, max(color.g, color.b));
    let minc = min(color.r, min(color.g, color.b));
    let delta = maxc - minc;
    var hue = 0.0;

    if delta > 0.0 {
        if maxc == color.r {
            hue = (color.g - color.b) / delta;
        } else if maxc == color.g {
            hue = 2.0 + (color.b - color.r) / delta;
        } else {
            hue = 4.0 + (color.r - color.g) / delta;
        }
        hue = fract(hue / 6.0);
    }

    let saturation = select(0.0, delta / maxc, maxc > 0.0);
    return vec3f(hue, saturation, maxc);
}

fn hsvToRgb(hsv: vec3f) -> vec3f {
    let hue = fract(hsv.x) * 6.0;
    let sector = floor(hue);
    let f = hue - sector;
    let p = hsv.z * (1.0 - hsv.y);
    let q = hsv.z * (1.0 - f * hsv.y);
    let t = hsv.z * (1.0 - (1.0 - f) * hsv.y);

    if sector == 0.0 { return vec3f(hsv.z, t, p); }
    if sector == 1.0 { return vec3f(q, hsv.z, p); }
    if sector == 2.0 { return vec3f(p, hsv.z, t); }
    if sector == 3.0 { return vec3f(p, q, hsv.z); }
    if sector == 4.0 { return vec3f(t, p, hsv.z); }
    return vec3f(hsv.z, p, q);
}

fn seaFog(color: vec3f, distanceFromCamera: f32) -> vec3f {
    let fogParameter = max(0.0, (distanceFromCamera - 1.5) * 0.2);
    let fogFactor = fogParameter / (1.0 + fogParameter);
    return mix(color, backgroundColor, fogFactor);
}
WGSL

FISH_FRAGMENT_WGSL :: #string WGSL
struct VertexOutput {
    @builtin(position) canvasPosition: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) textureUV: vec2f,
    @location(3) variant: f32,
    @location(4) @interpolate(flat) applySeaFog: u32,
    @location(5) @interpolate(flat) applySeaDesaturation: u32,
};

@fragment
fn main(input: VertexOutput) -> @location(0) vec4f {
    // Phong reflection, then sea desaturation and fog.
    let textureColor = textureSample(modelTexture, tgpu_sampler, input.textureUV).rgb;

    let ambient = 0.5 * textureColor * lightColor;

    let cosTheta = dot(input.worldNormal, lightDirection);
    let diffuse = max(0.0, cosTheta) * textureColor * lightColor;

    let viewSource = normalize(camera.position.xyz - input.worldPosition);
    let reflectSource = normalize(reflect(-1.0 * lightDirection, input.worldNormal));
    let specularStrength = pow(max(0.0, dot(viewSource, reflectSource)), 16.0);
    let specular = specularStrength * lightColor;

    let lightedColor = ambient + diffuse + specular;
    let distanceFromCamera = length(camera.position.xyz - input.worldPosition);

    var desaturatedColor = lightedColor;
    if input.applySeaDesaturation == 1u {
        let desaturationFactor = -atan2((distanceFromCamera - 5.0) / 10.0, 1.0) / 3.0;
        var hsv = rgbToHsv(desaturatedColor);
        hsv.y += desaturationFactor / 2.0;
        hsv.z += desaturationFactor;
        // Per-fish hue shift.
        hsv.x += (input.variant - 0.5) * 0.2;
        desaturatedColor = hsvToRgb(hsv);
    }

    var foggedColor = desaturatedColor;
    if input.applySeaFog == 1u {
        foggedColor = seaFog(foggedColor, distanceFromCamera);
    }

    return vec4f(foggedColor, 1.0);
}
WGSL

FISH_VERTEX_SOURCE :: #run String.join(FISH_RENDER_PARAMS_WGSL, "\n", POS_AND_NORMAL_WGSL, "\n",
                                       APPLY_SIN_WAVE_WGSL, "\n", FISH_VERTEX_WGSL);

FISH_FRAGMENT_SOURCE :: #run String.join(FISH_RENDER_PARAMS_WGSL, "\n", FISH_COLOR_HELPERS_WGSL, "\n",
                                       FISH_FRAGMENT_WGSL);

// Fixed-input probe through the same colour helpers. One invocation packs seven RGBA results into
// `results`, a scalar u32 storage array supplied by the smoke.
FISH_COLOR_PROBE_WGSL :: #string WGSL
fn packColor(color: vec3f) -> u32 {
    let c = clamp(color, vec3f(0.0), vec3f(1.0));
    return u32(round(c.r * 255.0)) | (u32(round(c.g * 255.0)) << 8u) |
           (u32(round(c.b * 255.0)) << 16u) | (255u << 24u);
}

@compute @workgroup_size(1)
fn main() {
    results[0] = packColor(hsvToRgb(vec3f(0.0, 1.0, 1.0)));
    results[1] = packColor(hsvToRgb(vec3f(1.0 / 3.0, 1.0, 1.0)));
    results[2] = packColor(hsvToRgb(vec3f(2.0 / 3.0, 1.0, 1.0)));
    results[3] = packColor(hsvToRgb(vec3f(7.0 / 6.0, 1.0, 1.0)));
    results[4] = packColor(hsvToRgb(vec3f(-1.0 / 3.0, 1.0, 1.0)));
    results[5] = packColor(hsvToRgb(vec3f(0.0, 1.5, 0.5)));
    results[6] = packColor(seaFog(vec3f(1.0, 0.0, 0.0), 20.0));
}
WGSL

FISH_COLOR_PROBE_SOURCE :: #run String.join(FISH_RENDER_PARAMS_WGSL, "\n", FISH_COLOR_HELPERS_WGSL, "\n",
                                            FISH_COLOR_PROBE_WGSL);

FISH_DEPTH_FORMAT :: WGPUTextureFormat.Depth24Plus;

// The pipeline, depth target and the current draw states. The scene owns the buffers, groups and
// uniforms the states borrow.
Fish_Renderer :: struct {
    format: WGPUTextureFormat;
    pipeline: tgpu.Bound_Render_Pipeline;
    depth: tgpu.Texture;
    depth_width, depth_height: s32;
    floor_state: tgpu.Draw_State;
    fish_states: [2] tgpu.Draw_State;
    floor_polygon_count: s64;
    fish_polygon_count: s64;
    fish_count: s64;
}

fish_create_render_pipeline :: (root: *tgpu.Root, layout: *tgpu.Shared_Bind_Group_Layout,
                                format: WGPUTextureFormat,
                                model_buffer: tgpu.Buffer) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    return tgpu.createRenderPipeline(root, .{
        vertex_buffer = model_buffer,
        vertex = tgpu.vertexFn(FISH_VERTEX_SOURCE),
        fragment = tgpu.fragmentFn(FISH_FRAGMENT_SOURCE),
        targets = .{ format = format },
        depth_stencil = .{
            format = FISH_DEPTH_FORMAT,
            depth_write_enabled = true,
            compare = .Less,
        },
        shared_layout = layout,
    });
}

// Rebuilds the draw states against the current pipeline. Groups and vertex buffers survive a
// surface-format rebuild, so only the pipeline-derived states change. The fish storage buffers are
// read by instance index, so both draw states share one model vertex stream.
fish_bind_render_states :: (renderer: *Fish_Renderer, floor_buffer, fish_buffer: tgpu.Buffer,
                            floor_group: tgpu.BindGroup, fish_groups: [2] tgpu.BindGroup) -> bool {
    renderer.floor_state = tgpu.withVertexBuffer(renderer.pipeline, 0, floor_buffer);
    renderer.floor_state = tgpu.withBindGroup(renderer.floor_state, 0, floor_group);

    if !renderer.floor_state.pipeline.pipeline {
        log_error("3d fish: could not prepare the floor draw state");
        return false;
    }

    for index: 0..1 {
        state := tgpu.withVertexBuffer(renderer.pipeline, 0, fish_buffer);
        state = tgpu.withBindGroup(state, 0, fish_groups[index]);

        if !state.pipeline.pipeline {
            log_error("3d fish: could not prepare fish draw state %", index);
            return false;
        }

        renderer.fish_states[index] = state;
    }

    return true;
}

// Replaces the depth target for a new positive drawable extent.
fish_resize_depth :: (root: *tgpu.Root, renderer: *Fish_Renderer, width, height: s32) -> bool {
    if width <= 0 || height <= 0 return false;

    if renderer.depth.root && renderer.depth_width == width && renderer.depth_height == height return true;

    next, next_ok := tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = FISH_DEPTH_FORMAT,
        usage = .RenderAttachment,
        label = "3d fish depth",
    });

    if !next_ok return false;

    tgpu.release(*renderer.depth);
    renderer.depth = next;
    renderer.depth_width = width;
    renderer.depth_height = height;

    return true;
}

// Records the floor then the fish into one render pass on `encoder`: the pass clears colour and
// depth once, and the fish load the floor's results.
fish_record_render :: (encoder: WGPUCommandEncoder, renderer: *Fish_Renderer,
                       colour_view: WGPUTextureView, index: s32) -> bool {
    if !colour_view || !renderer.depth.native_view {
        log_error("3d fish: the frame needs a colour view and depth target");
        return false;
    }

    colour: WGPURenderPassColorAttachment;
    colour.view = colour_view;
    colour.loadOp = .Clear;
    colour.storeOp = .Store;
    colour.clearValue = .{ BACKGROUND_COLOR.x, BACKGROUND_COLOR.y, BACKGROUND_COLOR.z, 1.0 };

    depth: WGPURenderPassDepthStencilAttachment;
    depth.view = renderer.depth.native_view;
    depth.depthLoadOp = .Clear;
    depth.depthStoreOp = .Store;
    depth.depthClearValue = 1.0;

    desc: WGPURenderPassDescriptor;
    desc.colorAttachmentCount = 1;
    desc.colorAttachments = *colour;
    desc.depthStencilAttachment = *depth;

    pass := wgpuCommandEncoderBeginRenderPass(encoder, *desc);

    if !pass {
        log_error("3d fish: could not begin the render pass");
        return false;
    }

    drawn := tgpu.drawToPass(pass, renderer.floor_state, cast(u32) renderer.floor_polygon_count);
    if drawn drawn = tgpu.drawToPass(pass, renderer.fish_states[index], cast(u32) renderer.fish_polygon_count,
                                     cast(u32) renderer.fish_count);

    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    return drawn;
}

fish_release_renderer :: (renderer: *Fish_Renderer) {
    tgpu.release(*renderer.pipeline);
    tgpu.release(*renderer.depth);
    renderer.* = .{};
}
