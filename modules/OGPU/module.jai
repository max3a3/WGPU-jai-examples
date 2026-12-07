// OGPU: a small WebGPU engine ported from oframe/ogpu.
//
// The renderer owns engine state, traversal and pass scheduling; a borrowed GPU_Context carries the
// device, queue and presentation format that every resource factory receives. The port keeps one
// owner per native handle and reports the surface and device recoveries as different outcomes.

#import "Basic";
#import "Math";
#import "Window_Type";
#import "Extensions/WebGPU";

#load "gpu.jai";
#load "math.jai";
#load "transform.jai";
#load "camera.jai";
#load "orbit.jai";
#load "animation.jai";
#load "scene.jai";
#load "geometry.jai";
#load "primitives.jai";
#load "uniform_buffer.jai";
#load "storage_buffer.jai";
#load "texture.jai";
#load "pipeline_layout.jai";
#load "shader.jai";
#load "shader_bind_groups.jai";
#load "compute_kernel.jai";
#load "skin_setup.jai";
#load "skin.jai";
#load "per_draw_buffer.jai";
#load "per_draw_storage.jai";
#load "engine_bind_groups.jai";
#load "mesh.jai";
#load "raycast.jai";
#load "mesh_pipeline.jai";
#load "pipeline_registry.jai";
#load "render_queue.jai";
#load "surface.jai";
#load "target.jai";
#load "renderer.jai";
#load "renderer_scene.jai";
