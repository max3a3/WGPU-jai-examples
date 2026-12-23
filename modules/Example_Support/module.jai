// Reusable infrastructure for the rendering examples.
#if OS == .WASM {
    #load "pointer.jai";
    #load "orbit_camera.jai";
    #load "clock.jai";
    #load "obj.jai";
} else {
    #load "device.jai";
    #load "window.jai";
    #load "pointer.jai";
    #load "orbit_camera.jai";
    #load "clock.jai";
    #load "obj.jai";
    #load "image.jai";
}
