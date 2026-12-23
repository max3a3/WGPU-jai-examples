Assets :: #import "Extensions/Assets";
#load "post_json.jai";

// Portable panels use Tweakpane on the web and the native renderer below.
#if OS == .WASM {
    #load "panel_wasm.jai";
} else {
    #load "panel_native.jai";
    #load "font_atlas.jai";
    #load "font.jai";
    #load "renderer.jai";
    #load "commands.jai";
    #load "widgets.jai";
}
