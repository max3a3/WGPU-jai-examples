// Jacket passes scalar arguments as slots. The page may read or write these
// pointers only during the synchronous call. No native UI resources live here.
#import "Basic";
#import "Extensions/WebGPU";
tgpu :: #import "T_WGPU";

RGBA :: struct { r, g, b, a: u8; }
Panel :: struct { handle: u32; }

init :: (p: *Panel, _root: *tgpu.Root, _format: WGPUTextureFormat, _size: s32 = 18) -> bool {
    name := "mui_create";
    if !jai_host_provides(name.data, cast(u64) name.count) {
        log_error("Microui_WGPU: missing Tweakpane host");
        return false;
    }
    p.handle = mui_create();
    return p.handle != 0;
}

release :: (p: *Panel) {
    if p.handle mui_release(p.handle);
    p.handle = 0;
}

begin :: (p: *Panel, title: string) -> bool { return mui_begin(p.handle, title.data, title.count) != 0; }
end :: (p: *Panel) { mui_end(p.handle); }
pending :: (p: *Panel) -> bool { return mui_pending(p.handle) != 0; }
reopen :: (p: *Panel, _title: string) { mui_reopen(p.handle); }
row :: (p: *Panel, columns: s32, _height: s32 = 0) { mui_row(p.handle, columns); }
label :: (p: *Panel, text: string) { mui_label(p.handle, text.data, text.count); }
button :: (p: *Panel, text: string) -> bool { return mui_button(p.handle, text.data, text.count) != 0; }
header :: (p: *Panel, text: string) -> bool { return mui_header(p.handle, text.data, text.count) != 0; }
rgb :: (p: *Panel, text: string, value: *RGBA) -> bool { return mui_color(p.handle, text.data, text.count, value, 3) != 0; }
rgba :: (p: *Panel, text: string, value: *RGBA) -> bool { return mui_color(p.handle, text.data, text.count, value, 4) != 0; }
slider :: (p: *Panel, text: string, value: *float64, low, high, step: float64, digits: s32) -> bool {
    return mui_slider(p.handle, text.data, text.count, value, low, high, step, digits) != 0;
}

#scope_module
jai_host_provides :: (name: *u8, count: u64) -> u32 #foreign;

#scope_file
mui_create :: () -> u32 #foreign;
mui_release :: (id: u32) #foreign;
mui_begin :: (id: u32, text: *u8, length: s64) -> u32 #foreign;
mui_end :: (id: u32) #foreign;
mui_pending :: (id: u32) -> u32 #foreign;
mui_reopen :: (id: u32) #foreign;
mui_row :: (id: u32, columns: s32) #foreign;
mui_label :: (id: u32, text: *u8, length: s64) #foreign;
mui_button :: (id: u32, text: *u8, length: s64) -> u32 #foreign;
mui_header :: (id: u32, text: *u8, length: s64) -> u32 #foreign;
mui_color :: (id: u32, text: *u8, length: s64, value: *RGBA, channels: u32) -> u32 #foreign;
mui_slider :: (id: u32, text: *u8, length: s64, value: *float64, low, high, step: float64, digits: s32) -> u32 #foreign;
