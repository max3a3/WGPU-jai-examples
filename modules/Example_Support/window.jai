#import "Basic";
#import "Window_Creation";
#import "Extensions/WebGPU";

Window_App :: struct {
    window: Window_Type;
    instance: WGPUInstance;
    surface: WGPUSurface;
    adapter: WGPUAdapter;
    device: WGPUDevice;
}

// Creates the native window, instance, surface, adapter and device. Examples share the 1280 x 720
// default and pass their own size only when it differs.
open_window :: (title: string, width := 1280, height := 720) -> app: Window_App, success: bool {
    defer { if !success close_window(*app); }

    if width <= 0 || height <= 0 {
        log_error("%: window dimensions must be positive", title);
        return;
    }

    app.window = create_window(width, height, title);

    if app.window == WT.INVALID_WINDOW {
        log_error("%: could not create a window", title);
        return;
    }

    app.instance = wgpuCreateInstance(null);

    if !app.instance {
        log_error("%: could not create a WebGPU instance", title);
        return;
    }

    // The surface has to exist before adapter selection so the adapter is compatible with it.
    app.surface = webgpu_create_surface(app.instance, app.window);

    if !app.surface {
        log_error("%: could not create a surface for the window", title);
        return;
    }

    options: WGPURequestAdapterOptions;
    options.compatibleSurface = app.surface;

    app.adapter = webgpu_request_adapter(app.instance, *options);

    if !app.adapter {
        log_error("%: no adapter is compatible with the window surface", title);
        return;
    }

    info: WGPUAdapterInfo;

    if wgpuAdapterGetInfo(app.adapter, *info) == .Success {
        print("%: adapter % (%)\n", title, to_string(info.description), info.backendType);
        wgpuAdapterInfoFreeMembers(info);
    }

    app.device = request_device(app.instance, app.adapter);

    if !app.device {
        log_error("%: could not create a device", title);
        return;
    }

    success = true;
    return;
}

close_window :: (app: *Window_App) {
    if app.surface {
        wgpuSurfaceRelease(app.surface);
        app.surface = null;
    }

    if app.device {
        wgpuDeviceRelease(app.device);
        app.device = null;
    }

    if app.adapter {
        wgpuAdapterRelease(app.adapter);
        app.adapter = null;
    }

    if app.instance {
        wgpuInstanceRelease(app.instance);
        app.instance = null;
    }
    if app.window != WT.INVALID_WINDOW {
        #if OS == .WINDOWS {
            Windows.DestroyWindow(app.window);
        } else #if OS == .MACOS {
            Cocoa.close_window(cast(*void) app.window);
        } else #if OS == .LINUX {
            for window: X11.x_global_windows {
                if window != app.window continue;
                X11.XDestroyWindow(X11_Connection.get_display(), window);
                X11_Connection.release_window(window);
                break;
            }
        }
        app.window = WT.INVALID_WINDOW;
    }
}

#scope_file
#if OS == .WINDOWS {
    Windows :: #import "Windows";
} else #if OS == .MACOS {
    Cocoa :: #import "internal/window/cocoa";
} else #if OS == .LINUX {
    X11 :: #import "X11";
    X11_Connection :: #import "internal/window/connection";
}
