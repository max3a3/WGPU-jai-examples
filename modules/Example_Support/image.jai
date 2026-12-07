// Shared image decoding for examples that upload RGBA8 textures.

#import "Basic";
#import "Extensions/Assets";
Image :: #import "Extensions/Image";

// Decodes a JPEG/PNG into a new RGBA8 image. The caller frees it with `free_rgba8`.
// The path resolves through the asset loader (working directory, then next to the executable).
load_rgba8 :: (path: string) -> image: Image.Image, success: bool {
    bytes, found := load_asset(path);

    if !found {
        log_error("could not read the image '%'", path);
        return .{}, false;
    }

    defer array_free(bytes);

    decoded, decoded_ok, decode_error := Image.decode_image_as(bytes, .RGBA8);

    if !decoded_ok {
        log_error("could not decode '%': %", path, decode_error);
        return .{}, false;
    }

    return decoded, true;
}

free_rgba8 :: (image: *Image.Image) {
    Image.deinit(image);
}
