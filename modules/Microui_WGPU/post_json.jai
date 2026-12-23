// Write caller-supplied JSON bytes at a relative asset path.
post_json :: (path: string, json: string) -> bool {
    if !Assets.asset_path_is_relative(path) return false;
    #if OS == .WASM {
        name :: "jai_asset_post_json";
        if !jai_host_provides(name.data, cast(u64) name.count) return false;
        return jai_asset_post_json(path.data, cast(u64) path.count,
                                   json.data, cast(u64) json.count) != 0;
    } else {
        parent := String.path_strip_filename(path);
        if parent && !File.make_directory_if_it_does_not_exist(parent, recursive = true) return false;
        return File.write_entire_file(path, json);
    }
}

#scope_file
#if OS == .WASM {
    jai_asset_post_json :: (path: *u8, path_count: u64, body: *u8, body_count: u64) -> u32 #foreign;
} else {
    File :: #import "File";
    String :: #import "String";
}
