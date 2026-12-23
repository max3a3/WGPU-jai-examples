# `Extensions/Assets`: add `post_json` to save JSON next to `load_asset`

## Request

`Extensions/Assets` can load a relative asset natively and in the browser, but has no way to write one back.
I'd like a counterpart, `post_json`, for saving settings, levels or material values from a tool UI.

## Current workaround

We keep the procedure in our own module (tested against jacket 0.47.0's stdlib) and have to hand-edit
`engine.mjs` and `aot_host.mjs` to add the host function. Those edits must be reapplied
whenever the host files are updated.

## Example usage

[`wasm-project/metals`](https://github.com/max3a3/WGPU-jai-examples/tree/master/wasm-project/metals) saves material
settings with `post_json`:

- [`examples/metals/persistence.jai`](https://github.com/max3a3/WGPU-jai-examples/blob/master/examples/metals/persistence.jai) makes the call
- [`wasm-project/metals/server.mjs`](https://github.com/max3a3/WGPU-jai-examples/blob/master/wasm-project/metals/server.mjs) accepts the POST

## Proposed code

In `stdlib/Extensions/Assets/module.jai`:

```jai
// Write caller-supplied JSON bytes at a relative asset path.
post_json :: (path: string, json: string) -> bool {
    if !asset_path_is_relative(path) return false;
    #if OS == .WASM {
        name :: "jai_asset_post_json";
        if !jai_host_provides(name.data, cast(u64) name.count) return false;
        return jai_asset_post_json(path.data, cast(u64) path.count,
                                   json.data, cast(u64) json.count) != 0;
    } else {
        parent := path_strip_filename(path);
        if parent && !make_directory_if_it_does_not_exist(parent, recursive = true) return false;
        return write_entire_file(path, json);
    }
}

// with the other WASM host procedures:
jai_asset_post_json :: (path: *u8, path_count: u64, body: *u8, body_count: u64) -> u32 #foreign;
```

Browser host, next to `jai_asset_fetch` in `assetFunctions` (`engine.mjs`):

```js
async jai_asset_post_json([at, length, body, size]) {
  try {
    const path = decoder.decode(view(Uint8Array, at, address(length), "asset path"));
    if (!relative(path)) return 0;
    const url = new URL(path, root);
    if (url.origin !== root.origin || !url.pathname.startsWith(root.pathname) ||
        (page && url.origin !== new URL(page).origin)) return 0;
    // Snapshot before suspension. The WASM heap may grow during fetch.
    const bytes = view(Uint8Array, body, address(size), "JSON body").slice();
    const response = await fetch(url, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: bytes,
      mode: "same-origin", credentials: "same-origin", redirect: "follow",
    });
    return response.ok ? 1 : 0;
  } catch { return 0; }
},
```

Also:
- add `"jai_asset_post_json"` to `SUSPENDING` in `aot_host.mjs`
- add a `jai_asset_post_json` stub returning 0 in `stdlib/internal/wasi-runtime`, like the other asset procedures

## Behavior

- Absolute paths, `..`, backslashes and `:` are rejected on all platforms.
- Native: creates parent directories and writes relative to the working directory.
- Browser: POSTs `application/json` to the asset base, same origin only; true on HTTP 2xx. The server must accept the POST.
- The bytes are not validated as JSON.

## Open questions

- On WASI, or a page without the host function, this returns false. `load_asset` instead falls back to the file system. Should `post_json` do the same?
- `load_asset` also looks next to the executable, but `post_json` writes only to the working directory. Is that acceptable?
- The native write is not atomic. Should it write to a temporary file and rename?
- Would a more general `save_asset(path, bytes)` with a content type be preferred?
