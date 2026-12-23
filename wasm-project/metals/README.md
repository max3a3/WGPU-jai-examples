# Metals in the browser

Metals renders a rotating scratched-steel sphere with WebGPU. Use the
**Steel material** panel to change the finish, then save a preset and
reload the page to see it restored.

Jai runs the scene as WebAssembly (WASM). Tweakpane draws the controls in
the browser. One local Express server serves the entire app and saves the
material on disk.

## Run it locally

You'll need Bash, Jacket 0.47.0, LLVM's LLD linker, Node.js with npm, and
a browser with WebGPU and WebAssembly JavaScript Promise Integration (JSPI).
The first build needs network access to install the locked npm dependencies.

From the repository root, run

```sh
cd wasm-project/metals
./build.sh
npm start
```

Open **[http://127.0.0.1:8083](http://127.0.0.1:8083)**. Keep the terminal
running while you use the app. Press **Ctrl+C** there to stop the server.
To use another port, run `PORT=9090 npm start` and open the address it prints.

The remaining commands assume you're in `wasm-project/metals`.

## Try a first edit

1. Click the **Steel** swatch and enter `#4d8794`. The sphere should change
   color immediately.
2. Set **scratch width** to `0.075` and click **Save**. Wait for **Saved**.
3. Change the color again without saving, then reload. The saved color and
   scratch width should return.

Click the panel title to collapse it. With the canvas focused, **W** reopens
a closed panel, **Up/Down** select a control, **Left/Right** adjust it, and
**Escape** exits the example. Reload to run it again.

## Where the settings live

The first successful save creates **`wasm-project/metals/material.json`**
beside [server.mjs](server.mjs). It's ignored by Git and survives rebuilds.
Every tab using this server shares one preset. The last successful save wins.
To restore the defaults, rename the file to `material.backup.json` and reload.

| Request | What Express does |
| --- | --- |
| `GET /` | Serves the built page, which requests the WASM, JavaScript and shader files from the same server. |
| `GET /material.json` | Returns the saved JSON without caching. Before the first save, HTTP 204 means there is no preset yet. |
| `POST /material.json` | Validates the JSON, replaces the file and returns HTTP 204 on success. |

On startup, Jai uses `Extensions/Assets.load_asset("material.json")` and
`Extensions/Json` to load the two RGB colors and five numeric settings before
the first frame. Missing or invalid settings leave the defaults in place.
On Save, Jai serializes the material values and calls `Microui_WGPU.post_json`.
The browser sends the JSON to the same relative URL. You can watch these
requests in the browser's **Network** tab by filtering for `material.json`.

The server listens on loopback and has no authentication. Keep it local.
A native Metals build launched with this directory as its working directory
reads and writes the same preset directly.

## How the project fits together

| Start here | What it does |
| --- | --- |
| [jacket.toml](jacket.toml) and [build.sh](build.sh) | Compile [the Jai entry point](../../examples/metals/main.jai) for the web, install npm dependencies, copy the page and shaders, and bundle Tweakpane with esbuild. |
| [index.html](index.html) and [loader.mjs](../shared/loader.mjs) | Provide the canvas, load `metals.wasm`, and connect WebGPU, input, asset requests and Tweakpane to Jai. |
| [gui.jai](../../examples/metals/gui.jai) and [tweakpane_host.mjs](../shared/tweakpane_host.mjs) | Declare controls with `Microui_WGPU` and turn them into browser widgets. Jai applies edits before drawing the sphere. |
| [materials.jai](../../examples/metals/materials.jai) and [persistence.jai](../../examples/metals/persistence.jai) | Define defaults, ranges and the saved JSON fields. If you change the schema or ranges, update validation in [server.mjs](server.mjs) too. |
| [Shader sources](../../examples/assets/metals/) | Compute the sphere's position and scratched-steel appearance. |

Edit the sources above. `target/out/web/debug/` is generated. After changing
Jai, shaders, HTML or browser host code, rerun `./build.sh` and reload.
Restart `npm start` after changing the Express server.

## Troubleshooting and tests

- **Page missing or stale** — Run the full `./build.sh` script. Jacket alone
  skips the shared host, shaders and Tweakpane bundle.
- **WebGPU or JSPI unavailable** — Check the status bar and browser console.
  Use a browser that exposes both `navigator.gpu` and `WebAssembly.Suspending`.
- **Save failed** — Check that the page is served by Express. A static file
  server can display the scene but cannot handle the POST. Check the response
  in the Network tab and confirm the project directory is writable.

Run `npm test` after building to check the server and JSON transport.
The [shared browser tests](../shared/README.md#tweakpane-panels) also exercise
the Save button and reload using a temporary directory.

See the [Metals example guide](../../examples/metals/README.md) for material
ranges, native builds and rendering details.
