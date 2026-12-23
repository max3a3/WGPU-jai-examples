#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

jacket build --target web

output_dir="$project_dir/target/out/web/debug"
cp index.html "$output_dir/index.html"

shared_dir="$project_dir/../shared"
for file in loader.mjs engine.mjs aot_host.mjs wasi_host.mjs wasm_imports.mjs canvas_input.mjs audio_host.mjs websocket_host.mjs; do
    cp "$shared_dir/$file" "$output_dir/$file"
done

mkdir -p "$output_dir/assets/ui-example"
cp "$project_dir/../../examples/assets/ui-example/ui-example.wgsl" "$output_dir/assets/ui-example/ui-example.wgsl"
bash "$shared_dir/build_panel.sh" "$output_dir"

printf 'Built WebAssembly site: %s\n' "$output_dir"
printf 'Serve it with: python3 -m http.server -d "%s"\n' "$output_dir"
