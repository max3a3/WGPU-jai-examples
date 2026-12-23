#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

jacket build --target web
npm ci --no-audit --no-fund

output_dir="$project_dir/target/out/web/debug"
cp index.html "$output_dir/index.html"

shared_dir="$project_dir/../shared"
for file in loader.mjs engine.mjs aot_host.mjs wasi_host.mjs wasm_imports.mjs canvas_input.mjs audio_host.mjs websocket_host.mjs; do
    cp "$shared_dir/$file" "$output_dir/$file"
done

mkdir -p "$output_dir/assets/metals"
cp "$project_dir/../../examples/assets/metals/vertex.wgsl" "$output_dir/assets/metals/vertex.wgsl"
cp "$project_dir/../../examples/assets/metals/steel.wgsl" "$output_dir/assets/metals/steel.wgsl"
bash "$shared_dir/build_panel.sh" "$output_dir"

printf 'Built WebAssembly site: %s\n' "$output_dir"
printf 'Serve with persistence: npm --prefix "%s" start\n' "$project_dir"
