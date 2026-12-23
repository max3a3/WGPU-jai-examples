#!/usr/bin/env bash
set -euo pipefail
output_dir="$1"
cd "$(dirname "$0")"
npm ci --no-audit --no-fund
./node_modules/.bin/esbuild tweakpane_host.mjs --bundle --format=esm --outfile="$output_dir/tweakpane_host.mjs"
cp panel.css "$output_dir/"
