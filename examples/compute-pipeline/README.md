# Tiled matrix multiplication and GPU counter

A headless port of `ts-reference/compute-multiplication-increment.ts` from
`plan/29-compute-pipeline-example.md`. It multiplies a 6 × 8 signed integer matrix by an 8 × 5
matrix, increments a GPU counter after each multiplication, reads both back, and verifies all 30
outputs against an independent CPU triple loop. There is no canvas, window or asset.

## Layout

| File | Contents |
| --- | --- |
| `compute_pipeline.jai` | Dimensions, scalar buffers, named groups, pipelines, dispatch actions and typed readback |
| `shaders.jai` | Static 16 × 16 tiled multiplication and one-thread increment WGSL |
| `oracle.jai` | Capacity/dimension guards, deterministic signed fixtures and CPU matrix multiplication |
| `main.jai` | Headless native setup, CLI actions, verification and counter reporting |
| `smoke.jai` | Leak report and fixture orchestration |
| `smoke_checks.jai` | Default, negative and large GPU/CPU cases plus repeated-action checks |
| `smoke_rejections.jai` | Scalar storage, binding, alias, layout, range and lifetime rejection fixtures |

`main.jai` and `smoke.jai` each load `compute_pipeline.jai`, which loads the shaders and CPU oracle.

## Build and run

```sh
jaic -check      -import_dir modules examples/compute-pipeline/main.jai
jaic -check      -import_dir modules examples/compute-pipeline/smoke.jai
jaic -check -no_dce -import_dir modules examples/compute-pipeline/main.jai
jaic -check -no_dce -import_dir modules examples/compute-pipeline/smoke.jai

jaic -import_dir modules examples/compute-pipeline/main.jai  -exe .build/compute_pipeline.exe
jaic -import_dir modules examples/compute-pipeline/smoke.jai -exe .build/compute_pipeline_smoke.exe

./.build/compute_pipeline.exe
./.build/compute_pipeline.exe --runs 3
./.build/compute_pipeline.exe --runs 5 --verify-every 2
./.build/compute_pipeline.exe --runs 3 --increment-only
./.build/compute_pipeline_smoke.exe
```

`--runs N` performs a positive finite number of actions. Multiply mode rewrites deterministic signed
inputs for every run, dispatches multiplication followed by increment, and checks every active output
by default. `--verify-every N` defers matrix/counter reads until every Nth action and the final action;
this is an explicit throughput policy that checks fewer intermediate results. Increment-only mode
leaves the matrix untouched and increments the same process-local GPU counter once per action. No
arguments perform one default multiply and end with counter 1. Malformed arguments exit 2; GPU,
upload, dispatch, mismatch or readback failures exit 1.

## Resources and pass order

Each matrix buffer uses the reference capacity
`max(rows * inner, inner * cols, rows * cols)`. The default capacity is 48. Both CLI and smoke upload
sentinel-filled A/B tails. Smoke additionally seeds C's tail with `-1234567`; the CLI leaves C's
zero-initialized tail untouched because it only verifies the active result. The counter is a
one-element `u32` scalar array.

The matrix shared layout binds read-only A and B, read-write C and a 16-byte dimensions uniform at
offsets 0/4/8/12. A separate layout/group binds the writable counter. Both pipelines are created once
and reused. A multiply action submits matrix then increment through one `dispatchMany`; increment-only
submits just the counter dispatch. Queue-ordered typed readback observes the completed writes.
`compute_read_results` uses `readPair`, so the active matrix prefix and counter share one staging
buffer, one copy submission and one map.

`Scalar_Storage(s32)`/`Scalar_Storage(u32)` allocate four bytes per element with storage, copy-source
and copy-destination usage. `storageBufferBinding(..., .READ_ONLY/.READ_WRITE)` and
`namedStorageEntry` generate fixed WGSL arrays and native bindings from the same schema. Dispatch
rejects C aliasing either read-only input, while independent read-only slots may share one buffer.

## Tiling and correctness

Multiplication uses `@workgroup_size(16, 16, 1)` and two 256-element `i32` workgroup tiles. X advances
rows and Y advances columns. Every lane loads A/B with bounds checks and zero-fill, reaches the first
barrier, accumulates only the valid inner extent, and reaches the second barrier before the next tile.
Only the final C store is output-bounds guarded, so inactive edge lanes still preserve barrier
uniformity. The smoke seeds C's unused tail and proves it keeps its sentinel.

Dispatch is `ceil(rows / 16), ceil(cols / 16), 1`. Before pipeline creation the example checks 256
lanes, both workgroup dimensions, 2,048 bytes of workgroup storage, bindings, buffer/binding sizes and
dispatch limits. Inputs stay small enough for exact signed 32-bit accumulation; the CPU oracle uses
an `s64` accumulator and checks the final narrowing.

## Verification

The smoke covers:

- default 6 × 8 by 8 × 5 seed 1, including first/last row anchors, B's 8-element tail, C's 18-element
  sentinel tail and counter 1;
- a 1 × 1 negative product `-7 * 3 = -21`;
- 17 × 19 by 19 × 21 seed 3, crossing both output workgroup axes and a second inner tile, with A/C
  tail checks and all 357 active outputs compared;
- repeated multiply with rewritten inputs, all 30 default outputs changed, and increment-only after
  an input rewrite leaving the previous matrix byte-for-byte unchanged;
- valid single and paired subrange readback plus invalid element types/counts, write lengths, read
  ranges, foreign roots, missing storage/copy-source usage, wrong binding type/capacity/access/
  visibility, incompatible groups, read/write aliases, over-limit dispatch and released handles/pipelines;
- validation-clean native scopes, stable persistent ledger counts across dispatch/readback and zero
  leaked host allocations after root teardown.

`tools/run_tests.ps1` checks both entry points and runs the smoke in debug and release jobs. The smoke
passes 57 checks in debug and 54 in release, where the three ledger-count checks are compiled out;
both report zero leaked allocations. Jacket adds four CPU oracle tests, including overflow cleanup.
The example reports submit-to-readback only if timing is added later; it does not claim isolated GPU
execution time.
