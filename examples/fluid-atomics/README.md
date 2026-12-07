# Fluid With Atomics

Native port of the local TypeGPU [fluid-with-atomics example](../../ts-reference/fluid-with-atomics/).
A 32×32 grid is stepped every 25 ms on the GPU: the compute pass reads the previous water snapshot
and accumulates the next one with `atomicAdd`/`atomicMin`, then the finished accumulator is copied
back into the snapshot and drawn as a full-screen square.

## Build and run

```powershell
jaic -import_dir modules examples/fluid-atomics/main.jai -exe .build/fluid_atomics.exe
jaic -import_dir modules examples/fluid-atomics/smoke.jai -exe .build/fluid_atomics_smoke.exe
./.build/fluid_atomics.exe --frames 100
./.build/fluid_atomics_smoke.exe
```

- `--frames N` ends after `N` presented frames. Escape or window close exits.
- The sample scene starts automatically with size 32, viscosity 1000, one step per 25 ms and flat
  white display background. There is no control panel, painting, pause or reset.

## Source mapping

| Upstream | Jai |
| --- | --- |
| `index.ts` entry, animation loop and resize | `main.jai` (`main`, `run_window`) |
| `index.ts` grid state, seed, step and draw | `fluid_atomics.jai` (`Fluid`, `init_resources`, `fluid_seed_sample`, `fluid_record_frame`) |
| `index.ts` WGSL helpers, simulation and display stages | `shaders.jai` (`FLUID_COMPUTE_WGSL`, `FLUID_DISPLAY_WGSL`) |
| `createSampleScene` brush stamps | `fluid_seed_sample` (integer stamps applied in source order) |
| Scheduler (`msSinceLastTick`) | `Fluid_Scheduler` |

The four cell kinds keep the source values: `0` empty, `1` wall, `2` source, `3` drain. The sample
scene stamps the radius-4 circular wall at `(16,16)`, the single source at `(16,24)`, the bottom
wall at `y = 0` and the side walls at `x = 0`/`31` down to `y = 3`, producing 87 wall cells and one
source. Both water arrays start at zero; the first simulation step is pending before the first
presented frame. Startup uploads only the flag mask; both water arrays come from fresh
zero-initialized storage.

## Simulation and display

- Workgroups are `16×16×1`, dispatched over a guarded `2×2×1` grid. Out-of-range invocations return
  before touching memory. Grid Y increases upward, so down flow targets `y − 1`.
- `flags` and `currentWater` are read-only `array<u32, 1024>` bindings; `nextWater` is the
  compute-only `array<atomic<u32>, 1024>` accumulator. `SimParams` holds `width`, `height`,
  `viscosity` and a reserved word at bytes 0, 4, 8 and 12.
- The flow order, stability branches, saturation caps and source rate match the reference. The
  atomic form exposes `TypeGPU.atomicU32StorageBinding` plus `namedStorageEntry` on a
  `Scalar_Storage(u32)`.
- The display flips Y once, clamps the sampled cell to the last coordinate, and emits the
  reference's blend result over opaque white directly: gray walls, green sources, red drains, white
  dry cells and `(1 − w, 1 − w, 1, 1)` wet cells with
  `w = 1 / (1 + exp(-(min(level / 255, 1) - 0.2) × 10))`.
- A centered square viewport of side `min(width, height)` draws the grid; margins stay white. A
  size-only resize requests a redraw, which records no dispatch and no copy. A surface-format change
  replaces only the display pipeline and its draw state.

## Scheduling

`Fluid_Scheduler` starts with one pending tick. Elapsed time accumulates until 25 ms, which schedules
one step and retains the remainder; while a tick is pending, further elapsed time is retained but
not converted, so repeated skipped drawable acquisitions lose nothing. At most one interval is
converted per loop. A submitted simulation is acknowledged even if presentation then fails;
presented frames are counted separately. Suspension rebases the clock. Idle loops poll once and
wait toward the next deadline (1-4 ms bound), processing instance callbacks. A simulation frame
records one dispatch, one 4,096-byte buffer copy, one triangle draw and one queue submission.

## Verification

`smoke.jai` shares the production buffers, compute and display:

- the seed mask (87 walls, one source), the source position, zero water before the first tick and
  the post-startup contents: the source holds 20 in both arrays, and the next tick puts 20 below it
  while refilling the source; a full-array comparison against the CPU reference continues through
  tick 4;
- an integer CPU reference compared with the GPU over every cell after every step across eight
  fixtures: a solid blocker, a drain/non-wall boundary, low-mass sideways spread and up flow, the
  high-pressure branch, a saturated source cell, an asymmetric mixed grid and two closed wall rings
  that conserve their interior mass;
- snapshot equality after every tick, exact tick/copy byte counters and one submission per step;
  the live resource ledger stays constant across repeated frames;
- display probes for white margins, gray wall, green source, red drain, a saturated and a mid-level
  wet cell (against the CPU formula) and an empty white cell; a redraw advances no tick and copies
  nothing;
- scheduler sub-interval, exact-threshold, remainder, delayed-interval, skipped-presentation and
  repeated-skip retention cases;
- the atomic binding declaration, ordinary scalar declarations, a real `atomicAdd` readback,
  wrong-count rejection, a read/write alias rejected at dispatch, and malformed atomic descriptors
  (non-`u32`, read-only, fragment-visible, uniform kind) rejected at layout creation;
- negative and oversized grid dimensions and a negative viscosity rejected without changing the
  live ledger;
- an invalid format replacement keeps the previous display pipeline drawable, and a valid
  replacement publishes a new one;
- the WebGPU validation scope reports nothing and the leak report is zero.

## Differences from the browser example

- The control panel, pointer painting, brush pipeline, reset and pause are outside this port; the
  native example runs the fixed sample scene and scheduler.
- The reference renders premultiplied `(0, 0, w, w)` over white; this fixed display emits the
  equivalent opaque colour so no blend state is required.
- WGSL is inline in `shaders.jai` rather than generated by fluent TypeGPU stages.
