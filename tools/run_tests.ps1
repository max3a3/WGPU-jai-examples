# Builds and runs every TypeGPU gate.
#
#   powershell -File tools/run_tests.ps1
#   powershell -File tools/run_tests.ps1 -Windowed
#   powershell -File tools/run_tests.ps1 -Release
#
# -Windowed also runs each windowed example for 30 frames (needs a display).
# -Release also builds and runs the -o release smoke executables.

param(
    [switch]$Windowed,
    [switch]$Release
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $failed = @()

    function Invoke-Step {
        param(
            [string]$Name,
            [scriptblock]$Command,
            [int[]]$AllowedExitCodes = @(0)
        )

        Write-Output "== $Name"

        $global:LASTEXITCODE = 0
        & $Command

        if ($AllowedExitCodes -notcontains $LASTEXITCODE) {
            $script:failed += "$Name (exit $LASTEXITCODE)"
        }
    }

    $entries = @(
        'examples/triangle/main.jai',
        'examples/triangle/smoke.jai',
        'examples/confetti/main.jai',
        'examples/confetti/smoke.jai',
        'examples/cubes/main.jai',
        'examples/cubes/smoke.jai',
        'examples/phong-reflection/main.jai',
        'examples/phong-reflection/smoke.jai',
        'examples/point-light/main.jai',
        'examples/point-light/smoke.jai',
        'examples/blur-pass/main.jai',
        'examples/blur-pass/smoke.jai',
        'examples/compute-pipeline/main.jai',
        'examples/compute-pipeline/smoke.jai',
        'examples/game-of-life/main.jai',
        'examples/game-of-life/smoke.jai',
        'examples/metals/main.jai',
        'examples/metals/smoke.jai',
        'examples/ogpu-scenegraph/main.jai',
        'examples/ogpu-scenegraph/smoke.jai',
        'examples/ogpu-instance/main.jai',
        'examples/ogpu-instance/smoke.jai',
        'examples/ogpu-skinning/main.jai',
        'examples/ogpu-skinning/smoke.jai',
        'examples/render-bundle/main.jai',
        'examples/render-bundle/smoke.jai',
        'examples/ogpu-raycasting/main.jai',
        'examples/ogpu-raycasting/smoke.jai',
        'examples/picking-cabinet/main.jai',
        'examples/picking-cabinet/smoke.jai',
        'examples/stencil/main.jai',
        'examples/stencil/smoke.jai',
        'examples/3d-fish/main.jai',
        'examples/3d-fish/smoke.jai',
        'examples/cubemap-reflection/main.jai',
        'examples/cubemap-reflection/smoke.jai',
        'examples/fluid-atomics/main.jai',
        'examples/fluid-atomics/smoke.jai',
        'examples/ogpu-transparency/main.jai',
        'examples/ogpu-transparency/smoke.jai',
        'examples/ogpu-culling/main.jai',
        'examples/ogpu-culling/smoke.jai'
    )

    foreach ($entry in $entries) {
        Invoke-Step "check $entry" { jaic -check -import_dir modules $entry }
        Invoke-Step "check -no_dce $entry" { jaic -check -no_dce -import_dir modules $entry }
    }

    Invoke-Step 'stage example assets' {
        New-Item -ItemType Directory -Force -Path '.build' | Out-Null
        Copy-Item -LiteralPath 'examples/assets' -Destination '.build' -Recurse -Force
    }

    Invoke-Step 'module layout' { powershell -NoProfile -File tools/check_module_layout.ps1 }
    # Concurrent native device tests intermittently abort in queue readback on this adapter.
    Invoke-Step 'jacket tests' { jacket test --no-doc -j 1 -- -import_dir modules }

    $smokes = @(
        @{ name = 'triangle'; source = 'examples/triangle/smoke.jai'; exe = '.build/triangle_smoke.exe' },
        @{ name = 'confetti'; source = 'examples/confetti/smoke.jai'; exe = '.build/confetti_smoke.exe' },
        @{ name = 'cubes';    source = 'examples/cubes/smoke.jai';    exe = '.build/cubes_smoke.exe' },
        @{ name = 'phong';    source = 'examples/phong-reflection/smoke.jai'; exe = '.build/phong_smoke.exe' },
        @{ name = 'point-light'; source = 'examples/point-light/smoke.jai'; exe = '.build/point_light_smoke.exe' },
        @{ name = 'blur-pass'; source = 'examples/blur-pass/smoke.jai'; exe = '.build/blur_pass_smoke.exe' },
        @{ name = 'compute-pipeline'; source = 'examples/compute-pipeline/smoke.jai'; exe = '.build/compute_pipeline_smoke.exe' },
        @{ name = 'game-of-life'; source = 'examples/game-of-life/smoke.jai'; exe = '.build/game_of_life_smoke.exe' },
        @{ name = 'metals'; source = 'examples/metals/smoke.jai'; exe = '.build/metals_smoke.exe' },
        @{ name = 'ogpu-scenegraph'; source = 'examples/ogpu-scenegraph/smoke.jai'; exe = '.build/ogpu_scenegraph_smoke.exe' },
        @{ name = 'ogpu-instance'; source = 'examples/ogpu-instance/smoke.jai'; exe = '.build/ogpu_instance_smoke.exe' },
        @{ name = 'ogpu-skinning'; source = 'examples/ogpu-skinning/smoke.jai'; exe = '.build/ogpu_skinning_smoke.exe' },
        @{ name = 'render-bundle'; source = 'examples/render-bundle/smoke.jai'; exe = '.build/render_bundle_smoke.exe' },
        @{ name = 'ogpu-raycasting'; source = 'examples/ogpu-raycasting/smoke.jai'; exe = '.build/ogpu_raycasting_smoke.exe' },
        @{ name = 'picking-cabinet'; source = 'examples/picking-cabinet/smoke.jai'; exe = '.build/picking_cabinet_smoke.exe' },
        @{ name = 'stencil'; source = 'examples/stencil/smoke.jai'; exe = '.build/stencil_smoke.exe' },
        @{ name = '3d-fish'; source = 'examples/3d-fish/smoke.jai'; exe = '.build/3d_fish_smoke.exe' },
        @{ name = 'cubemap-reflection'; source = 'examples/cubemap-reflection/smoke.jai'; exe = '.build/cubemap_reflection_smoke.exe' },
        @{ name = 'fluid-atomics'; source = 'examples/fluid-atomics/smoke.jai'; exe = '.build/fluid_atomics_smoke.exe' },
        @{ name = 'ogpu-transparency'; source = 'examples/ogpu-transparency/smoke.jai'; exe = '.build/ogpu_transparency_smoke.exe' },
        @{ name = 'ogpu-culling'; source = 'examples/ogpu-culling/smoke.jai'; exe = '.build/ogpu_culling_smoke.exe' }
    )

    foreach ($smoke in $smokes) {
        Invoke-Step "build $($smoke.name) smoke" { jaic -import_dir modules $smoke.source -exe $smoke.exe }
        Invoke-Step "run $($smoke.name) smoke" { & $smoke.exe }
    }

    foreach ($assetSmokeName in @('ogpu_scenegraph', 'ogpu_instance', 'ogpu_skinning', 'ogpu_raycasting', 'metals', 'picking_cabinet', '3d_fish', 'cubemap_reflection', 'ogpu_transparency', 'ogpu_culling')) {
        Invoke-Step "run $assetSmokeName smoke from another working directory" {
            New-Item -ItemType Directory -Force -Path '.build/tmp' | Out-Null
            $previous = Get-Location
            try {
                Set-Location '.build/tmp'
                & (Join-Path $repoRoot ".build/${assetSmokeName}_smoke.exe")
            }
            finally {
                Set-Location $previous
            }
        }
    }

    Invoke-Step 'build compute-pipeline CLI' {
        jaic -import_dir modules examples/compute-pipeline/main.jai -exe .build/compute_pipeline.exe
    }
    Invoke-Step 'run compute-pipeline CLI default' { & .build/compute_pipeline.exe }
    Invoke-Step 'run compute-pipeline CLI periodic verification' {
        & .build/compute_pipeline.exe --runs 5 --verify-every 2
    }
    Invoke-Step 'run compute-pipeline CLI increment cadence' {
        & .build/compute_pipeline.exe --runs 3 --verify-every 5 --increment-only
    }
    Invoke-Step -Name 'reject zero compute verification cadence' -Command {
        & .build/compute_pipeline.exe --verify-every 0
    } -AllowedExitCodes 2
    Invoke-Step -Name 'reject malformed compute verification cadence' -Command {
        & .build/compute_pipeline.exe --verify-every nope
    } -AllowedExitCodes 2

    if ($Release) {
        foreach ($smoke in $smokes) {
            $releaseExe = $smoke.exe -replace '\.exe$', '_release.exe'
            Invoke-Step "build $($smoke.name) release smoke" {
                jaic -o -import_dir modules $smoke.source -exe $releaseExe
            }
            Invoke-Step "run $($smoke.name) release smoke" { & $releaseExe }
        }
    }

    if ($Windowed) {
        $windows = @(
            @{ name = 'triangle'; source = 'examples/triangle/main.jai'; exe = '.build/triangle.exe' },
            @{ name = 'confetti'; source = 'examples/confetti/main.jai'; exe = '.build/confetti.exe' },
            @{ name = 'cubes';    source = 'examples/cubes/main.jai';    exe = '.build/cubes.exe' },
            @{ name = 'phong';    source = 'examples/phong-reflection/main.jai'; exe = '.build/phong.exe' },
            @{ name = 'point-light'; source = 'examples/point-light/main.jai'; exe = '.build/point_light.exe' },
            @{ name = 'blur-pass'; source = 'examples/blur-pass/main.jai'; exe = '.build/blur_pass.exe' },
            @{ name = 'game-of-life'; source = 'examples/game-of-life/main.jai'; exe = '.build/game_of_life.exe' },
            @{ name = 'metals'; source = 'examples/metals/main.jai'; exe = '.build/metals.exe' },
            @{ name = 'ogpu-scenegraph'; source = 'examples/ogpu-scenegraph/main.jai'; exe = '.build/ogpu_scenegraph.exe' },
            @{ name = 'ogpu-instance'; source = 'examples/ogpu-instance/main.jai'; exe = '.build/ogpu_instance.exe' },
            @{ name = 'ogpu-skinning'; source = 'examples/ogpu-skinning/main.jai'; exe = '.build/ogpu_skinning.exe' },
            @{ name = 'render-bundle'; source = 'examples/render-bundle/main.jai'; exe = '.build/render_bundle.exe' },
            @{ name = 'ogpu-raycasting'; source = 'examples/ogpu-raycasting/main.jai'; exe = '.build/ogpu_raycasting.exe' },
            @{ name = 'picking-cabinet'; source = 'examples/picking-cabinet/main.jai'; exe = '.build/picking_cabinet.exe' },
            @{ name = 'stencil'; source = 'examples/stencil/main.jai'; exe = '.build/stencil.exe' },
            @{ name = '3d-fish'; source = 'examples/3d-fish/main.jai'; exe = '.build/3d_fish.exe' },
            @{ name = 'cubemap-reflection'; source = 'examples/cubemap-reflection/main.jai'; exe = '.build/cubemap_reflection.exe' },
            @{ name = 'fluid-atomics'; source = 'examples/fluid-atomics/main.jai'; exe = '.build/fluid_atomics.exe' },
            @{ name = 'ogpu-transparency'; source = 'examples/ogpu-transparency/main.jai'; exe = '.build/ogpu_transparency.exe' },
            @{ name = 'ogpu-culling'; source = 'examples/ogpu-culling/main.jai'; exe = '.build/ogpu_culling.exe' }
        )

        foreach ($window in $windows) {
            Invoke-Step "build $($window.name)" { jaic -import_dir modules $window.source -exe $window.exe }
            Invoke-Step "run $($window.name)" { & $window.exe --frames 30 }
        }
    }

    if ($failed.Count -gt 0) {
        Write-Output ''
        Write-Output 'FAILED:'
        foreach ($step in $failed) {
            Write-Output "  $step"
        }
        exit 1
    }

    Write-Output ''
    Write-Output 'All gates passed.'
}
finally {
    Pop-Location
}
