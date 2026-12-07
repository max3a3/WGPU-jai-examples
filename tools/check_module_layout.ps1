# Checks the module layout rules from AGENTS.md for every directory under modules/.
#
#   powershell -File tools/check_module_layout.ps1
#
# Fails when a module file exceeds 400 lines, when a module directory has no module.jai, or when a
# module.jai contains anything other than comments, blank lines, #import directives and #load
# directives.

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$modulesRoot = Join-Path $repoRoot 'modules'
$problems = @()

if (-not (Test-Path -LiteralPath $modulesRoot)) {
    Write-Output "FAIL: missing $modulesRoot"
    exit 1
}

Get-ChildItem -LiteralPath $modulesRoot -Directory | ForEach-Object {
    $moduleDir = $_.FullName
    $moduleName = $_.Name

    Get-ChildItem -LiteralPath $moduleDir -Filter '*.jai' -File | ForEach-Object {
        $lineCount = @(Get-Content -LiteralPath $_.FullName).Count

        if ($lineCount -gt 400) {
            $problems += "$moduleName/$($_.Name) has $lineCount lines (limit 400)"
        }
    }

    $moduleFile = Join-Path $moduleDir 'module.jai'

    if (-not (Test-Path -LiteralPath $moduleFile)) {
        $problems += "missing $moduleName/module.jai"
    } else {
        $allowed = '^\s*$|^\s*//|^#import\s+"[^"]+";\s*$|^#load\s+"[^"]+";\s*$'
        $lineNumber = 0

        Get-Content -LiteralPath $moduleFile | ForEach-Object {
            $lineNumber += 1

            if ($_ -notmatch $allowed) {
                $problems += "$moduleName/module.jai:$lineNumber must hold only comments, #import or #load: $_"
            }
        }
    }
}

if ($problems.Count -gt 0) {
    foreach ($problem in $problems) {
        Write-Output "FAIL: $problem"
    }
    exit 1
}

Write-Output 'Module layout OK'
