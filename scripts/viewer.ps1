param(
    [ValidateSet('bones', 'muscles', 'activation', 'live', 'native', 'emil', 'emil-cache')]
    [string]$View = 'bones',
    [ValidateSet(15, 45, 90, 120)]
    [int]$Pose = 90,
    [ValidateRange(0, 120)]
    [int]$Seconds = 0,
    [switch]$InspectFlexion
)

$ErrorActionPreference = 'Stop'
if ($InspectFlexion -and $View -ne 'live') { throw '-InspectFlexion requires -View live.' }
$projectRoot = Split-Path -Parent $PSScriptRoot
$python3 = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python3)) {
    throw 'Run scripts/setup-windows.ps1 first.'
}
$viewName = if ($View -eq 'muscles') { 'Muscles' } else { 'Bones' }
$mapFile = Join-Path $projectRoot "integrations\unreal\MyoD1\Content\Generated\${viewName}_v1\L_${viewName}_$Pose.umap"
if ($View -eq 'activation') {
    $mapFile = Join-Path $projectRoot 'integrations\unreal\MyoD1\Content\Generated\FleshActivation_v1\L_Activation.umap'
}
if ($View -eq 'live') {
    $mapFile = Join-Path $projectRoot 'integrations\unreal\MyoD1\Content\Generated\LiveArm_v1\L_LiveArm.umap'
}
if ($View -eq 'native') {
    $mapFile = Join-Path $projectRoot 'integrations\unreal\MyoD1\Content\Generated\NativeBiceps_v2\L_NativeBiceps.umap'
}
if ($View -in @('emil', 'emil-cache')) {
    $mapFile = Join-Path $projectRoot 'integrations\unreal\MyoD1\Content\Generated\EmilArm_v1\L_EmilArm.umap'
    if ($View -eq 'emil-cache') {
        $mapFile = Join-Path $projectRoot 'integrations\unreal\MyoD1\Content\Generated\EmilArm_v1\L_EmilPlayback.umap'
        if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'data\epic\emil\cache-metadata.json'))) {
            throw 'Bake the native Emil tissue cache with --emil-step cache-bake first.'
        }
    }
}
if (-not (Test-Path -LiteralPath $mapFile)) {
    throw 'Prepare the local scene with the prepare-bones, prepare-activation or prepare-arm profiler stage first.'
}
if ($View -in @('emil', 'emil-cache')) {
    $emilArgs = @('--emil-live', '--emil-step', 'tour')
    if ($View -eq 'emil-cache') {
        $emilArgs = @('--emil-step', 'cache-play')
        Write-Host 'Emil arm: recorded MuJoCo exercise and native Chaos Flesh tissue cache.'
    } else {
        Write-Host 'Emil arm: native Chaos Flesh muscle/fat/skin; live local MuJoCo heuristic exercise.'
    }
    Write-Host '1: muscles + bones. 2: subcutaneous layer. 3: skin. Space: pause.'
    Write-Host 'Camera: hold RMB and drag; wheel or W/S: zoom; A/D: orbit; R: reset. Esc: close.'
    Write-Host 'Isometric fixture (90 deg), then free MuJoCo raise/lower (55-132 deg).'
    Write-Host 'All logical CPUs, normal priority, no FPS cap. F4: CPU/GPU frame timings.'
    if ($Seconds -eq 0) { Write-Host 'No time limit. Esc or the window close button exits.' }
    & $python3 (Join-Path $PSScriptRoot 'profile_unreal.py') --stage render-emil @emilArgs --cores all --normal-priority --visible --seconds $Seconds --fps 0 --width 1280 --height 720
    exit $LASTEXITCODE
}
Write-Host 'Camera: mouse to look; W/A/S/D to move; Q/E or Ctrl/Space down/up.'
if ($View -eq 'native') {
    Write-Host 'Native Chaos Flesh: one anatomical biceps head, moving bone attachments, recorded free MuJoCo heuristic motion.'
    Write-Host 'The measured cycle closes automatically. Esc: close.'
    Write-Host 'BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International.'
    & $python3 (Join-Path $PSScriptRoot 'profile_unreal.py') --stage render-native-muscle --native-rig --visible --seconds $Seconds --fps 30 --width 960 --height 540
    exit $LASTEXITCODE
}
Write-Host 'Home: reset view. Esc: close.'
if ($View -eq 'activation') {
    Write-Host 'Technical Flesh specimen, not the anatomical arm. Fixed endpoints; native 6-second activation/release cycle.'
} elseif ($View -eq 'live') {
    if ($InspectFlexion) {
        Write-Host 'Fixed-pose MyoArm inspection: externally held poses and initialized muscle equilibria.'
    } else {
        Write-Host 'Live MyoArm / MuJoCo heuristic: raise, lower, coactivation, release. No learned policy.'
    }
    Write-Host 'Experimental NumPy surface proxy, not native anatomical Chaos Flesh simulation.'
    Write-Host 'BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International.'
} else {
    Write-Host 'Blue ball at the hand: model payload.'
}
if ($View -eq 'muscles') {
    Write-Host 'BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International.'
    Write-Host 'Preliminary pose surfaces; active muscle deformation is not implemented yet.'
}
$renderArgs = @()
if ($View -eq 'live') {
    $renderArgs = @('--width', '960', '--height', '540')
    if ($InspectFlexion) {
        $renderArgs += '--inspect-flexion'
        Write-Host 'Fixed-pose inspection: initialized equilibria at 90/110/130 deg; flexor activation 0/0.5/1. Not a live movement.'
    }
}
& $python3 (Join-Path $PSScriptRoot 'profile_unreal.py') --stage viewer --visible --seconds $Seconds --fps 20 --pose $Pose --view $View @renderArgs
exit $LASTEXITCODE
