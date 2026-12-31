param([Parameter(Mandatory=$true)][string]$InputPath, [Parameter(Mandatory=$true)][string]$OutputDir)
$ErrorActionPreference = 'Stop'
$renderProcess = [System.Diagnostics.Process]::GetCurrentProcess()
$renderProcess.PriorityClass = 'BelowNormal'
$renderProcess.ProcessorAffinity = [IntPtr]3
Add-Type -AssemblyName System.Drawing
$projection = Get-Content -LiteralPath $InputPath -Raw | ConvertFrom-Json
$brushes = @{}
$font = [System.Drawing.Font]::new('Arial', 14)
$smallFont = [System.Drawing.Font]::new('Arial', 11)
$white = [System.Drawing.Brushes]::WhiteSmoke
try {
    foreach ($layout in @(@{Name='cpu-grid.png';Indices=@(0,1,2,3,4,5,6,7,8);Columns=3}, @{Name='cpu-130-comparison.png';Indices=@(6,8,9);Columns=3})) {
        $rows = [int][Math]::Ceiling($layout.Indices.Count / $layout.Columns)
        $bitmap = [System.Drawing.Bitmap]::new(($projection.panel_width * $layout.Columns), ($projection.panel_height * $rows + 90))
        $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
        try {
            $graphics.Clear([System.Drawing.Color]::FromArgb(18, 21, 27))
            $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
            $graphics.DrawString('CPU mesh projection | fixed-pose equilibria | not UE', $font, $white, 16, 8)
            for ($index = 0; $index -lt $layout.Indices.Count; $index++) {
                $panel = $projection.panels[$layout.Indices[$index]]
                $graphics.ResetTransform()
                $graphics.TranslateTransform(($index % $layout.Columns) * $projection.panel_width, ([int][Math]::Floor($index / $layout.Columns)) * $projection.panel_height + 40)
                $graphics.DrawString($panel.title, $font, $white, 12, 8)
                foreach ($polygon in $panel.polygons) {
                    $key = '{0},{1},{2}' -f $polygon[6],$polygon[7],$polygon[8]
                    if (-not $brushes.ContainsKey($key)) {
                        $brushes[$key] = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::FromArgb([int]$polygon[6],[int]$polygon[7],[int]$polygon[8]))
                    }
                    $points = [System.Drawing.PointF[]]@([System.Drawing.PointF]::new($polygon[0],$polygon[1]), [System.Drawing.PointF]::new($polygon[2],$polygon[3]), [System.Drawing.PointF]::new($polygon[4],$polygon[5]))
                    $graphics.FillPolygon($brushes[$key], $points)
                }
            }
            $graphics.ResetTransform()
            $graphics.DrawString('BodyParts3D (c) DBCLS, CC BY 4.0 | MyoArm bones | constant muscle colors; approximate occlusion', $smallFont, $white, 16, ($bitmap.Height - 30))
            $bitmap.Save((Join-Path $OutputDir $layout.Name), [System.Drawing.Imaging.ImageFormat]::Png)
        } finally { $graphics.Dispose(); $bitmap.Dispose() }
    }
} finally {
    foreach ($brush in $brushes.Values) { $brush.Dispose() }
    $font.Dispose()
    $smallFont.Dispose()
}
