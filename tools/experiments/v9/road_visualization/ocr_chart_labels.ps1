# Read text positions from downloaded charts using the Windows offline OCR engine.
param([string]$Root, [string]$Output)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1
} | Select-Object -First 1
function Await($Operation, $ResultType) {
    $task = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.GetAwaiter().GetResult()
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US'))
if ($null -eq $engine) { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if ($null -eq $engine) { throw 'The Windows OCR engine is unavailable.' }
$rootPath = (Resolve-Path -LiteralPath $Root).Path
$records = @()
$files = @(Get-ChildItem -LiteralPath $rootPath -Filter '*.png' -File -Recurse | Where-Object { $_.FullName -notmatch '\\chinese\\' })
foreach ($file in $files) {
    $storage = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($file.FullName)) ([Windows.Storage.StorageFile])
    $stream = Await ($storage.OpenReadAsync()) ([Windows.Storage.Streams.IRandomAccessStreamWithContentType])
    try {
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        foreach ($rotation in @(0, 90)) {
            $scale = [Math]::Min(1.0, 2500.0 / [Math]::Max($decoder.PixelWidth, $decoder.PixelHeight))
            $transform = [Windows.Graphics.Imaging.BitmapTransform]::new()
            $transform.ScaledWidth = [uint32]($decoder.PixelWidth * $scale)
            $transform.ScaledHeight = [uint32]($decoder.PixelHeight * $scale)
            if ($rotation -eq 90) { $transform.Rotation = [Windows.Graphics.Imaging.BitmapRotation]::Clockwise90Degrees }
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync(
                [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
                [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied,
                $transform,
                [Windows.Graphics.Imaging.ExifOrientationMode]::IgnoreExifOrientation,
                [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage)) ([Windows.Graphics.Imaging.SoftwareBitmap])
            try {
                $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                foreach ($line in $result.Lines) {
                    if ($line.Text -notmatch '[A-Za-z]') { continue }
                    $left = [double]::PositiveInfinity; $top = [double]::PositiveInfinity
                    $right = 0.; $bottom = 0.
                    foreach ($word in $line.Words) {
                        $b = $word.BoundingRect
                        $left = [Math]::Min($left, $b.X); $top = [Math]::Min($top, $b.Y)
                        $right = [Math]::Max($right, $b.X + $b.Width); $bottom = [Math]::Max($bottom, $b.Y + $b.Height)
                    }
                    if ($rotation -eq 0) {
                        $x = $left / $scale; $y = $top / $scale
                        $w = ($right - $left) / $scale; $h = ($bottom - $top) / $scale
                    } else {
                        $x = $top / $scale; $y = $decoder.PixelHeight - $right / $scale
                        $w = ($bottom - $top) / $scale; $h = ($right - $left) / $scale
                    }
                    $records += [PSCustomObject]@{ path=$file.FullName; text=$line.Text; x=$x; y=$y; width=$w; height=$h; rotation=$rotation }
                }
            } finally { $bitmap.Dispose() }
        }
        # Five-panel charts need full-resolution tiles to read their small legends.
        if ($decoder.PixelWidth -gt 2600) {
            $tileWidth = [uint32]($decoder.PixelWidth / 5)
            for ($tile = 0; $tile -lt 5; $tile++) {
                $transform = [Windows.Graphics.Imaging.BitmapTransform]::new()
                $bounds = [Windows.Graphics.Imaging.BitmapBounds]::new()
                $bounds.X = [uint32]($tile * $tileWidth); $bounds.Y = 0
                $bounds.Width = $tileWidth; $bounds.Height = $decoder.PixelHeight
                $transform.Bounds = $bounds
                $bitmap = Await ($decoder.GetSoftwareBitmapAsync(
                    [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8,
                    [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied, $transform,
                    [Windows.Graphics.Imaging.ExifOrientationMode]::IgnoreExifOrientation,
                    [Windows.Graphics.Imaging.ColorManagementMode]::DoNotColorManage)) ([Windows.Graphics.Imaging.SoftwareBitmap])
                try {
                    $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                    foreach ($line in $result.Lines) {
                        if ($line.Text -notmatch '[A-Za-z]') { continue }
                        $left = [double]::PositiveInfinity; $top = [double]::PositiveInfinity
                        $right = 0.; $bottom = 0.
                        foreach ($word in $line.Words) {
                            $b = $word.BoundingRect
                            $left = [Math]::Min($left, $b.X); $top = [Math]::Min($top, $b.Y)
                            $right = [Math]::Max($right, $b.X + $b.Width); $bottom = [Math]::Max($bottom, $b.Y + $b.Height)
                        }
                        $records += [PSCustomObject]@{ path=$file.FullName; text=$line.Text; x=($left + $tile * $tileWidth); y=$top; width=($right - $left); height=($bottom - $top); rotation=0 }
                    }
                } finally { $bitmap.Dispose() }
            }
        }
    } finally { $stream.Dispose() }
    Write-Host ('Read chart labels: ' + $file.Name + ' (' + $file.Directory.Name + ')')
}
$records | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $Output -Encoding UTF8
