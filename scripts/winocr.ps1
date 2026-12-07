param([string]$Language)

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$taskMethod = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq "AsTask" -and $_.IsGenericMethodDefinition -and
    $_.GetParameters().Length -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq "IAsyncOperation" + [char]96 + "1"
} | Select-Object -First 1

function Wait-OcrOperation($operation, [type]$resultType) {
    $task = $taskMethod.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.GetAwaiter().GetResult()
}

if ($Language) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($Language))
} else {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if (!$engine) { throw "No installed Windows OCR language matches the requested selection." }

while ($null -ne ($path = [Console]::ReadLine())) {
    if ($path.Length -eq 0) { break }
    $stream = $null
    $bitmap = $null
    try {
        $file = Wait-OcrOperation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Wait-OcrOperation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $timer = [System.Diagnostics.Stopwatch]::StartNew()
        $decoder = Wait-OcrOperation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Wait-OcrOperation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Wait-OcrOperation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $rows = @(
            foreach ($line in $result.Lines) {
                $x0 = [double]::PositiveInfinity
                $y0 = [double]::PositiveInfinity
                $x1 = 0
                $y1 = 0
                $words = @(
                    foreach ($word in $line.Words) {
                        $r = $word.BoundingRect
                        $left = [double]$r.X
                        $top = [double]$r.Y
                        $right = $left + $r.Width
                        $bottom = $top + $r.Height
                        $x0 = [Math]::Min($x0, $left)
                        $y0 = [Math]::Min($y0, $top)
                        $x1 = [Math]::Max($x1, $right)
                        $y1 = [Math]::Max($y1, $bottom)
                        @{text=$word.Text; bbox=@($left,$top,$right,$bottom)}
                    }
                )
                if ($words.Count) {
                    @{text=$line.Text; bbox=@($x0,$y0,$x1,$y1); words=$words}
                }
            }
        )
        $timer.Stop()
        $payload = @{lines=$rows;width=$bitmap.PixelWidth;height=$bitmap.PixelHeight;milliseconds=$timer.ElapsedMilliseconds;text_angle=$result.TextAngle}
    } catch {
        $payload = @{error=$_.Exception.Message}
    } finally {
        if ($bitmap) { $bitmap.Dispose() }
        if ($stream) { $stream.Dispose() }
    }
    [Console]::WriteLine(($payload | ConvertTo-Json -Depth 8 -Compress))
    [Console]::Out.Flush()
}
