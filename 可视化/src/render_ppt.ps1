param(
    [string]$PptxPath = "C:\Users\lidi1\Desktop\计算机视觉\大作业\汇报PPT_v1_预处理样板.pptx",
    [string]$OutDir = "C:\Users\lidi1\Desktop\计算机视觉\大作业\project\ppt_preview"
)
if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$app = $null
foreach ($progId in @("PowerPoint.Application", "KWPP.Application")) {
    try {
        $app = New-Object -ComObject $progId
        Write-Host "Using COM: $progId"
        break
    } catch {
        Write-Host "Failed COM $progId : $($_.Exception.Message)"
    }
}
if (-not $app) { throw "No PowerPoint/WPS COM available" }

try {
    $pres = $app.Presentations.Open($PptxPath, $true, $false, $false)
    $count = $pres.Slides.Count
    Write-Host "Exporting $count slides to $OutDir ..."
    for ($i = 1; $i -le $count; $i++) {
        $outPng = Join-Path $OutDir ("slide_{0:D2}.png" -f $i)
        $pres.Slides.Item($i).Export($outPng, "PNG", 1920, 1080)
    }
    $pres.Close()
    Write-Host "Exported $count slides successfully."
} finally {
    try {
        if ($app.Presentations.Count -eq 0) { $app.Quit() }
    } catch {}
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($app) | Out-Null
}
