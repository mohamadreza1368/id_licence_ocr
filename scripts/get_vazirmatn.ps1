# دانلود فونت وزیرمتن (woff2) برای داشبورد — چند آینه را به‌ترتیب امتحان می‌کند.
# استفاده:  powershell -ExecutionPolicy Bypass -File scripts\get_vazirmatn.ps1
#
# اگر هیچ آینه‌ای از اینجا در دسترس نبود، فایل‌ها را با مرورگر دانلود و
# در src\static\fonts\ بگذارید (نام‌ها باید همان Vazirmatn-<Weight>.woff2 بماند).

$ErrorActionPreference = "Stop"
$dest = Join-Path $PSScriptRoot "..\src\static\fonts"
$dest = [System.IO.Path]::GetFullPath($dest)
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$weights = @("Regular", "Medium", "SemiBold")

# آینه‌ها به ترتیب اولویت (خودتان می‌توانید اضافه کنید)
$mirrors = @(
    "https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/fonts/webfonts",
    "https://raw.githubusercontent.com/rastikerdar/vazirmatn/master/fonts/webfonts",
    "https://fastly.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/fonts/webfonts",
    "https://gitee.com/mirrors_vazirmatn/vazirmatn/raw/master/fonts/webfonts"
)

function Test-FontFile($path) {
    return (Test-Path $path) -and ((Get-Item $path).Length -gt 20000)
}

$allOk = $true
foreach ($weight in $weights) {
    $name = "Vazirmatn-$weight.woff2"
    $target = Join-Path $dest $name
    if (Test-FontFile $target) {
        Write-Host "[skip] $name قبلاً موجود است"
        continue
    }
    $downloaded = $false
    foreach ($mirror in $mirrors) {
        $url = "$mirror/$name"
        Write-Host "[try ] $url"
        try {
            Invoke-WebRequest -Uri $url -OutFile $target -TimeoutSec 30 -UseBasicParsing
            if (Test-FontFile $target) {
                $size = (Get-Item $target).Length
                Write-Host "[ ok ] $name ($size bytes)"
                $downloaded = $true
                break
            }
        } catch {
            Write-Host "[fail] $($_.Exception.Message)"
        }
        Remove-Item $target -ErrorAction SilentlyContinue
    }
    if (-not $downloaded) {
        $allOk = $false
        Write-Host "[!!!!] $name دانلود نشد. با مرورگر از یکی از این منابع بگیرید:"
        Write-Host "       https://github.com/rastikerdar/vazirmatn/tree/master/fonts/webfonts"
        Write-Host "       https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/fonts/webfonts/"
    }
}

if ($allOk) {
    Write-Host "`nهمه‌ی فونت‌ها آماده‌اند. داشبورد را ری‌استارت کنید."
} else {
    Write-Host "`nبرخی فونت‌ها موجود نیستند؛ داشبورد با Tahoma کار می‌کند."
    exit 1
}