param([string]$Port = "COM6")
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$log = Join-Path $here "flash_log.txt"
Set-Content -Path $log -Value "=== $(Get-Date -Format s)  port=$Port ===" -Encoding UTF8
function Log([string]$m) { Write-Host $m; Add-Content -Path $log -Value $m -Encoding UTF8 }

# Arduino IDE 2 icindeki arduino-cli
$cands = @(
  "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe",
  "$env:ProgramFiles\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
)
$cli = $cands | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $cli) { $c = Get-Command arduino-cli -ErrorAction SilentlyContinue; if ($c) { $cli = $c.Source } }
if (-not $cli) { Log "HATA: arduino-cli bulunamadi"; exit 1 }
Log "cli: $cli"

# Arduino IDE'nin kutuphane klasoru (Adafruit BNO055 burada). IDE kendi ayarini kullanir, cli bilmez.
$cfgArgs = @()
$ideCfg = Join-Path $env:USERPROFILE ".arduinoIDE\arduino-cli.yaml"
if (Test-Path $ideCfg) { $cfgArgs = @("--config-file", $ideCfg); Log "config: $ideCfg" }
$docs = [Environment]::GetFolderPath("MyDocuments")
$libCands = @(
  (Join-Path $docs "Arduino\libraries"),
  "$env:USERPROFILE\Documents\Arduino\libraries",
  "$env:USERPROFILE\OneDrive\Documents\Arduino\libraries",
  "$env:USERPROFILE\OneDrive\Belgeler\Arduino\libraries",
  "$env:USERPROFILE\Belgeler\Arduino\libraries"
)
$libDir = $libCands | Where-Object { Test-Path (Join-Path $_ "Adafruit_BNO055") } | Select-Object -First 1
if (-not $libDir) {
  Log "Adafruit_BNO055 bilinen yerlerde yok, araniyor..."
  $roots = @($docs, "$env:USERPROFILE\OneDrive", "$env:USERPROFILE\Documents") | Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique
  foreach ($r in $roots) {
    $h = Get-ChildItem -Path $r -Recurse -Depth 5 -Filter "Adafruit_BNO055.h" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($h) { $libDir = Split-Path (Split-Path $h.DirectoryName -Parent) -Parent; if ((Split-Path $h.DirectoryName -Leaf) -ne "src") { $libDir = Split-Path $h.DirectoryName -Parent }; break }
  }
}
$libArgs = @()
if ($libDir) { $libArgs = @("--libraries", $libDir); Log "libraries: $libDir" } else { Log "UYARI: Adafruit_BNO055 kutuphanesi bulunamadi" }

$fqbn = "esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=8M,PSRAM=disabled"
$sketch = Join-Path $here "GloveStream"

Log "--- derleme ($fqbn) ---"
& $cli @cfgArgs compile --fqbn $fqbn @libArgs "$sketch" 2>&1 | ForEach-Object { Log "$_" }
if ($LASTEXITCODE -ne 0) { Log "DERLEME HATASI"; exit 1 }

Log "--- yukleme ($Port) ---"
& $cli @cfgArgs upload -p $Port --fqbn $fqbn "$sketch" 2>&1 | ForEach-Object { Log "$_" }
if ($LASTEXITCODE -ne 0) { Log "YUKLEME HATASI: port mesgul olabilir (glove_recorder / flex_diag / hand_twin / Serial Monitor kapat)"; exit 1 }

Log "--- kart ciktisi (8 s) ---"
Start-Sleep -Seconds 3
try {
  $sp = New-Object System.IO.Ports.SerialPort $Port, 115200
  $sp.DtrEnable = $true; $sp.RtsEnable = $false; $sp.ReadTimeout = 500
  $sp.Open()
  Start-Sleep -Milliseconds 300
  $sp.Write("i")
  $t0 = Get-Date; $n = 0
  while (((Get-Date) - $t0).TotalSeconds -lt 8) {
    try { $line = $sp.ReadLine().Trim() } catch { continue }
    if ($line.StartsWith("D,")) { $n++; if ($n -le 30 -or ($n % 100) -eq 0) { Log $line } }
    elseif ($line.Length -gt 0) { Log $line }
  }
  $sp.Close()
  Log "D satiri sayisi (8 s): $n"
} catch { Log "Seri port okunamadi: $_" }
Log "BITTI"
