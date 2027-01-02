param([ValidateSet("compile","upload","bench")][string]$Action="compile", [string]$Port="COM6")
$ErrorActionPreference="Stop"
Set-Location (Join-Path $PSScriptRoot "../..")
$build=Join-Path $PWD "build/phase4/board"
$sketch=Join-Path $PWD "firmware/GloveRecognition"
$fqbn="esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=8M,PSRAM=disabled"
$cli="$env:USERPROFILE\AppData\Local\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
if (!(Test-Path $cli)) { $cli=(Get-Command arduino-cli).Source }
$cfg=@()
if(Test-Path "$env:USERPROFILE\.arduinoIDE\arduino-cli.yaml"){ $cfg=@("--config-file","$env:USERPROFILE\.arduinoIDE\arduino-cli.yaml") }
if($Action -eq "bench"){ & "$PSScriptRoot\bench.ps1" -Port $Port; exit }
if($Action -eq "compile"){
    & $cli @cfg compile --fqbn $fqbn --libraries "$env:USERPROFILE\Documents\Arduino\libraries" --build-path $build --build-property "upload.maximum_size=3145728" --build-property "compiler.cpp.extra_flags=-ffp-contract=off" $sketch
    if($LASTEXITCODE){throw "Compile failed"}
}
$pt=[IO.File]::ReadAllBytes("$build\GloveRecognition.ino.partitions.bin")
if([Text.Encoding]::ASCII.GetString($pt,76,4) -ne "app0" -or [BitConverter]::ToUInt32($pt,68) -ne 65536 -or [BitConverter]::ToUInt32($pt,72) -ne 3145728){throw "Unexpected app0"}
if((Get-Item "$build\GloveRecognition.ino.bin").Length -gt 3145728){throw "App too large"}
Write-Host "Verified app0 at 0x10000, 3 MiB"
if($Action -eq "upload"){
    foreach($file in (Get-ChildItem $sketch -File | Where-Object { $_.Extension -in ".h",".ino" })){
        $compiled=Join-Path "$build\sketch" $file.Name
        if($file.Extension -eq ".ino"){ $compiled+=".cpp.merged" }
        $copy=[IO.File]::ReadAllText($compiled) -creplace '^#line 1 [^\n]*\n',''
        if([IO.File]::ReadAllText($file.FullName).TrimEnd() -cne $copy.TrimEnd()){throw "Recompile after changing $file"}
    }
    if((Get-FileHash "$build\partitions.csv").Hash -ne (Get-FileHash "$sketch\partitions.csv").Hash){throw "Stale partition CSV"}
    if((Get-Item "$sketch\GloveRecognition.ino").LastWriteTime -gt (Get-Item "$build\GloveRecognition.ino.bin").LastWriteTime){throw "Stale sketch"}
    & "$PWD\build\phase4\parity.exe"
    if($LASTEXITCODE){throw "Host parity failed"}
    & $cli @cfg upload --fqbn $fqbn --input-dir $build -p $Port $sketch
    if($LASTEXITCODE){throw "Upload failed"}
}
