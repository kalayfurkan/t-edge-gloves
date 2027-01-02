# Idle sensor transport test. PROBE uses a temporary scale and never writes calibration.
param([string]$Port="COM6")
$ErrorActionPreference="Stop"
Set-Location (Join-Path $PSScriptRoot "../..")
$sp=[System.IO.Ports.SerialPort]::new($Port,115200)
$sp.DtrEnable=$true
$sp.ReadTimeout=1000
$sp.ReadBufferSize=65536
$lines=[Collections.Generic.List[string]]::new()
$armed=$false
try {
    $sp.Open()
    Start-Sleep -Milliseconds 300
    $sp.DiscardInBuffer()
    $sp.WriteLine("PROBE")
    $end=[DateTime]::UtcNow.AddSeconds(10)
    $count=0
    while([DateTime]::UtcNow -lt $end){
        $line=$sp.ReadLine().Trim()
        if($line.StartsWith("E,STATE,CAPTURING,")){ $armed=$true }
        if($line.StartsWith("D,") -and $armed){
            $lines.Add($line)
            if(++$count -eq 180){$sp.WriteLine("STOP")}
        } elseif($line.StartsWith("E,")){
            Write-Host $line
            if($line.StartsWith("E,ERROR")){throw $line}
            if($line.StartsWith("E,RESULT")){
                $lines.Add($line)
                $lines | Set-Content "build/phase4/probe.txt" -Encoding ASCII
                return
            }
        }
    }
    throw "No result"
} finally { $sp.Dispose() }
