param([string]$Port="COM6")
$ErrorActionPreference="Stop"
$sp=[System.IO.Ports.SerialPort]::new($Port,115200)
$sp.DtrEnable=$true
$sp.ReadTimeout=600
$sp.ReadBufferSize=65536
$tests=@()
$lines=@()
$last=$null
$ready=$false
$count=$gaps=$maxInterval=$maxBusy=0
try {
    $sp.Open()
    Start-Sleep -Milliseconds 350
    $sp.DiscardInBuffer()
    $sp.Write("iSTATUS`n")
    $stop=[DateTime]::UtcNow.AddSeconds(25)
    $sent=0
    while([DateTime]::UtcNow -lt $stop){
        try { $line=$sp.ReadLine().Trim() } catch [TimeoutException] { continue }
        $v=$line.Split(',')
        if($v[0] -eq "D" -and $v.Count -eq 21 -and $ready){
            $now=[long]$v[2]
            if($null -ne $last){
                $gaps+=[int]$v[1]-$last-1
                $maxInterval=[math]::Max([long]$maxInterval,($now-$then))
            } else { $first=$now }
            $last=[int]$v[1]
            $then=$now
            $maxBusy=[math]::Max([int]$maxBusy,[int]$v[20])
            $count++
            if($count -ge 40 -and $sent -eq $tests.Count -and $sent -lt 25){
                $sp.Write("TEST`n")
                $sent++
            }
            if($tests.Count -eq 25 -and $count -ge 1000){break}
        } elseif($line -match '^(INFO,|CHIP,|E,)'){
            $lines+=$line
            if($line.StartsWith("E,STATE,IDLE,")){ $ready=$true }
            Write-Output $line
            if($line.StartsWith("E,TEST,")){$tests+=[int]$v[3]}
        }
    }
} finally { $sp.Dispose() }
if($tests.Count -ne 25 -or ($lines -match "FAIL") -or !($lines -match 'INFO,fw=7')){throw "Missing or failed self-test"}
$t=@($tests | Sort-Object)
$summary="frames=$count gaps=$gaps rate=$([math]::Round(1000*($count-1)/($then-$first),3)) maxIntervalMs=$maxInterval maxBusyUs=$maxBusy min=$($t[0]) median=$($t[12]) p95=$($t[23]) max=$($t[24])"
$summary
($lines + $summary) | Set-Content "build/phase4/bench.txt"
if($gaps){ throw "Missing USB frames" }
