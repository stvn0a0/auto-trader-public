# Runs one scheduled job from the pinned release (C:\autotrader\current), never from a working copy.
#   evening: download prices and plan the next session, save news, rebuild the scoreboard, back up the records
#   morning: make up for a plan that is missing, send today's orders to the PRACTICE account, scoreboard, backup
param(
  [Parameter(Mandatory=$true)][ValidateSet("evening","morning")][string]$Job,
  # The scheduled tasks pass only -Job. The rest is here so that tests\test_run_job.py can run this script.
  [string]$Root = "C:\autotrader\current",
  [string]$Exe = "$Root\.venv\Scripts\autotrader.exe",
  [string]$LogDir = "C:\autotrader\logs",
  [string]$SiteDir = "C:\autotrader\site",   # outside the release folder, so the page survives a new release
  [int]$WaitSeconds = 300,
  [int]$LimitMinutes = 60                    # Windows ends the job after this long (register_tasks.ps1)
)

$ErrorActionPreference = "Stop"
$started = Get-Date
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$log = Join-Path $LogDir ("{0}-{1:yyyyMMdd-HHmmss}.log" -f $Job, $started)
Set-Location $Root
# Windows PowerShell can turn a program's harmless warning into a fatal error when output goes to a log.
# Each step's exit code decides instead (Run-Step below).
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false   # the programs write UTF-8
# Heartbeat addresses (one monitor per job) and the data folders are set as user environment variables:
#   AUTOTRADER_HEARTBEAT_URL_EVENING, AUTOTRADER_HEARTBEAT_URL_MORNING, AUTOTRADER_DATA, AUTOTRADER_RESULTS
$env:AUTOTRADER_SITE = $SiteDir
"code version: $(Get-Content (Join-Path $Root 'RELEASE.txt'))" | Out-File $log

# Runs one command of the program, with everything it prints in the log, and answers with its exit code:
# 0 done, 3 it decided against it and already told the monitor why, anything else is trouble nobody has heard of.
# Native programs do not stop PowerShell on failure, so whoever runs a step has to look at the answer.
function Run-Step([string]$command, [string[]]$more = @()) {
  $words = @($command -split " ") + $more
  "--- $(Get-Date -Format HH:mm:ss) $words" | Out-File $log -Append
  $global:LASTEXITCODE = $null   # a program that cannot start would leave the code of the step before it
  try { & $Exe $words *>> $log } catch { "$Exe did not start: $_" | Out-File $log -Append }
  $code = if ($null -eq $LASTEXITCODE) { 1 } else { $LASTEXITCODE }
  "--- exit code $code" | Out-File $log -Append
  return $code
}

# Tells a monitor about trouble that the program could not report itself.
function Send-Alert([string]$monitor, [string]$what) {
  Run-Step "live alert --job $monitor --reason" "$what failed; see the newest log in $LogDir" | Out-Null
}

# Fresh prices, then the plan: up to three tries, five minutes apart, since most trouble (Yahoo, the network) passes.
# A refusal stays quiet while another try follows. After the last one the EVENING monitor has to know, also when the
# morning job makes up for a missed evening: a refused plan has told it already (3), anything else is told here.
function Make-Plan {
  foreach ($try in 1..3) {
    $began = Get-Date
    $step = "data update"
    $code = Run-Step $step
    # Another try, as long as this one, has to be over by half of the time limit: sending can need 20 minutes after it.
    $took = ((Get-Date) - $began).TotalMinutes
    $next = ((Get-Date) - $started).TotalMinutes + $WaitSeconds / 60 + $took
    $last = ($try -eq 3) -or ($next -gt $LimitMinutes / 2)
    if ($code -eq 0) {
      $step = "live plan"
      if ($last) { $code = Run-Step $step } else { $code = Run-Step "$step --will-retry" }
    }
    if ($code -eq 0 -or $last) { break }
    Start-Sleep -Seconds $WaitSeconds
  }
  if ($code -notin @(0, 3)) { Send-Alert "evening" $step }
  return $code
}

$codes = @()   # what the steps ended with, in order
if ($Job -eq "evening") {
  $codes += Make-Plan
} else {
  if ((Run-Step "live plan-ready") -ne 0) { $codes += Make-Plan }
  $code = Run-Step "live send --send"   # always: without a plan it refuses, and tells the morning monitor so
  # Neither done nor refused: it crashed. Running it again is safe, because every order keeps its own id. It can take
  # 20 minutes, though, so there has to be half of the time limit left.
  if ($code -notin @(0, 3) -and ((Get-Date) - $started).TotalMinutes -lt $LimitMinutes / 2) {
    Start-Sleep -Seconds $WaitSeconds
    $code = Run-Step "live send --send"
  }
  if ($code -notin @(0, 3)) { Send-Alert "morning" "live send --send" }
  $codes += $code
}

# None of these needs a plan (news is saved for later research), and one that fails must not stop the next.
$steps = if ($Job -eq "evening") { "news log", "scoreboard build", "live backup" }
         else { "scoreboard build", "live backup" }
$failed = @()
foreach ($step in $steps) {
  $code = Run-Step $step
  $codes += $code
  if ($code -ne 0) { $failed += $step }
}
if ($failed.Count -gt 0) { Send-Alert $Job ($failed -join ", ") }

foreach ($code in $codes) { if ($code -ne 0) { exit $code } }   # the first failure is the job's own result
exit 0
