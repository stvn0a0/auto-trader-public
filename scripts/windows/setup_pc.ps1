# First-time setup on the always-on PC. Run it once, after release.ps1:
#   powershell -ExecutionPolicy Bypass -File C:\autotrader\current\scripts\windows\setup_pc.ps1
# It asks for the practice keys, the two healthchecks.io ping addresses and the Windows password.
# Nothing typed here is shown or logged. Every step can be repeated, so it is safe to run again.

$ErrorActionPreference = "Stop"
$root = "C:\autotrader\current"
$exe = Join-Path $root ".venv\Scripts\autotrader.exe"
if (-not (Test-Path $exe)) { throw "no release found at $root; run release.ps1 first" }

function Read-Hidden([string]$prompt) {
  $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR((Read-Host -AsSecureString $prompt))
  try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr).Trim() }
  finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}

Write-Host "`n1 of 4: the practice keys for the paper-run account"
& $exe live keys-stored --account paper-run
if ($LASTEXITCODE -ne 0) {
  Write-Host "In Alpaca, switch to the paper-run account and click Generate New Keys. Never use real-money keys."
  & $exe live store-keys --account paper-run
  if ($LASTEXITCODE -ne 0) { throw "the keys were not saved; run this script again" }
}

Write-Host "`n2 of 4: the two alert addresses (healthchecks.io, Ping URL column)"
foreach ($job in @("evening", "morning")) {
  $name = "AUTOTRADER_HEARTBEAT_URL_$($job.ToUpper())"
  if ([Environment]::GetEnvironmentVariable($name, "User")) { Write-Host "$job address: already set"; continue }
  $url = Read-Hidden "Paste the address for 'AutoTrader $job' (nothing will show)"
  if ($url -notmatch '^https://hc-ping\.com/[0-9a-fA-F-]{36}$') { throw "that isn't a healthchecks.io ping address; run this script again" }
  [Environment]::SetEnvironmentVariable($name, $url, "User")
  Write-Host "$job address: saved"
}
$evening = [Environment]::GetEnvironmentVariable("AUTOTRADER_HEARTBEAT_URL_EVENING", "User")
if ($evening -eq [Environment]::GetEnvironmentVariable("AUTOTRADER_HEARTBEAT_URL_MORNING", "User")) {
  [Environment]::SetEnvironmentVariable("AUTOTRADER_HEARTBEAT_URL_MORNING", $null, "User")
  throw "both alerts had the same address; run this script again and paste the morning one"
}

Write-Host "`n3 of 4: folders that survive an upgrade"
foreach ($f in @("data", "results")) { New-Item -ItemType Directory -Force -Path "C:\autotrader\$f" | Out-Null }
if (-not (Test-Path "C:\autotrader\results\pause_levels.json")) {
  Copy-Item -Recurse -Force "$root\results\*" "C:\autotrader\results"   # past results and the frozen pause level
}
[Environment]::SetEnvironmentVariable("AUTOTRADER_DATA", "C:\autotrader\data", "User")
[Environment]::SetEnvironmentVariable("AUTOTRADER_RESULTS", "C:\autotrader\results", "User")
Write-Host "prices and news: C:\autotrader\data, results: C:\autotrader\results"

Write-Host "`n4 of 4: the two scheduled jobs. Windows asks for your account password, not your PIN"
Write-Host "(for a Microsoft account, that is the Microsoft account's password)."
& "$root\scripts\windows\register_tasks.ps1"
Write-Host "`nSetup finished. The evening job makes the first plan; the morning job sends practice orders."
