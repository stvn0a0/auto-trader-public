# Registers the two scheduled jobs on the always-on PC. Run once, in PowerShell, as yourself.
# The jobs run whether or not you are signed in, wake the PC, and use New York times converted to
# this PC's time zone (US zones change clocks on the same dates as New York, so the gap stays fixed).
# Windows asks for your password so the job can read the keys in Credential Manager while you are away.

$ErrorActionPreference = "Stop"
$ny = [System.TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
function LocalTimeFor([int]$h, [int]$m) {
  $nyTime = [DateTime]::SpecifyKind((Get-Date).Date.AddHours($h).AddMinutes($m), [DateTimeKind]::Unspecified)
  return [System.TimeZoneInfo]::ConvertTime($nyTime, $ny, [System.TimeZoneInfo]::Local)
}
$cred = Get-Credential -UserName $env:USERNAME -Message "Your Windows password, so the jobs can run while you are signed out"
$days = @("Monday","Tuesday","Wednesday","Thursday","Friday")
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
  -MultipleInstances IgnoreNew
foreach ($job in @(@{Name="AutoTrader Evening"; Arg="evening"; H=18; M=30},
                   @{Name="AutoTrader Morning"; Arg="morning"; H=10; M=0})) {
  $at = LocalTimeFor $job.H $job.M
  $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At $at
  # Plain local time. The command above also stores a time zone, and the job would then move by an hour in March.
  $trigger.StartBoundary = $at.ToString('s')
  $action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File C:\autotrader\current\scripts\windows\run_job.ps1 -Job $($job.Arg)"
  Register-ScheduledTask -TaskName $job.Name -Trigger $trigger -Action $action -Settings $settings `
    -User $cred.UserName -Password $cred.GetNetworkCredential().Password -RunLevel Limited -Force | Out-Null
  Write-Host "$($job.Name): weekdays at $($at.ToString('HH:mm')) local ($($job.H):$('{0:D2}' -f $job.M) New York)"
}
Write-Host "Also: Settings > System > Power > Sleep = Never, so the PC stays awake."
Write-Host "A start that runs late is still safe: the morning job refuses outside 9:45 to 30 minutes before the close."
