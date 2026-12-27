# Installs a tagged, tested version into C:\autotrader\releases\<tag> and points C:\autotrader\current at it.
# Never run on a weekday before the morning job; finish with one dry run.
param([Parameter(Mandatory=$true)][string]$Tag)

$ErrorActionPreference = "Stop"
$repo = "C:\autotrader\repo"            # a clone of this repository
$dest = "C:\autotrader\releases\$Tag"
git -C $repo fetch --tags
if (Test-Path $dest) { throw "release $Tag already exists" }
git -C $repo worktree add $dest $Tag
Set-Location $dest
python -m venv .venv
.\.venv\Scripts\python -m pip install -q -r requirements.lock      # the exact versions that were tested
if ($LASTEXITCODE -ne 0) { throw "installing the locked packages failed; release not switched" }
.\.venv\Scripts\python -m pip install -q --no-deps -e .
if ($LASTEXITCODE -ne 0) { throw "installing the project failed; release not switched" }
.\.venv\Scripts\pytest -q
if ($LASTEXITCODE -ne 0) { throw "tests failed; release not switched" }
$Tag | Out-File RELEASE.txt
if (Test-Path C:\autotrader\current) { cmd /c rmdir C:\autotrader\current }
cmd /c mklink /J C:\autotrader\current $dest | Out-Null
& .\.venv\Scripts\autotrader.exe live send        # dry run: nothing is sent
Write-Host "C:\autotrader\current -> $dest"
