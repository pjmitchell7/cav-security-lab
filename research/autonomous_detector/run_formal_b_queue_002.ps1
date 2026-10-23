param([int]$ExpectedB42Pid = 25912)
$ErrorActionPreference = 'Stop'
$workspaceRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$autoRoot = Join-Path $workspaceRoot 'outputs/detector-engineering/autonomous'
$experiment = Join-Path $autoRoot 'experiments/002-change-and-conditional-evidence'
$queueRoot = Join-Path $experiment 'training-queue-v1'
$pythonPath = 'C:/Users/mitch/Documents/cav-security-lab/.venv-road-gpu/Scripts/python.exe'
$workerPath = Join-Path $PSScriptRoot 'train_002_runner_v2.py'
$releasePath = Join-Path $autoRoot 'FORMAL_TRAIN_SOURCE_RELEASE_002.json'
$manifestPath = Join-Path $experiment 'preparation/PREPARATION.json'
function Read-Json([string]$Path) { Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json }
function Hash([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Complete-Model([int]$Seed) {
    if ((Hash $releasePath) -ne $queueState.release_sha256 -or
        (Hash $workerPath) -ne $queueState.worker_sha256) { throw 'Pinned queue source/release changed' }
    $folder = Join-Path $experiment "models/B/seed-$Seed"
    $status = Read-Json (Join-Path $folder 'status.json')
    $config = Read-Json (Join-Path $folder 'config.json')
    if ($status.status -ne 'complete' -or $status.epoch -ne 20 -or $status.formal_model -ne $true -or
        $status.channel -ne 'B' -or $status.seed -ne $Seed -or
        $config.channel -ne 'B' -or $config.seed -ne $Seed -or $config.epochs -ne 20 -or
        $config.release_sha256 -ne $queueState.release_sha256 -or
        $status.config_sha256 -ne (Hash (Join-Path $folder 'config.json')) -or
        $status.checkpoint_sha256 -ne (Hash (Join-Path $folder 'model.pt')) -or
        $status.cache_manifest_sha256 -ne (Hash $manifestPath) -or
        (Test-Path -LiteralPath (Join-Path $folder 'FAILURE.json'))) { throw "Incomplete or mismatched model B/$Seed" }
    return @{ seed=$Seed; status='complete'; model_sha256=$status.checkpoint_sha256 }
}
function Save-State {
    $temporary = Join-Path $queueRoot "STATE.tmp-$PID.json"
    $queueState.updated_utc = [DateTime]::UtcNow.ToString('o')
    $queueState | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $temporary
    Move-Item -LiteralPath $temporary -Destination (Join-Path $queueRoot 'STATE.json') -Force
}
# Claim is create-new and never deleted. This parent does no numerical work.
# The accepted child exclusively owns the shared numerical lease for every run.
if (Test-Path -LiteralPath $queueRoot) { throw 'Queue output already exists; preserve and reconcile it' }
$release = Read-Json $releasePath
if ($release.passed -ne $true -or $release.approved_phases -notcontains 'train' -or
    $release.source_hashes.$workerPath -ne (Hash $workerPath)) { throw 'Accepted worker release differs' }
$b42Status = Read-Json (Join-Path $experiment 'models/B/seed-42/status.json')
if ($b42Status.pid -ne $ExpectedB42Pid) { throw 'Expected B42 identity differs' }
if ($b42Status.status -ne 'complete') {
    $owner = (Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json')).owned_numerical_job
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$ExpectedB42Pid"
    if ($owner.pid -ne $ExpectedB42Pid -or $owner.kind -ne '002-train-B-42' -or
        -not $process -or -not $process.CommandLine.Contains('train_002_runner_v2.py')) { throw 'B42 is not the expected live worker' }
}
$claimPath = Join-Path $experiment 'training-queue-v1.claim'
$claim = [IO.File]::Open($claimPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
try {
    $claimBytes = [Text.Encoding]::UTF8.GetBytes("ParentPID=$PID; ExpectedB42=$ExpectedB42Pid")
    $claim.Write($claimBytes,0,$claimBytes.Length)
} finally { $claim.Dispose() }
New-Item -ItemType Directory -Path $queueRoot | Out-Null
$queueState = [ordered]@{ schema='accepted-formal-training-serial-queue-002-v1'; parent_pid=$PID;
    parent_started_utc=[DateTime]::UtcNow.ToString('o'); script_sha256=(Hash $PSCommandPath);
    worker_sha256=(Hash $workerPath); release_sha256=(Hash $releasePath);
    status='waiting-for-B42'; completed=@(); next_seed=43; updated_utc=''; goal_complete=$false }
Save-State
try {
    if ($b42Status.status -ne 'complete') {
        try { Wait-Process -Id $ExpectedB42Pid -Timeout 7260 -ErrorAction Stop }
        catch { if (Get-Process -Id $ExpectedB42Pid -ErrorAction SilentlyContinue) { throw } }
    }
    $queueState.completed += Complete-Model 42
    foreach ($seed in @(43,44)) {
        $queueState.next_seed=$seed; $queueState.status='preflight'; Save-State
        $owner = (Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json')).owned_numerical_job
        if ($null -ne $owner -or (Test-Path -LiteralPath (Join-Path $autoRoot 'COORDINATOR.lock'))) { throw 'Numerical owner is not free' }
        if ((Hash $releasePath) -ne $queueState.release_sha256 -or
            (Hash $workerPath) -ne $queueState.worker_sha256) { throw 'Pinned queue source/release changed' }
        $out = Join-Path $experiment "models/B/seed-$seed"
        if (Test-Path -LiteralPath $out) { throw "Existing B/$seed output requires explicit reconciliation; no automatic retry" }
        $queueState.status='running'; Save-State
        $arguments = @($workerPath,'--cache',$manifestPath,'--out',$out,'--review',$releasePath,'--channel','B','--seed',"$seed")
        & $pythonPath @arguments *> (Join-Path $queueRoot "B-$seed.log")
        if ($LASTEXITCODE -ne 0) { throw "B/$seed worker failed with exit $LASTEXITCODE; preserve checkpoint and reconcile" }
        $queueState.completed += Complete-Model $seed
        Save-State
    }
    $queueState.status='complete'; $queueState.next_seed=$null; Save-State
} catch {
    $queueState.status='failed-preserved'; $queueState['failure']=$_.ToString(); Save-State
    throw
}
