param([switch]$FunctionsOnly)
$ErrorActionPreference = 'Stop'
$workspaceRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$autoRoot = Join-Path $workspaceRoot 'outputs/detector-engineering/autonomous'
$experiment = Join-Path $autoRoot 'experiments/002-change-and-conditional-evidence'
$queueRoot = Join-Path $experiment 'calibration-queue-v1'
$evaluation = Join-Path $experiment 'evaluation-chunked-v1'
$releasePath = Join-Path $autoRoot 'CHUNKED_EVALUATION_SOURCE_RELEASE_002.json'
$workerPath = Join-Path $PSScriptRoot 'evaluate_002_chunked_guarded.py'
$basePath = Join-Path $PSScriptRoot 'evaluate_002_chunked.py'
$wrapperTestPath = Join-Path $PSScriptRoot 'test_evaluate_002_chunked_guarded.py'
$wrapperReviewPath = Join-Path $autoRoot 'CHUNKED_GUARD_WRAPPER_SOURCE_ACCEPTANCE_002.json'
$testPath = Join-Path $PSScriptRoot 'test_evaluate_002_chunked.py'
$pythonPath = 'C:/Users/mitch/Documents/cav-security-lab/.venv-road-gpu/Scripts/python.exe'
$metadataPath = [IO.Path]::GetFullPath('C:/Users/mitch/Documents/cav-security-lab/data/processed/road-capture-v1/metadata.json')
$workerSha = 'f3f077b4314172088ecb55918e32f0e0c286f1666aea07b3b054e77dbbeb3ee7'
$testSha = 'a380565ca3ca09e02d1a355801a9e5083e34341c6209306273d81f67873d3967'
$metadataSha = '72dfcec9eccac4a98923acbbfe0329488bf16f3fdebeba0058adc36a064a0ffb'
$manifestPath = Join-Path $experiment 'preparation/PREPARATION.json'
$manifestSha = 'fdc12e9d6b5046a8340fafcc2851d2562b1abf248452b57bba2defb867e38884'
$scriptPath = $PSCommandPath

function Read-Json([string]$Path) { Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json -AsHashtable }
function Hash([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Require([bool]$Condition,[string]$Message) { if (-not $Condition) { throw $Message } }
function Live([int]$ProcessId) { return $null -ne (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) }
function Bound-File([string]$Path,[hashtable]$Bindings) {
    Require ($Bindings.ContainsKey($Path) -and (Hash $Path) -eq $Bindings[$Path]) "Unbound or changed file: $Path"
}
function Save-State {
    $queueState.updated_utc=[DateTime]::UtcNow.ToString('o')
    $temporary=Join-Path $queueRoot "STATE.tmp-$PID.json"
    $queueState | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath $temporary
    Move-Item -LiteralPath $temporary -Destination (Join-Path $queueRoot 'STATE.json') -Force
}
function Check-Pins {
    Require ((Hash $scriptPath) -eq $queueState.script_sha256 -and (Hash $releasePath) -eq $queueState.release_sha256 -and (Hash $basePath) -eq $workerSha -and (Hash $workerPath) -eq $queueState.worker_sha256 -and (Hash $testPath) -eq $testSha -and (Hash $metadataPath) -eq $metadataSha) 'Pinned queue/worker/test/release/metadata changed'
    foreach ($map in @($release.source_hashes,$release.input_hashes,$release.review_receipts)) {
        foreach ($path in $map.Keys) { Bound-File $path $map }
    }
}
function Get-CalibrationPlan([hashtable]$Metadata) {
    $rows=@($Metadata.segments | Where-Object { $_.split -eq 'cal' })
    Require ($rows.Count -eq 2 -and @($rows.capture | Select-Object -Unique).Count -eq 2) 'Original two distinct calibration captures required'
    $plan=@()
    foreach ($row in $rows) {
        Require ($row.role -eq 'benign' -and $row.capture -match '^[A-Za-z0-9_]+$' -and ($row.rows -is [long] -or $row.rows -is [int])) 'Invalid calibration metadata'
        Require ($row.rows -gt 0) 'Positive calibration row count required'
        for ([long]$start=0; $start -lt $row.rows; $start+=524288) {
            $plan+=@{ capture=$row.capture; chunk=[int]($start/524288); start_row=$start; stop_row=[Math]::Min($start+524288,[long]$row.rows) }
        }
    }
    return ,$plan
}
function Check-ProductionPrerequisites {
    Require ($release.passed -eq $true -and $release.approved_phases -contains 'evaluate-chunked' -and $release.approved_phases -contains 'evaluate') 'Calibration production phase release absent'
    Require ($release.source_hashes[$basePath] -eq $workerSha -and $release.source_hashes[$workerPath] -eq $queueState.worker_sha256 -and $release.source_hashes[$testPath] -eq $testSha -and $release.source_hashes[$scriptPath] -eq (Hash $scriptPath)) 'Exact accepted worker/test/queue source release required'
    Bound-File $wrapperReviewPath $release.review_receipts
    $wrapperReview=Read-Json $wrapperReviewPath
    Require ($wrapperReview.passed -eq $true -and $wrapperReview.source_sha256 -eq $queueState.worker_sha256 -and $wrapperReview.base_cli_sha256 -eq $workerSha) 'Independent guarded wrapper source acceptance required'
    Require ($wrapperReview.test_sha256 -eq (Hash $wrapperTestPath) -and $release.source_hashes[$wrapperTestPath] -eq $wrapperReview.test_sha256) 'Reviewed guarded wrapper fixtures must be release-bound'
    Require ($release.input_hashes[$manifestPath] -eq $manifestSha -and (Hash $manifestPath) -eq $manifestSha) 'Accepted packed preparation required'
    Require ($release.input_hashes[$metadataPath] -eq $metadataSha) 'Original allocation metadata must be release-bound'
    $gatePath=Join-Path $autoRoot 'CHUNKED_PARITY_ACTUAL_ACCEPTANCE_002.json'
    Bound-File $gatePath $release.review_receipts
    $gate=Read-Json $gatePath
    Require ($gate.passed -eq $true -and $gate.cache_manifest_sha256 -eq $manifestSha -and $gate.source_hashes[$basePath] -eq $workerSha) 'Actual accepted parity prerequisite differs'
    foreach ($channel in @('A','B')) { foreach ($seed in @(42,43,44)) {
        $folder=Join-Path $experiment "models/$channel/seed-$seed"
        foreach ($name in @('config.json','status.json','model.pt')) { Bound-File (Join-Path $folder $name) $release.input_hashes }
        $status=Read-Json (Join-Path $folder 'status.json'); $config=Read-Json (Join-Path $folder 'config.json')
        Require ($status.status -eq 'complete' -and $status.formal_model -eq $true -and $status.epoch -eq 20 -and $status.channel -eq $channel -and $status.seed -eq $seed -and -not (Live $status.pid)) 'All six completed dead formal model workers required'
        Require ($config.channel -eq $channel -and $config.seed -eq $seed -and $config.epochs -eq 20 -and $config.pilot_steps -eq 0 -and $config.cache_manifest_sha256 -eq $manifestSha -and $status.config_sha256 -eq (Hash (Join-Path $folder 'config.json')) -and $status.checkpoint_sha256 -eq (Hash (Join-Path $folder 'model.pt'))) 'Final model provenance differs'
    } }
    Require ($release.reference_audit_receipts.Count -eq 3) 'Three independent reference audit receipts required'
    foreach ($seed in @(42,43,44)) {
        $item=$release.reference_audit_receipts["$seed"]
        Require ($null -ne $item -and [IO.Path]::IsPathRooted($item.path) -and $item.sha256 -eq (Hash $item.path)) 'Reference audit receipt path/hash differs'
        Bound-File $item.path $release.input_hashes
        $audit=Read-Json $item.path; $reference=Join-Path $experiment "references/seed-$seed/REFERENCE.json"
        Bound-File $reference $release.input_hashes
        Require ($audit.schema -eq 'independent-reference-002-audit-v1' -and $audit.passed -eq $true -and $audit.complete -eq $true -and $audit.seed -eq $seed -and $audit.reference_receipt_sha256 -eq (Hash $reference)) 'Passed matching reference audit required'
    }
}
function Check-Registration([hashtable]$Ledger) {
    $queue=$Ledger.owned_serial_queue
    return $null -ne $queue -and $queue.pid -eq $PID -and $queue.state_path -ceq (Join-Path $queueRoot 'STATE.json')
}
function Check-FreeOwner {
    $ledger=Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json')
    Require (Check-Registration $ledger) 'Serial queue registration lost or foreign'
    Require ($null -eq $ledger.owned_numerical_job -and -not (Test-Path -LiteralPath (Join-Path $autoRoot 'COORDINATOR.lock'))) 'Numerical owner is not free'
}
function Get-InputHashes {
    $frozen=Read-Json (Join-Path $evaluation 'FROZEN.json'); $hashes=@{}+$frozen.hashes
    $manifest=Read-Json $manifestPath
    foreach ($shard in $manifest.shards) {
        $receipt=Join-Path $shard.directory 'COMPLETE.json'; $hashes[$receipt]=$shard.completion_sha256
        foreach ($name in (Read-Json $receipt).files.Keys) { $hashes[(Join-Path $shard.directory $name)]=(Read-Json $receipt).files[$name] }
    }
    foreach ($key in @('qualification','base_counts','native_layout')) { $hashes[$manifest[$key].path]=$manifest[$key].sha256 }
    foreach ($path in $hashes.Keys) { Bound-File $path $hashes }
    return $hashes
}
function Get-HashBinding([hashtable]$hashes) {
    # Python json.dumps(sort_keys=True) defaults, ASCII paths and SHA strings.
    [string[]]$keys=@($hashes.Keys); [Array]::Sort($keys,[StringComparer]::Ordinal)
    $parts=@($keys | ForEach-Object { ($_ | ConvertTo-Json -Compress)+': '+($hashes[$_] | ConvertTo-Json -Compress) })
    $encoded=[Text.Encoding]::UTF8.GetBytes('{'+($parts -join ', ')+'}')
    $hasher=[Security.Cryptography.SHA256]::Create()
    try { return [Convert]::ToHexString($hasher.ComputeHash($encoded)).ToLowerInvariant() } finally { $hasher.Dispose() }
}
function Get-InputBinding { return Get-HashBinding (Get-InputHashes) }
function Check-Chunk([hashtable]$Step,[hashtable]$Status) {
    $parent=Join-Path $evaluation ('calibration/'+$Step.capture+('/chunk-{0:D5}' -f $Step.chunk))
    $path=$Status.completed_artifact
    Require ($path -and (Split-Path $path -Parent) -ceq $parent -and (Split-Path $path -Leaf) -match '^attempt-[0-9]{4}$') 'Child artifact path differs'
    $complete=Read-Json (Join-Path $path 'COMPLETE.json')
    Require ($complete.schema -eq 'can-evaluation-chunk-002-v1' -and $complete.complete -eq $true -and $complete.capture -eq $Step.capture -and $complete.chunk -eq $Step.chunk -and $complete.start_row -eq $Step.start_row -and $complete.stop_row -eq $Step.stop_row -and $complete.input_binding_sha256 -eq (Get-InputBinding)) 'Chunk completion identity/geometry/binding differs'
    if ($Step.chunk -eq 0) { Require ($null -eq $complete.previous_complete_sha256) 'First chunk has a foreign predecessor' } else {
        $prior=@($queueState.completed | Where-Object { $_.capture -ceq $Step.capture -and $_.chunk -eq ($Step.chunk-1) })
        Require ($prior.Count -eq 1 -and (Hash $prior[0].complete_path) -eq $prior[0].sha256 -and $complete.previous_complete_sha256 -eq $prior[0].sha256) 'Chunk predecessor receipt chain differs'
    }
    foreach ($required in @('STATE_BEFORE.npz','STATE_AFTER.npz','TAIL_BEFORE.npz','TAIL_AFTER.npz','FRAME_SCORES.npy','CORE_WARNING.npy','B_NO_EVIDENCE.npy','WINDOWS.npz','CONTRIBUTIONS.json','THROUGHPUT.json')) { Require ($complete.files.ContainsKey($required)) 'Chunk mandatory artifacts missing' }
    foreach ($name in $complete.files.Keys) { Require ([IO.Path]::GetFileName($name) -ceq $name) 'Unsafe chunk receipt artifact'; Bound-File (Join-Path $path $name) @{ (Join-Path $path $name)=$complete.files[$name] } }
    return @{capture=$Step.capture;chunk=$Step.chunk;complete_path=(Join-Path $path 'COMPLETE.json');sha256=(Hash (Join-Path $path 'COMPLETE.json'));status_sha256=(Hash (Join-Path $evaluation 'status.json'))}
}
function Split-ProcessCommandLine([string]$CommandLine) {
    if (-not ('CalQueueArgv002V2' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class CalQueueArgv002V2 {
 [DllImport("shell32.dll", SetLastError=true)] static extern IntPtr CommandLineToArgvW([MarshalAs(UnmanagedType.LPWStr)] string command, out int count);
 [DllImport("kernel32.dll")] static extern IntPtr LocalFree(IntPtr memory);
 public static string[] Split(string command) {
  int count; IntPtr pointer=CommandLineToArgvW(command,out count);
  if(pointer==IntPtr.Zero) throw new System.ComponentModel.Win32Exception();
  try { var result=new string[count]; for(int i=0;i<count;i++) result[i]=Marshal.PtrToStringUni(Marshal.ReadIntPtr(pointer,i*IntPtr.Size)); return result; }
  finally { LocalFree(pointer); }
 }
}
'@
    }
    return ,([CalQueueArgv002V2]::Split($CommandLine))
}
function Check-ObservedWorker([hashtable]$Owner,[hashtable]$Lock,$Launcher,$Worker,[string[]]$Arguments) {
    Require ($null -ne $Owner -and $null -ne $Lock -and $null -ne $Launcher -and $null -ne $Worker) 'Live process and matching lease evidence required'
    Require ($Launcher.ProcessId -eq $queueState.launcher_pid -and $Launcher.ParentProcessId -eq $PID) 'Launcher identity/ancestry differs'
    Require ($Worker.ProcessId -eq $Owner.pid -and ($Worker.ProcessId -eq $Launcher.ProcessId -or $Worker.ParentProcessId -eq $Launcher.ProcessId)) 'Worker is not the observed launched interpreter or direct launcher child'
    $allowed=@([IO.Path]::GetFullPath($pythonPath),[IO.Path]::GetFullPath('C:/Python312/python.exe'))
    Require ($allowed -contains $Worker.ExecutablePath) 'Unexpected worker executable'
    $argv=Split-ProcessCommandLine $Worker.CommandLine
    Require ($argv.Count -eq ($Arguments.Count+1)) 'Worker argv count differs'
    for($index=0;$index -lt $Arguments.Count;$index++) { Require ($argv[$index+1] -ceq $Arguments[$index]) 'Worker argv differs from exact accepted argument array' }
    $stageIndex=[Array]::IndexOf($Arguments,'--stage')
    Require ($stageIndex -ge 0 -and $Owner.kind -ceq ('evaluate-002-chunked-'+$Arguments[$stageIndex+1]) -and $Owner.out -ceq $evaluation -and $Owner.token -cmatch '^[0-9a-f]{32}$') 'Numerical worker lease identity differs'
    foreach($key in @('pid','token','kind','out','started_unix')) { Require ($Lock[$key] -ceq $Owner[$key]) 'Lock and ledger worker identities disagree' }
    Require ($Owner.started_unix -ge $queueState.child_launch_unix) 'Numerical lease predates this launch'
    return @{pid=[int]$Worker.ProcessId;launcher_pid=[int]$Launcher.ProcessId;token=$Owner.token;kind=$Owner.kind;out=$Owner.out;started_unix=$Owner.started_unix}
}
function Discover-Worker([int]$LauncherId,[string[]]$Arguments) {
    $deadline=[DateTime]::UtcNow.AddSeconds(120)
    while([DateTime]::UtcNow -lt $deadline) {
        $launcher=Get-CimInstance Win32_Process -Filter "ProcessId=$LauncherId"
        Require ($null -ne $launcher) 'Launcher exited before live worker discovery; preserve and reconcile'
        $ledger=Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json')
        Require (Check-Registration $ledger) 'Queue registration lost during child discovery'
        $owner=$ledger.owned_numerical_job
        if($null -ne $owner) {
            $worker=Get-CimInstance Win32_Process -Filter "ProcessId=$($owner.pid)"
            $lock=Read-Json (Join-Path $autoRoot 'COORDINATOR.lock')
            return Check-ObservedWorker $owner $lock $launcher $worker $Arguments
        }
        Start-Sleep -Milliseconds 250
    }
    throw 'No verified actual worker lease within120seconds; preserve live processes, no retry/kill/next child'
}
function Invoke-Worker([string[]]$Arguments,[string]$LogPath) {
    # .NET ArgumentList preserves exact argv; hidden direct child, no shell.
    $info=[Diagnostics.ProcessStartInfo]::new()
    $info.FileName=$pythonPath; $info.UseShellExecute=$false; $info.CreateNoWindow=$true
    $info.RedirectStandardOutput=$true; $info.RedirectStandardError=$true
    foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    $child=[Diagnostics.Process]::new(); $child.StartInfo=$info
    $queueState.child_launch_unix=[DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()/1000.0
    Require ($child.Start()) 'Failed to start accepted child'
    $queueState.launcher_pid=$child.Id; $queueState.child_pid=$null; $queueState.child_claim_token=$null; Save-State
    $stdout=$child.StandardOutput.ReadToEndAsync(); $stderr=$child.StandardError.ReadToEndAsync()
    $identity=Discover-Worker $child.Id $Arguments
    $queueState.child_pid=$identity.pid; $queueState.child_claim_token=$identity.token; $queueState.child_identity=$identity; Save-State
    if (-not $child.WaitForExit(7260000)) { throw 'Child remains live beyond phase guard; preserve it and reconcile, no next launch' }
    $output=$stdout.GetAwaiter().GetResult()+$stderr.GetAwaiter().GetResult()
    [IO.File]::WriteAllText($LogPath,$output)
    Require (-not (Live $identity.pid) -and -not (Live $child.Id)) 'Actual worker or launcher remains live after terminal wait'
    $result=@{exit_code=$child.ExitCode;pid=$identity.pid;launcher_pid=$child.Id;token=$identity.token}
    $child.Dispose();return $result
}
function Invoke-CalibrationStep([hashtable]$Step) {
    Check-Pins; Check-FreeOwner
    $stage=if ($null -eq $Step) {'finalize-calibration'} else {'calibration-chunk'}
    $arguments=@($workerPath,'--experiment',$experiment,'--out',$evaluation,'--review',$releasePath,'--stage',$stage)
    if ($Step) { $arguments+=@('--capture',$Step.capture,'--chunk',"$($Step.chunk)") }
    $queueState.status='running'; $queueState.current=$Step; $queueState.stage=$stage; Save-State
    $childResult=Invoke-Worker $arguments (Join-Path $queueRoot ("child-{0:D4}.log" -f $queueState.completed.Count))
    Check-Pins; Check-FreeOwner
    $code=$childResult.exit_code
    $status=Read-Json (Join-Path $evaluation 'status.json')
    Require ($status.stage -eq $stage -and $status.pid -ne $PID -and $status.pid -eq $childResult.pid -and $childResult.launcher_pid -is [int] -and -not (Live $childResult.launcher_pid) -and -not (Live $status.pid)) 'Expected child terminal status identity differs'
    if ($Step) {
        Require ($code -eq 0 -and $status.status -eq 'complete' -and $status.capture -eq $Step.capture -and $status.chunk -eq $Step.chunk) 'Calibration chunk child failed; preserve, no retry'
        $queueState.completed+=Check-Chunk $Step $status
    } else {
        $pretestPath=Join-Path $evaluation 'PRETEST_FEASIBILITY.json'; $pretest=Read-Json $pretestPath
        # The failed scientific gate is a terminal preserved branch outcome.
        $expectedBinding=Get-InputBinding
        $pretestHashes=$pretest.hashes
        Require ((Get-HashBinding $pretestHashes) -eq $expectedBinding) 'Pretest full source/cache binding differs'
        $frozen=Read-Json (Join-Path $evaluation 'FROZEN.json')
        foreach ($path in $frozen.hashes.Keys) { Require ($pretestHashes[$path] -eq $frozen.hashes[$path]) 'Pretest input hash binding differs' }
        Require ($pretest.schema -eq 'can-pretest-feasibility-002-v1') 'Expected pretest schema missing'
        if ($pretest.passed -eq $false) {
            Require ($code -ne 0 -and $status.status -eq 'failed' -and -not (Test-Path -LiteralPath (Join-Path $evaluation 'CALIBRATION_FROZEN.json'))) 'Inconsistent failed pretest terminal status'
            $queueState.status='pretest_failed'; $queueState.child_status_sha256=Hash (Join-Path $evaluation 'status.json'); $queueState.pretest_sha256=Hash $pretestPath; Save-State; return
        }
        Require ($code -eq 0 -and $status.status -eq 'complete' -and $pretest.passed -eq $true) 'Final calibration child failed'
        $calibration=Read-Json (Join-Path $evaluation 'CALIBRATION_FROZEN.json')
        Require ($calibration.feasibility_sha256 -eq (Hash $pretestPath) -and (Get-HashBinding $calibration.hashes) -eq $expectedBinding) 'Frozen calibration pretest binding differs'
        $queueState.status='complete'; $queueState.child_status_sha256=Hash (Join-Path $evaluation 'status.json'); $queueState.pretest_sha256=Hash $pretestPath
    }
    Save-State
}
function Invoke-CalibrationQueue {
    Require (-not (Test-Path -LiteralPath $queueRoot) -and -not (Test-Path -LiteralPath $evaluation)) 'Existing queue/evaluation output requires reconciliation, no automatic resume or adoption'
    $script:release=Read-Json $releasePath
    $script:queueState=[ordered]@{schema='accepted-calibration-only-serial-queue-002-v1';parent_pid=$PID;parent_started_utc=[DateTime]::UtcNow.ToString('o');script_sha256=(Hash $scriptPath);worker_sha256=(Hash $workerPath);release_sha256=(Hash $releasePath);status='preflight';completed=@();current=$null;stage=$null;updated_utc='';goal_complete=$false}
    Check-Pins; Check-ProductionPrerequisites
    $plan=Get-CalibrationPlan (Read-Json $metadataPath)
    $claimPath=Join-Path $experiment 'calibration-queue-v1.claim'
    $claim=[IO.File]::Open($claimPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $bytes=[Text.Encoding]::UTF8.GetBytes("ParentPID=$PID; Script=$($queueState.script_sha256)");$claim.Write($bytes,0,$bytes.Length) } finally { $claim.Dispose() }
    New-Item -ItemType Directory -Path $queueRoot | Out-Null
    $queueState.status='waiting-for-root-registration';Save-State
    try {
        $deadline=[DateTime]::UtcNow.AddSeconds(120)
        while (-not (Check-Registration (Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json')))) {
            Require ([DateTime]::UtcNow -lt $deadline) 'Root registration timeout; preserve queue claim/state'
            Start-Sleep -Milliseconds 250
        }
        foreach ($step in $plan) { Invoke-CalibrationStep $step }
        Invoke-CalibrationStep $null
    } catch { $queueState.status='failed-preserved';$queueState.failure=$_.ToString();Save-State;throw }
}
if (-not $FunctionsOnly) { Invoke-CalibrationQueue }
