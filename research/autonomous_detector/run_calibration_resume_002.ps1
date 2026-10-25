param([switch]$FunctionsOnly)
$ErrorActionPreference='Stop'
$resumeScriptPath=$PSCommandPath
$resumeFunctionsOnly=$FunctionsOnly
$acceptedQueuePath=Join-Path $PSScriptRoot 'run_calibration_queue_002_v2.ps1'
. $acceptedQueuePath -FunctionsOnly
$originalCheckPins=(Get-Command Check-Pins).ScriptBlock
$originalQueueRoot=$queueRoot
$originalStatePath=Join-Path $originalQueueRoot 'STATE.json'
$originalClaimPath=Join-Path $experiment 'calibration-queue-v1.claim'
$queueRoot=Join-Path $experiment 'calibration-resume-v1'
$resumeReviewPath=Join-Path $autoRoot 'CALIBRATION_RESUME_QUEUE_SOURCE_ACCEPTANCE_002.json'
$adoptionPath=Join-Path $experiment 'ROOT_MANUAL_CALIBRATION_RESUME_CHILD_002_v2.json'
$productionReleaseSha='51c26fd03079754eb936ea0c5a88aaa5057687aded8ffa7ffd771d49a3368245'
$originalStateSha='f9a45a977d3da141bbc1a0393acf0705487b3138944bfb238e3213f427667854'
$acceptedQueueSha='b2ca2602a078e7ac3e4a3a8f38482d4165bac63e06a5683873f9a567373483b3'

function Check-ResumeResources {
    $memory=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1024
    $disk=(Get-PSDrive -Name ([IO.Path]::GetPathRoot($experiment).TrimEnd(':','\'))).Free
    Require ($memory -ge 1610612736 -and $disk -ge 8589934592) 'Resume resource floor unavailable; preserve, no launch'
}
function Check-Pins {
    & $originalCheckPins
    Require ((Hash $releasePath) -eq $productionReleaseSha -and (Hash $acceptedQueuePath) -eq $acceptedQueueSha) 'Original production release/accepted queue changed'
    Require ((Hash $resumeReviewPath) -eq $queueState.resume_review_sha256) 'Resume acceptance receipt changed'
    $review=Read-Json $resumeReviewPath
    Require ($review.passed -eq $true) 'Independent resume source acceptance required'
    foreach($path in @($resumeScriptPath,(Join-Path $PSScriptRoot 'test_calibration_resume_002.py'),$acceptedQueuePath)) { Bound-File $path $review.source_hashes }
    foreach($path in @($adoptionPath,$originalStatePath,$releasePath,(Join-Path $evaluation 'OWNER.json'),$originalClaimPath)) { Bound-File $path $review.input_hashes }
    Require ($review.input_hashes[$originalStatePath] -eq $originalStateSha) 'Original queue checkpoint binding differs'
    $owner=Read-Json (Join-Path $evaluation 'OWNER.json')
    Require ($owner.schema -eq 'owned-chunked-evaluation-002-v1' -and $owner.experiment -ceq $experiment -and $owner.release_sha256 -eq $productionReleaseSha) 'Original evaluation OWNER changed'
    Check-ResumeResources
}
function Check-AdoptionRegistration([hashtable]$Ledger) {
    Require (Check-Registration $Ledger) 'Resume parent/state not root-registered'
    $registered=$Ledger.owned_serial_queue
    Require ($registered.adoption_receipt -ceq $adoptionPath -and $registered.adoption_receipt_sha256 -eq (Hash $adoptionPath)) 'Root-registered adoption receipt differs'
}
function Canonical-WorkerArguments([string[]]$Arguments) {
    $copy=[string[]]$Arguments.Clone()
    Require ($copy.Count -ge 9) 'Complete worker argument array required'
    $copy[0]=[IO.Path]::GetFullPath($copy[0])
    foreach($option in @('--experiment','--out','--review')) {
        $index=[Array]::IndexOf($copy,$option)
        Require ($index -gt 0 -and $index+1 -lt $copy.Count) 'Required worker path argument missing'
        $copy[$index+1]=[IO.Path]::GetFullPath($copy[$index+1])
    }
    return ,$copy
}
function Check-AdoptedIdentity([hashtable]$Receipt,[hashtable]$Owner,[hashtable]$Lock,$Launcher,$Worker,[string[]]$ExpectedArguments) {
    Require ($null -ne $Owner -and $null -ne $Lock -and $null -ne $Launcher -and $null -ne $Worker) 'Adoption requires live observed lease/process evidence'
    Require ($Launcher.ProcessId -eq $Receipt.launcher_pid -and $Launcher.ParentProcessId -eq $Receipt.launcher_parent_pid -and $Worker.ProcessId -eq $Receipt.worker_pid -and $Worker.ParentProcessId -eq $Receipt.launcher_pid) 'Exact externally registered adoption ancestry differs'
    Require ($Worker.ExecutablePath -ieq [IO.Path]::GetFullPath('C:/Python312/python.exe') -and $Receipt.source_sha256 -eq $queueState.worker_sha256) 'Adopted interpreter/accepted wrapper differs'
    foreach($key in @('token','kind','out','started_unix')) { Require ($Owner[$key] -ceq $Receipt[$key] -and $Lock[$key] -ceq $Receipt[$key]) 'Registered adoption lease identity differs' }
    Require ($Owner.pid -eq $Receipt.worker_pid -and $Lock.pid -eq $Receipt.worker_pid -and $Receipt.token -cmatch '^[0-9a-f]{32}$' -and $Receipt.kind -ceq 'evaluate-002-chunked-calibration-chunk' -and $Receipt.out -ceq $evaluation) 'Adopted numerical lease differs'
    $actual=Split-ProcessCommandLine $Worker.CommandLine
    $observed=Canonical-WorkerArguments ([string[]]$actual[1..($actual.Count-1)])
    $registered=Canonical-WorkerArguments ([string[]]$Receipt.expected_argv)
    $expected=Canonical-WorkerArguments $ExpectedArguments
    Require ($observed.Count -eq $expected.Count -and $registered.Count -eq $expected.Count) 'Adopted argv length differs'
    for($index=0;$index -lt $expected.Count;$index++) { Require ($observed[$index] -ceq $expected[$index] -and $registered[$index] -ceq $expected[$index]) 'Adopted argv differs from exact registered radio0 command' }
    return @{pid=[int]$Worker.ProcessId;launcher_pid=[int]$Launcher.ProcessId;launcher_parent_pid=[int]$Launcher.ParentProcessId;token=$Receipt.token;kind=$Receipt.kind;out=$Receipt.out;started_unix=$Receipt.started_unix;observed_command_line=$Worker.CommandLine;adoption_receipt_sha256=(Hash $adoptionPath)}
}
function Backup-OriginalState {
    Require ((Hash $originalStatePath) -eq $originalStateSha) 'Original queue state changed before backup'
    $backup=Join-Path $queueRoot 'ORIGINAL_STATE.bytes'
    $input=[IO.File]::OpenRead($originalStatePath)
    try {
        $output=[IO.File]::Open($backup,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
        try { $input.CopyTo($output);$output.Flush($true) } finally { $output.Dispose() }
    } finally { $input.Dispose() }
    Require ((Hash $backup) -eq $originalStateSha -and (Hash $originalStatePath) -eq $originalStateSha) 'Original queue state backup differs'
}
function Publish-TerminalState {
    Check-Pins;Check-FreeOwner
    Require ($queueState.status -in @('complete','pretest_failed') -and $queueState.completed.Count -eq 5) 'Only full terminal five-chunk calibration state may publish'
    Require (-not(Live $queueState.child_pid) -and -not(Live $queueState.launcher_pid)) 'Terminal worker or launcher still live'
    Require ((Hash (Join-Path $queueRoot 'ORIGINAL_STATE.bytes')) -eq $originalStateSha -and (Hash $originalStatePath) -eq $originalStateSha) 'Original state or preserved backup changed before publication'
    $temporary=Join-Path $originalQueueRoot "STATE.resume-$PID.tmp"
    $terminalPath=Join-Path $queueRoot 'STATE.json';$terminalSha=Hash $terminalPath
    $input=[IO.File]::OpenRead($terminalPath)
    try {
        $output=[IO.File]::Open($temporary,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
        try { $input.CopyTo($output);$output.Flush($true) } finally { $output.Dispose() }
    } finally { $input.Dispose() }
    Require ((Hash $originalStatePath) -eq $originalStateSha -and (Hash $terminalPath) -eq $terminalSha -and (Hash $temporary) -eq $terminalSha) 'Original or exact private terminal bytes changed during publication'
    Move-Item -LiteralPath $temporary -Destination $originalStatePath -Force
}
function Open-AdoptionLauncher([int]$LauncherId) {
    $process=[Diagnostics.Process]::GetProcessById($LauncherId)
    $nativeHandle=$process.Handle
    Require ($nativeHandle -ne [IntPtr]::Zero -and -not $process.HasExited) 'Live retained launcher handle unavailable'
    return $process
}
function Wait-AdoptedRadioChunk([hashtable]$Step) {
    Check-Pins
    $ledger=Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json');Check-AdoptionRegistration $ledger
    $receipt=Read-Json $adoptionPath
    $launcher=Get-CimInstance Win32_Process -Filter "ProcessId=$($receipt.launcher_pid)"
    $worker=Get-CimInstance Win32_Process -Filter "ProcessId=$($receipt.worker_pid)"
    $arguments=@($workerPath,'--experiment',$experiment,'--out',$evaluation,'--review',$releasePath,'--stage','calibration-chunk','--capture',$Step.capture,'--chunk',"$($Step.chunk)")
    $identity=Check-AdoptedIdentity $receipt $ledger.owned_numerical_job (Read-Json (Join-Path $autoRoot 'COORDINATOR.lock')) $launcher $worker $arguments
    $handle=Open-AdoptionLauncher $identity.launcher_pid
    $retainedHandle=$handle.Handle
    Require ($retainedHandle -ne [IntPtr]::Zero -and -not $handle.HasExited) 'Adopted launcher exited before retained handle capture'
    # Re-observe exact registered ancestry/lease after acquiring the retained
    # native handle, before persisting adoption or waiting for terminal exit.
    $confirmed=Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json');Check-AdoptionRegistration $confirmed
    $confirmedLauncher=Get-CimInstance Win32_Process -Filter "ProcessId=$($receipt.launcher_pid)"
    $confirmedWorker=Get-CimInstance Win32_Process -Filter "ProcessId=$($receipt.worker_pid)"
    $null=Check-AdoptedIdentity $receipt $confirmed.owned_numerical_job (Read-Json (Join-Path $autoRoot 'COORDINATOR.lock')) $confirmedLauncher $confirmedWorker $arguments
    $queueState.launcher_pid=$identity.launcher_pid;$queueState.child_pid=$identity.pid;$queueState.child_claim_token=$identity.token;$queueState.child_identity=$identity
    $queueState.status='adopting-root-radio0';$queueState.current=$Step;$queueState.stage='calibration-chunk';Save-State
    Require ($handle.WaitForExit(7260000)) 'Adopted child exceeds phase guard; preserve, no retry or kill'
    $code=$handle.ExitCode;$handle.Dispose()
    Require ($code -eq 0 -and -not(Live $identity.pid) -and -not(Live $identity.launcher_pid)) 'Adopted child failed or remains live'
    Check-Pins;Check-FreeOwner
    $status=Read-Json (Join-Path $evaluation 'status.json')
    Require ($status.status -eq 'complete' -and $status.stage -eq 'calibration-chunk' -and $status.pid -eq $identity.pid -and $status.capture -ceq $Step.capture -and $status.chunk -eq $Step.chunk -and (Split-Path $status.completed_artifact -Leaf) -eq 'attempt-0002') 'Adopted exact fresh-attempt2 terminal status differs'
    $queueState.completed+=Check-Chunk $Step $status;Save-State
}
function Invoke-CalibrationResume {
    Require (-not(Test-Path -LiteralPath $queueRoot)) 'Resume directory already exists; preserve and reconcile, no automatic retry'
    $script:release=Read-Json $releasePath
    $script:queueState=Read-Json $originalStatePath
    Require ((Hash $originalStatePath) -eq $originalStateSha -and $queueState.completed.Count -eq 3 -and $queueState.script_sha256 -eq $acceptedQueueSha -and $queueState.release_sha256 -eq $productionReleaseSha) 'Exact paused three-chunk queue checkpoint required'
    foreach($stopped in @(29312,25456,31140)) { Require (-not(Live $stopped)) 'Old paused owner remains live or PID uncertain' }
    $queueState.parent_pid=$PID;$queueState.parent_started_utc=[DateTime]::UtcNow.ToString('o');$queueState.resume_script_sha256=Hash $resumeScriptPath;$queueState.resume_review_sha256=Hash $resumeReviewPath;$queueState.status='waiting-for-root-registration';$queueState.goal_complete=$false
    Check-Pins;Check-ProductionPrerequisites
    $plan=Get-CalibrationPlan (Read-Json $metadataPath)
    Require ($plan.Count -eq 5 -and $plan[3].capture -ceq 'ambient_dyno_drive_radio_infotainment' -and $plan[3].chunk -eq 0 -and $plan[4].capture -ceq $plan[3].capture -and $plan[4].chunk -eq 1) 'Original remaining radio0/radio1 calibration geometry differs'
    $claim=[IO.File]::Open((Join-Path $experiment 'calibration-resume-v1.claim'),[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $bytes=[Text.Encoding]::UTF8.GetBytes("ResumeParentPID=$PID");$claim.Write($bytes,0,$bytes.Length) } finally {$claim.Dispose()}
    New-Item -ItemType Directory -Path $queueRoot | Out-Null
    Backup-OriginalState;Save-State
    try {
        $deadline=[DateTime]::UtcNow.AddSeconds(120)
        while(-not(Check-Registration (Read-Json (Join-Path $autoRoot 'EXPERIMENT_LEDGER.json')))) {Require ([DateTime]::UtcNow -lt $deadline) 'Resume root-registration timeout';Start-Sleep -Milliseconds 250}
        foreach($index in @(0,1,2)) {
            $entry=$queueState.completed[$index];$step=$plan[$index]
            Require ($entry.capture -ceq $step.capture -and $entry.chunk -eq $step.chunk -and (Hash $entry.complete_path) -eq $entry.sha256) 'Preserved basic-short receipt identity changed'
            $null=Check-Chunk $step @{completed_artifact=(Split-Path $entry.complete_path -Parent)}
        }
        Wait-AdoptedRadioChunk $plan[3]
        Invoke-CalibrationStep $plan[4]
        Invoke-CalibrationStep $null
        Publish-TerminalState
    } catch {$queueState.status='failed-preserved';$queueState.failure=$_.ToString();Save-State;throw}
}
if(-not $resumeFunctionsOnly) {Invoke-CalibrationResume}
