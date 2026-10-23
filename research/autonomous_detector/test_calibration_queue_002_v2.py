"""PowerShell AST and mocked control flow only; no production arrays or jobs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('run_calibration_queue_002_v2.ps1').resolve()
PWSH = shutil.which('pwsh')


@unittest.skipUnless(PWSH, 'PowerShell 7 required')
class CalibrationQueueFixtures(unittest.TestCase):
    def ps(self, body):
        quoted = str(SCRIPT).replace("'", "''")
        source = "$ErrorActionPreference='Stop'\n. '" + quoted + "' -FunctionsOnly\n" + body
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'fixture.ps1'
            path.write_text(source, encoding='utf-8')
            completed = subprocess.run([PWSH, '-NoProfile', '-File', str(path)], capture_output=True,
                                       text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        return completed.stdout.strip()

    def test_ast_has_only_direct_serial_calibration_launch(self):
        self.ps(r"""
$errors=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile($scriptPath,[ref]$null,[ref]$errors)
if($errors.Count){throw 'AST errors'}
$commands=$ast.FindAll({param($x) $x -is [System.Management.Automation.Language.CommandAst]},$true)
foreach($command in $commands){if($command.GetCommandName() -in @('Start-Process','Invoke-Expression','Start-Job')){throw 'Indirect launch'}}
$worker=$ast.FindAll({param($x) $x -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq 'Invoke-Worker'},$true)[0].Body.Extent.Text
if(-not $worker.Contains('$info.ArgumentList.Add($argument)') -or -not $worker.Contains('$info.UseShellExecute=$false') -or -not $worker.Contains('$info.CreateNoWindow=$true')){throw 'Missing direct hidden argument-array launch'}
$text=$ast.Extent.Text
foreach($bad in @('test-chunk','aggregate-capture','numerical_lease','np.load','Remove-Item')){if($text.Contains($bad)){throw "Forbidden queue operation: $bad"}}
if($text.IndexOf('while (-not (Check-Registration') -gt $text.IndexOf('foreach ($step in $plan)')){throw 'Bootstrap registration order'}
""")

    def test_exact_calibration_chunk_geometry(self):
        output = self.ps(r"""
$metadata=@{segments=@(@{capture='cal_one';split='cal';role='benign';rows=600000},@{capture='cal_two';split='cal';role='benign';rows=50},@{capture='test_ignore';split='test';role='attack';rows=900000})}
Get-CalibrationPlan $metadata | ConvertTo-Json -Depth 8 -Compress
""")
        self.assertEqual(json.loads(output), [dict(capture='cal_one', chunk=0, start_row=0, stop_row=524288),
                                             dict(capture='cal_one', chunk=1, start_row=524288, stop_row=600000),
                                             dict(capture='cal_two', chunk=0, start_row=0, stop_row=50)])

    def test_foreign_duplicate_and_negative_calibration_rows_rejected(self):
        self.ps(r"""
foreach($bad in @('role','duplicate','negative','escape')){
  $a=@{capture='cal_one';split='cal';role='benign';rows=10};$b=@{capture='cal_two';split='cal';role='benign';rows=10}
  switch($bad){role{$a.role='attack'} duplicate{$b.capture='cal_one'} negative{$a.rows=-1} escape{$a.capture='../foreign'}}
  $rejected=$false;try{$null=Get-CalibrationPlan @{segments=@($a,$b)}}catch{$rejected=$true}
  if(-not $rejected){throw "Accepted bad calibration metadata: $bad"}
}
""")

    def test_bootstrap_registration_and_live_owner_block_before_child(self):
        self.ps(r"""
$statePath=Join-Path $queueRoot 'STATE.json'
if(Check-Registration @{}){throw 'Absent registration accepted'}
if(Check-Registration @{owned_serial_queue=@{pid=($PID+1);state_path=$statePath}}){throw 'Foreign parent accepted'}
if(Check-Registration @{owned_serial_queue=@{pid=$PID;state_path='foreign'}}){throw 'Foreign state accepted'}
if(-not(Check-Registration @{owned_serial_queue=@{pid=$PID;state_path=$statePath}})){throw 'Own registration rejected'}
function Check-Pins {}
function Save-State {}
function Test-Path {return $false}
$script:launches=0
function Invoke-Worker {$script:launches++;return 0}
foreach($case in @('absent','foreign','live')){
  $script:fixtureLedger=@{owned_numerical_job=$null;owned_serial_queue=@{pid=$PID;state_path=$statePath}}
  if($case -eq 'absent'){$script:fixtureLedger.owned_serial_queue=$null}
  if($case -eq 'foreign'){$script:fixtureLedger.owned_serial_queue.pid=$PID+1}
  if($case -eq 'live'){$script:fixtureLedger.owned_numerical_job=@{pid=123;kind='reference'}}
  function Read-Json {return $script:fixtureLedger}
  $rejected=$false;try{Invoke-CalibrationStep @{capture='cal_one';chunk=0;start_row=0;stop_row=10}}catch{$rejected=$true}
  if(-not $rejected){throw 'Unsafe owner/bootstrap accepted'}
}
if($script:launches -ne 0){throw 'Child launched before registration/owner guard'}
""")

    def test_stale_pinned_worker_rejected(self):
        self.ps(r"""
$script:queueState=@{script_sha256='expected';release_sha256='expected'}
function Hash {return 'changed'}
$rejected=$false;try{Check-Pins}catch{$rejected=$true}
if(-not $rejected){throw 'Changed pinned source accepted'}
""")

    def test_child_failure_fail_stops_without_advance(self):
        self.ps(r"""
function Check-Pins {}
function Check-FreeOwner {}
function Save-State {}
function Live {return $false}
$script:queueState=@{completed=@();status='ready';current=$null;stage=$null}
$script:launches=0
function Invoke-Worker {$script:launches++;return @{exit_code=1;pid=($PID+1);launcher_pid=($PID+2)}}
function Read-Json {return @{status='failed';stage='calibration-chunk';pid=($PID+1);capture='cal_one';chunk=0}}
$rejected=$false;try{Invoke-CalibrationStep @{capture='cal_one';chunk=0;start_row=0;stop_row=10}}catch{$rejected=$true}
if(-not $rejected -or $script:launches -ne 1 -or $queueState.completed.Count -ne 0){throw 'Failure did not stop before advancement'}
""")

    def test_matching_child_advances_once_and_rejects_stale_pid(self):
        self.ps(r"""
function Check-Pins {}
function Check-FreeOwner {}
function Save-State {}
function Live {return $false}
function Check-Chunk {param($Step,$Status) return @{capture=$Step.capture;chunk=$Step.chunk;sha256='digest'}}
$script:launches=0
function Invoke-Worker {$script:launches++;return @{exit_code=0;pid=($PID+1);launcher_pid=($PID+2)}}
$script:statusPid=$PID+1
function Read-Json {return @{status='complete';stage='calibration-chunk';pid=$script:statusPid;capture='cal_one';chunk=0}}
$script:queueState=@{completed=@();status='ready';current=$null;stage=$null}
Invoke-CalibrationStep @{capture='cal_one';chunk=0;start_row=0;stop_row=10}
if($queueState.completed.Count -ne 1 -or $script:launches -ne 1){throw 'Matching child not advanced exactly once'}
$script:statusPid=$PID+2
$script:queueState=@{completed=@();status='ready';current=$null;stage=$null}
$rejected=$false;try{Invoke-CalibrationStep @{capture='cal_one';chunk=0;start_row=0;stop_row=10}}catch{$rejected=$true}
if(-not $rejected -or $queueState.completed.Count -ne 0){throw 'Stale same-stage child PID accepted'}
""".replace('\n+', '\n'))

    def test_owner_rechecked_after_child_before_cursor_advance(self):
        self.ps(r"""
function Check-Pins {}
function Save-State {}
$script:checks=0
function Check-FreeOwner {$script:checks++;if($script:checks -gt 1){throw 'stale owner after child'}}
function Invoke-Worker {return @{exit_code=0;pid=($PID+1);launcher_pid=($PID+2)}}
$script:queueState=@{completed=@();status='ready';current=$null;stage=$null}
$rejected=$false;try{Invoke-CalibrationStep @{capture='cal_one';chunk=0;start_row=0;stop_row=10}}catch{$rejected=$true}
if(-not $rejected -or $script:checks -ne 2 -or $queueState.completed.Count -ne 0){throw 'Stale final child owner bypassed'}
""".replace('\n+', '\n'))

    def test_failed_pretest_is_terminal_branch_without_retry(self):
        self.ps(r"""
function Check-Pins {}
function Check-FreeOwner {}
function Save-State {}
function Live {return $false}
function Test-Path {return $false}
function Hash {return 'digest'}
function Get-InputBinding {return 'binding'}
function Get-HashBinding {return 'binding'}
$script:queueState=@{completed=@();status='ready';current=$null;stage=$null}
$script:launches=0
function Invoke-Worker {param($Arguments,$LogPath) $script:launches++;if($Arguments -notcontains 'finalize-calibration'){throw 'Wrong stage'};return @{exit_code=1;pid=($PID+1);launcher_pid=($PID+2)}}
function Read-Json {param($Path)
 if($Path.EndsWith('status.json')){return @{status='failed';stage='finalize-calibration';pid=($PID+1);launcher_pid=($PID+2)}}
 if($Path.EndsWith('PRETEST_FEASIBILITY.json')){return @{schema='can-pretest-feasibility-002-v1';passed=$false;hashes=@{source='digest'}}}
 if($Path.EndsWith('FROZEN.json')){return @{hashes=@{source='digest'}}}
 throw 'Unexpected fixture metadata read'
}
Invoke-CalibrationStep $null
if($queueState.status -ne 'pretest_failed' -or $script:launches -ne 1){throw 'Failed pretest was retried or misclassified'}
""")

    def test_distinct_venv_child_and_direct_interpreter_live_identity(self):
        self.ps(r"""
$script:queueState=@{launcher_pid=777;child_launch_unix=999.0}
$arguments=@($workerPath,'--experiment',$experiment,'--out',$evaluation,'--review',$releasePath,'--stage','calibration-chunk','--capture','cal_one','--chunk','0')
$command='"C:\Python312\python.exe" '+(($arguments | ForEach-Object {'"'+$_+'"'}) -join ' ')
$owner=@{pid=888;token=('a'*32);kind='evaluate-002-chunked-calibration-chunk';out=$evaluation;started_unix=1000.0}
$lock=@{}+$owner
$launcher=[pscustomobject]@{ProcessId=777;ParentProcessId=$PID;ExecutablePath=$pythonPath;CommandLine=$command}
$worker=[pscustomobject]@{ProcessId=888;ParentProcessId=777;ExecutablePath='C:\Python312\python.exe';CommandLine=$command}
$actual=Check-ObservedWorker $owner $lock $launcher $worker $arguments
if($actual.pid -ne 888 -or $actual.launcher_pid -ne 777 -or $actual.token -ne ('a'*32)){throw 'Venv child identity lost'}
$owner.pid=777;$lock.pid=777;$launcher.ExecutablePath=[IO.Path]::GetFullPath($pythonPath)
$direct=Check-ObservedWorker $owner $lock $launcher $launcher $arguments
if($direct.pid -ne 777 -or $direct.launcher_pid -ne 777){throw 'Direct interpreter identity rejected'}
""")

    def test_foreign_process_ancestry_argv_owner_and_lock_rejected(self):
        self.ps(r"""
$script:queueState=@{launcher_pid=777;child_launch_unix=999.0}
$arguments=@($workerPath,'--experiment',$experiment,'--out',$evaluation,'--review',$releasePath,'--stage','calibration-chunk')
$command='"C:\Python312\python.exe" '+(($arguments | ForEach-Object {'"'+$_+'"'}) -join ' ')
foreach($case in @('ancestry','launcher_parent','executable','argv','kind','out','token','lock','oldlease','ownerpid')){
 $owner=@{pid=888;token=('a'*32);kind='evaluate-002-chunked-calibration-chunk';out=$evaluation;started_unix=1000.0}
 $lock=@{}+$owner
 $launcher=[pscustomobject]@{ProcessId=777;ParentProcessId=$PID;ExecutablePath=$pythonPath;CommandLine=$command}
 $worker=[pscustomobject]@{ProcessId=888;ParentProcessId=777;ExecutablePath='C:\Python312\python.exe';CommandLine=$command}
 switch($case){
 ancestry{$worker.ParentProcessId=999} launcher_parent{$launcher.ParentProcessId=999}
 executable{$worker.ExecutablePath='C:\foreign.exe'} argv{$worker.CommandLine+=' --foreign'}
 kind{$owner.kind='reference'} out{$owner.out='foreign'} token{$owner.token='invalid'}
 lock{$lock.token=('b'*32)} oldlease{$owner.started_unix=998.0;$lock.started_unix=998.0} ownerpid{$owner.pid=999;$lock.pid=999}
 }
 $rejected=$false;try{$null=Check-ObservedWorker $owner $lock $launcher $worker $arguments}catch{$rejected=$true}
 if(-not $rejected){throw "Accepted foreign identity: $case"}
}
""")

    def test_discovery_waits_for_actual_lease_not_just_launcher(self):
        self.ps(r"""
$script:queueState=@{launcher_pid=777;child_launch_unix=999.0}
$script:polls=0
function Start-Sleep {}
function Check-Registration {return $true}
$arguments=@($workerPath,'--stage','calibration-chunk')
$script:command='"C:\Python312\python.exe" '+(($arguments | ForEach-Object {'"'+$_+'"'}) -join ' ')
$script:owner=@{pid=888;token=('a'*32);kind='evaluate-002-chunked-calibration-chunk';out=$evaluation;started_unix=1000.0}
function Read-Json {param($Path)
 if($Path.EndsWith('EXPERIMENT_LEDGER.json')){$script:polls++;return @{owned_numerical_job=$(if($script:polls -eq 1){$null}else{$script:owner})}}
 return $script:owner
}
function Get-CimInstance {param($ClassName,$Filter)
 if($Filter -eq 'ProcessId=777'){return [pscustomobject]@{ProcessId=777;ParentProcessId=$PID;ExecutablePath=$pythonPath;CommandLine=$script:command}}
 return [pscustomobject]@{ProcessId=888;ParentProcessId=777;ExecutablePath='C:\Python312\python.exe';CommandLine=$script:command}
}
$result=Discover-Worker 777 $arguments
if($script:polls -ne 2 -or $result.pid -ne 888){throw 'Discovery did not wait for actual claimed child'}
""")

    def test_binding_matches_python_sorted_json(self):
        values = {'C:\\a\\file.npy': 'b' * 64, 'C:\\a\\_other.py': 'a' * 64,
                  'C:\\a\\Z.py': 'c' * 64}
        text = json.dumps(values).replace("'", "''")
        actual = self.ps("$values='" + text + "' | ConvertFrom-Json -AsHashtable\nGet-HashBinding $values")
        self.assertEqual(actual, hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()
