"""Metadata-only mocked resume/adoption fixtures; never launch a worker."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT=Path(__file__).with_name('run_calibration_resume_002.ps1').resolve()


@unittest.skipUnless(shutil.which('pwsh'),'PowerShell7 required')
class ResumeFixtures(unittest.TestCase):
    def ps(self,body):
        source="$ErrorActionPreference='Stop'\n. '"+str(SCRIPT).replace("'","''")+"' -FunctionsOnly\n"+body
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'fixture.ps1';path.write_text(source,encoding='utf-8')
            result=subprocess.run(['pwsh','-NoProfile','-File',str(path)],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return result.stdout.strip()

    def test_ast_has_one_adoption_then_only_radio1_finalcal(self):
        self.ps(r"""
$errors=$null;$ast=[System.Management.Automation.Language.Parser]::ParseFile($resumeScriptPath,[ref]$null,[ref]$errors)
if($errors.Count){throw 'AST syntax error'}
$text=$ast.Extent.Text
foreach($bad in @('test-chunk','Remove-Item','Stop-Process','.Kill(','Set-Content -LiteralPath $originalStatePath')){if($text.Contains($bad)){throw 'Forbidden resume mutation/operation'}}
if(-not $text.Contains('Wait-AdoptedRadioChunk $plan[3]') -or -not $text.Contains('Invoke-CalibrationStep $plan[4]') -or -not $text.Contains('Invoke-CalibrationStep $null')){throw 'Unexpected resume launch plan'}
if($text.Contains('$Launcher.ParentProcessId=$PID')){throw 'Spoofed adopted ancestry'}
if(-not $text.Contains('if(-not $resumeFunctionsOnly)')){throw 'Imported FunctionsOnly would suppress real entry point'}
$wait=$ast.FindAll({param($x) $x -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq 'Wait-AdoptedRadioChunk'},$true)[0].Body.Extent.Text
if($wait.IndexOf('$retainedHandle=$handle.Handle') -gt $wait.IndexOf(';Save-State') -or $wait.IndexOf('$confirmed=Read-Json') -gt $wait.IndexOf(';Save-State')){throw 'Handle acquisition and lease recheck must precede adoption save/wait'}
$open=$ast.FindAll({param($x) $x -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq 'Open-AdoptionLauncher'},$true)[0].Body.Extent.Text
if(-not $open.Contains('$nativeHandle=$process.Handle')){throw 'Native launcher handle not retained'}
""")

    def test_adoption_canonical_paths_and_external_ancestry(self):
        self.ps(self.identity_fixture()+r"""
$actual=Check-AdoptedIdentity $receipt $owner $lock $launcher $worker $arguments
if($actual.pid -ne 888 -or $actual.launcher_parent_pid -ne 999){throw 'External root parent not preserved'}
if($launcher.ParentProcessId -ne 999){throw 'Observed ancestry was mutated'}
""")

    @staticmethod
    def identity_fixture():
        return r"""
function Hash {return 'digest'}
$script:queueState=@{worker_sha256='accepted-wrapper'}
$arguments=@($workerPath,'--experiment',$experiment,'--out',$evaluation,'--review',$releasePath,'--stage','calibration-chunk','--capture','ambient_dyno_drive_radio_infotainment','--chunk','0')
$registered=@($arguments | ForEach-Object {$_ -replace '\\','/'})
$command='"C:\Python312\python.exe" '+(($registered | ForEach-Object {'"'+$_+'"'}) -join ' ')
$receipt=@{launcher_pid=777;worker_pid=888;launcher_parent_pid=999;token=('a'*32);kind='evaluate-002-chunked-calibration-chunk';out=$evaluation;started_unix=1000.0;expected_argv=$registered;source_sha256='accepted-wrapper'}
$owner=@{pid=888;token=$receipt.token;kind=$receipt.kind;out=$evaluation;started_unix=1000.0};$lock=@{}+$owner
$launcher=[pscustomobject]@{ProcessId=777;ParentProcessId=999}
$worker=[pscustomobject]@{ProcessId=888;ParentProcessId=777;ExecutablePath='C:\Python312\python.exe';CommandLine=$command}
"""

    def test_foreign_adoption_owner_argv_ancestry_and_partial_evidence_rejected(self):
        for mutation in ["$launcher.ParentProcessId=123", "$worker.ParentProcessId=123", "$owner.token=('b'*32)",
                         "$lock.pid=123", "$receipt.expected_argv[-1]='1'", "$worker.CommandLine+=' --foreign'",
                         "$receipt.source_sha256='foreign'", "$owner=$null"]:
            with self.subTest(mutation=mutation):
                self.ps(self.identity_fixture()+mutation+r"""
$rejected=$false;try{$null=Check-AdoptedIdentity $receipt $owner $lock $launcher $worker $arguments}catch{$rejected=$true}
if(-not $rejected){throw 'Foreign/ambiguous adoption accepted'}
""")

    def test_root_registration_must_bind_exact_adoption_receipt(self):
        self.ps(r"""
function Hash {return 'digest'}
$ledger=@{owned_serial_queue=@{pid=$PID;state_path=(Join-Path $queueRoot 'STATE.json');adoption_receipt=$adoptionPath;adoption_receipt_sha256='digest'}}
Check-AdoptionRegistration $ledger
foreach($key in @('pid','state_path','adoption_receipt','adoption_receipt_sha256')){
 $copy=@{owned_serial_queue=@{}+$ledger.owned_serial_queue};$copy.owned_serial_queue[$key]='foreign'
 $rejected=$false;try{Check-AdoptionRegistration $copy}catch{$rejected=$true}
 if(-not $rejected){throw 'Unregistered adoption accepted'}
}
""")

    def test_exact_backup_and_guarded_terminal_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=str(Path(temporary)).replace("'","''")
            self.ps("$fixture='"+root+"'\n"+r"""
$script:originalQueueRoot=Join-Path $fixture 'original';$script:queueRoot=Join-Path $fixture 'resume'
New-Item -ItemType Directory $originalQueueRoot,$queueRoot | Out-Null
$script:originalStatePath=Join-Path $originalQueueRoot 'STATE.json'
[IO.File]::WriteAllBytes($originalStatePath,[Text.Encoding]::UTF8.GetBytes('{"status":"old","completed":[1,2,3]}'))
$script:originalStateSha=Hash $originalStatePath
Backup-OriginalState
$backup=Join-Path $queueRoot 'ORIGINAL_STATE.bytes'
if((Hash $backup) -ne $originalStateSha){throw 'Backup not exact bytes'}
$script:queueState=@{status='pretest_failed';completed=@(1,2,3,4,5);child_pid=888;launcher_pid=777}
[IO.File]::WriteAllText((Join-Path $queueRoot 'STATE.json'),'new compatible terminal bytes')
function Check-Pins {}
function Check-FreeOwner {}
function Live {return $false}
Publish-TerminalState
if([IO.File]::ReadAllText($originalStatePath) -ne 'new compatible terminal bytes' -or (Hash $backup) -ne $originalStateSha){throw 'Terminal copy/backup differs'}
$rejected=$false;try{Publish-TerminalState}catch{$rejected=$true}
if(-not $rejected){throw 'Changed original state allowed second publication'}
""")

    def test_adoption_wait_never_launches_duplicate_and_requires_attempt2(self):
        self.ps(r"""
function Check-Pins {}
function Check-FreeOwner {}
function Check-AdoptionRegistration {}
function Save-State {}
function Live {return $false}
function Get-CimInstance {return [pscustomobject]@{ProcessId=888}}
function Check-AdoptedIdentity {return @{pid=888;launcher_pid=777;token=('a'*32)}}
function Open-AdoptionLauncher {
 $handle=[pscustomobject]@{HasExited=$false;ExitCode=0;Handle=([IntPtr]123)}
 $handle | Add-Member ScriptMethod WaitForExit {param($Timeout) return $true}
 $handle | Add-Member ScriptMethod Dispose {}
 return $handle
}
$script:launches=0
function Invoke-Worker {$script:launches++;throw 'Duplicate launch forbidden'}
function Read-Json {param($Path)
 if($Path.EndsWith('EXPERIMENT_LEDGER.json')){return @{owned_numerical_job=@{pid=888}}}
 if($Path.EndsWith('status.json')){return @{status='complete';stage='calibration-chunk';pid=888;capture='ambient_dyno_drive_radio_infotainment';chunk=0;completed_artifact='C:\fixture\attempt-0002'}}
 return @{launcher_pid=777;worker_pid=888}
}
function Check-Chunk {return @{capture='ambient_dyno_drive_radio_infotainment';chunk=0;sha256='digest'}}
$script:queueState=@{completed=@(1,2,3)}
Wait-AdoptedRadioChunk @{capture='ambient_dyno_drive_radio_infotainment';chunk=0}
if($script:launches -ne 0 -or $queueState.completed.Count -ne 4){throw 'Adoption duplicated or failed to append one receipt'}
""")


if __name__=='__main__':unittest.main()
