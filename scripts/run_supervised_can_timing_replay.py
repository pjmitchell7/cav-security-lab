"""Record supervisor exit evidence separately from committed replay artifacts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from cavlab.can_replay_verify import _json
from cavlab.can_timing_replay_verify import verify_timing_artifacts


def launch(arguments, output, timeout_s=1200.):
    output = Path(output).resolve()
    receipt_path = output.with_name(output.name+'.launcher.json')
    if output.exists() or receipt_path.exists():
        raise ValueError('fresh_replay_and_launcher_paths_required')
    started = time.perf_counter()
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.Popen([sys.executable,'-m','cavlab.can_timing_supervised',*arguments],
                                   stdout=stdout,stderr=stderr)
        timed_out = False
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            if sys.platform == 'win32':
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                               capture_output=True,timeout=15,check=False)
            else:
                process.kill()
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                code = None
        stdout.seek(0)
        data = stdout.read(1_048_577)
        stderr.seek(0,2)
        stderr_bytes = stderr.tell()
        stderr.seek(max(0,stderr_bytes-4096))
        stderr_tail = stderr.read(4096).decode('utf-8',errors='replace')
        final = None
        if len(data) <= 1_048_576:
            try:
                final = _json(data)
            except (UnicodeError,ValueError):
                pass
        receipt = dict(schema_version=1,kind='supervised_timing_replay_launcher',
                       created_at=datetime.now(timezone.utc).isoformat(),
                       output=str(output), launcher_child_pid=process.pid,
                       exit_code=code, timed_out=timed_out,
                       wall_elapsed_s=time.perf_counter()-started,
                       stderr_bytes=stderr_bytes,
                       stderr_truncated=stderr_bytes>4096,
                       stderr_tail=stderr_tail if code != 0 or final is None else '',
                       supervisor_final=final)
        if not timed_out and code == 0 and type(final) is dict:
            # Read-only artifact check is independent of the child exit record.
            try:
                receipt['artifact_verification'] = verify_timing_artifacts(output)
            except (ValueError,OSError,KeyError,TypeError,IndexError) as error:
                receipt['artifact_verification_error'] = dict(error_type=type(error).__name__,
                                                              reason=str(error)[:256])
        if final is None:
            receipt['failure'] = 'supervisor_exited_without_final_record'
        receipt_path.parent.mkdir(parents=True,exist_ok=True)
        with receipt_path.open('x',encoding='utf-8') as handle:
            json.dump(receipt,handle,allow_nan=False,indent=2)
            handle.write('\n')
        if (type(code) is int and code == 0 and not timed_out and 'artifact_verification_error' not in receipt
                and type(final) is dict and final.get('operational_success') is True):
            try:
                receipt['verified_completion'] = verify_timing_artifacts(output,receipt_path)
            except (ValueError,OSError,KeyError,TypeError,IndexError) as error:
                receipt['verified_completion'] = dict(operational_success=False,
                                                      error_type=type(error).__name__)
        return receipt_path,receipt


def main():
    parser = argparse.ArgumentParser(description='Launch a supervised offline replay with a shutdown receipt')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--timeout-s',type=float,default=1200.)
    args, forwarded = parser.parse_known_args()
    if not 1 <= args.timeout_s <= 7200:
        parser.error('timeout must be between1 and7200seconds')
    receipt_path,receipt = launch(['--out',str(args.out),*forwarded],args.out,args.timeout_s)
    print(json.dumps(dict(launcher=str(receipt_path),exit_code=receipt['exit_code'],
                          verification=receipt.get('verified_completion')),allow_nan=False))
    raise SystemExit(0 if receipt.get('verified_completion',{}).get('operational_success') is True else 1)


if __name__ == '__main__':
    main()
