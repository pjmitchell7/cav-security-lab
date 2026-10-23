"""Gate timing replay with focused invented fixtures under a finite process deadline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from cavlab.can_supervised_replay import digest, source_hashes
from cavlab.can_timing_supervised import adapter_hashes

PATTERNS = ('test_can_timing_adapter.py','test_can_timing_worker.py',
            'test_can_timing_supervised.py','test_can_timing_verifier.py',
            'test_can_windowing.py','test_can_supervision.py','test_can_worker.py')

def identities(root):
    return dict(generic=source_hashes(), timing=adapter_hashes(),
        tests={name:digest(root/'tests'/name) for name in PATTERNS},
        scripts={name:digest(root/'scripts'/name) for name in
          ('check_can_timing_replay_acceptance.py','run_supervised_can_timing_replay.py',
           'check_can_timing_replay_parity.py')})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.worker:
        import unittest
        import numpy as np
        import torch
        before = identities(root)
        suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(root/'tests'),pattern=p)
                                  for p in PATTERNS)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        unchanged = identities(root) == before
        passed = result.wasSuccessful() and unchanged and not result.skipped
        receipt = dict(schema_version=1,kind='timing_replay_fixture_gate',
            status='passed' if passed else 'failed', tests_run=result.testsRun,
            failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
            source_unchanged=unchanged, source_sha256=before,
            created_at=datetime.now(timezone.utc).isoformat(),
            numpy_version=np.__version__,torch_version=torch.__version__,
            scope='invented fixture checks plus selected generic regressions; no real capture scoring')
        (args.out/'tests.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        return 0 if passed else 1
    args.out.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    with (args.out/'test-output.log').open('wb') as log:
        child = subprocess.Popen([sys.executable,'-B','-m','scripts.check_can_timing_replay_acceptance',
                    '--worker','--out',str(args.out.resolve())],cwd=root,stdout=log,stderr=log)
        timed_out = False
        try:
            code = child.wait(timeout=180)
        except subprocess.TimeoutExpired:
            timed_out = True
            if sys.platform == 'win32':
                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],
                               capture_output=True,timeout=15,check=False)
            else:
                child.kill()
            try:
                code = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                code = None
    receipt = dict(schema_version=1,child_pid=child.pid,exit_code=code,timed_out=timed_out,
                  wall_elapsed_s=time.perf_counter()-started,cleanup_verified=type(code) is int)
    (args.out/'launcher.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    return 0 if code == 0 and not timed_out else 1

if __name__ == '__main__':
    raise SystemExit(main())
