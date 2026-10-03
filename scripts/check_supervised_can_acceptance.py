"""Run focused replay acceptance beneath an independent finite process deadline."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


PATTERNS = ('test_can_monitor.py','test_can_windowing.py','test_can_supervision.py',
            'test_can_worker.py','test_can_bundle_boundary.py','test_can_peer.py',
            'test_can_supervised_replay.py','test_can_replay_verify.py',
            'test_can_replay_launcher.py','test_can_replay_parity.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.worker:
        import unittest
        import torch
        import numpy as np
        suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(root/'tests'),pattern=pattern)
                                   for pattern in PATTERNS)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        receipt = dict(schema_version=1,status='passed' if result.wasSuccessful() else 'failed',
                       tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                       skipped=len(result.skipped),torch_version=torch.__version__,numpy_version=np.__version__,
                       created_at=datetime.now(timezone.utc).isoformat(),
                       test_source_sha256={name:hashlib.sha256((root/'tests'/name).read_bytes()).hexdigest()
                                           for name in PATTERNS})
        (args.out/'tests.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        return 0 if result.wasSuccessful() else 1
    args.out.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    with (args.out/'test-output.log').open('wb') as log:
        child = subprocess.Popen([sys.executable,'-m','scripts.check_supervised_can_acceptance',
                                  '--worker','--out',str(args.out.resolve())],cwd=root,stdout=log,stderr=log)
        timed_out = False
        try:
            code = child.wait(timeout=90)
        except subprocess.TimeoutExpired:
            timed_out = True
            if sys.platform == 'win32':
                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],
                               timeout=15,capture_output=True,check=False)
            else:
                child.kill()
            try:
                code = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                code = None
    receipt = dict(schema_version=1,child_pid=child.pid,exit_code=code,timed_out=timed_out,
                   wall_elapsed_s=time.perf_counter()-started,
                   cleanup_verified=type(code) is int)
    (args.out/'launcher.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    return 0 if code == 0 and not timed_out else 1


if __name__ == '__main__':
    raise SystemExit(main())
