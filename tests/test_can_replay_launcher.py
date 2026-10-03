"""The external receipt survives failed inputs and failed independent verification."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.run_supervised_can_replay import launch


class LauncherTests(unittest.TestCase):
    def run_fake(self, folder, code, stdout=b'', stderr=b'', verification_error=None):
        class Child:
            pid = 1234567
            def __init__(self, arguments, **streams):
                streams['stdout'].write(stdout)
                streams['stderr'].write(stderr)
            def wait(self, timeout):
                return code
        verifier = mock.Mock(side_effect=verification_error) if verification_error else mock.Mock()
        with mock.patch('scripts.run_supervised_can_replay.subprocess.Popen',Child), \
             mock.patch('scripts.run_supervised_can_replay.verify_artifacts',verifier):
            path,receipt = launch(['--out',str(Path(folder)/'run')],Path(folder)/'run',10)
        return path,receipt

    def test_preflight_failure_retains_bounded_diagnostic_and_exit_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            path,receipt = self.run_fake(folder,1,stderr=b'x'*5000+b'ValueError: prepared_inputs_mismatch\n')
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved['exit_code'],1)
            self.assertTrue(saved['stderr_truncated'])
            self.assertLessEqual(len(saved['stderr_tail'].encode()),4096)
            self.assertIn('prepared_inputs_mismatch',saved['stderr_tail'])
            self.assertIsNone(saved['supervisor_final'])
            self.assertEqual(saved['failure'],'supervisor_exited_without_final_record')

    def test_independent_artifact_failure_does_not_erase_child_exit_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            final = json.dumps(dict(operational_success=True,exit_code=0)).encode()
            path,receipt = self.run_fake(folder,0,final,verification_error=ValueError('artifact_hash_mismatch'))
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved['exit_code'],0)
            self.assertEqual(saved['artifact_verification_error']['reason'],'artifact_hash_mismatch')
            self.assertNotIn('verified_completion',receipt)


if __name__ == '__main__':
    unittest.main()
