"""Invented controller metadata/process records only; never launches a child."""
import ast
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import run_calibration_serial_003 as c

class ControllerFixtures(unittest.TestCase):
    def environment(self,root):
        ledger=root/'LEDGER.json';lock=root/'CONTROLLER.lock';coord=root/'COORDINATOR.lock';out=root/'controller';out.mkdir();ledger.write_text(json.dumps(dict(owned_numerical_job=None,owned_serial_queue=None,owned_execution_controller=None,untouched='retain')))
        return dict(LEDGER=ledger,LOCK=lock,COORD=coord),out
    def test_exact22_items_and_no_duplicate_target_adoption(self):
        c.validate_work(copy.deepcopy(c.WORK));self.assertEqual(len(c.WORK),22)
        for bad in (c.WORK[1:],c.WORK+[c.WORK[0]],list(reversed(c.WORK))):
            with self.assertRaises(ValueError):c.validate_work(bad)
        with tempfile.TemporaryDirectory() as td,patch.object(c,'CAL',Path(td)/'cal'):
            item=c.WORK[0];c.fresh_target(item);c.chunk_parent(item).mkdir(parents=True)
            with self.assertRaises(ValueError):c.fresh_target(item)
            with self.assertRaises(ValueError):c.canonical(Path(td)/'nested/../cal')
    def test_claim_preserves_child_lease_and_unrelated_fields(self):
        with tempfile.TemporaryDirectory() as td:
            env,out=self.environment(Path(td))
            with patch.multiple(c,**env):
                with c.claim(out) as identity:
                    l=c.read(c.LEDGER);self.assertEqual(l['owned_execution_controller'],identity);self.assertIsNone(l['owned_numerical_job']);self.assertIsNone(l['owned_serial_queue']);self.assertFalse(c.COORD.exists())
                    # Models the UNMODIFIED child's fresh-read claim/cleanup.
                    l['owned_numerical_job']=dict(pid=42,token='child');c.persist(c.LEDGER,l);l=c.read(c.LEDGER);l['owned_numerical_job']=None;c.persist(c.LEDGER,l)
                    c.free_ledger(identity)
                self.assertIsNone(c.read(c.LEDGER)['owned_execution_controller']);self.assertEqual(c.read(c.LEDGER)['untouched'],'retain');self.assertFalse(c.LOCK.exists())
    def test_foreign_owner_lock_and_unresolved_child_never_reclaimed(self):
        with tempfile.TemporaryDirectory() as td:
            env,out=self.environment(Path(td))
            with patch.multiple(c,**env):
                l=c.read(c.LEDGER);l['owned_numerical_job']={'pid':123};c.persist(c.LEDGER,l);before=c.LEDGER.read_bytes()
                with self.assertRaises(ValueError),c.claim(out):pass
                self.assertEqual(c.LEDGER.read_bytes(),before);self.assertFalse(c.LOCK.exists())
                l['owned_numerical_job']=None;c.persist(c.LEDGER,l);c.COORD.write_text('{"foreign":true}')
                with self.assertRaises(ValueError),c.claim(out):pass
                self.assertEqual(c.COORD.read_text(),'{"foreign":true}');self.assertFalse(c.LOCK.exists());c.COORD.unlink()
                with self.assertRaises(RuntimeError):
                    with c.claim(out) as identity:
                        l=c.read(c.LEDGER);l['owned_numerical_job']={'pid':77};c.persist(c.LEDGER,l);c.COORD.write_text('{"foreign_child":77}')
                self.assertTrue(c.LOCK.exists());self.assertEqual(c.read(c.LEDGER)['owned_numerical_job'],{'pid':77});self.assertEqual(c.COORD.read_text(),'{"foreign_child":77}')
    def chunk_fixture(self,root):
        item=dict(capture=c.BASIC,chunk=0,attempt=1);d=root/'captures'/c.BASIC/'chunk-0000/attempt-1';d.mkdir(parents=True)
        for role,ordinal in (('BEFORE',0),('AFTER',64)):(d/(role+'.json')).write_text(json.dumps(dict(schema='can003-boundary-v1',phase='cal',next_row=ordinal,trace_paths=18)));(d/(role+'.npz')).write_bytes(b'opaque checkpoint bytes')
        for name,size in (('FRAME_SCORES.npy',64*84+128),('A_WARNING.npy',64*3+128),('B_NO_EVIDENCE.npy',64*18+128),('WINDOWS.npz',347+1024)):(d/name).write_bytes(b'x'*size)
        (d/'PROGRESS.json').write_text(json.dumps(dict(capture=c.BASIC,chunk=0,start_row=0,stop_row=64,processed_until=64,complete_source_range=True,pid=123)))
        (d/'THROUGHPUT.json').write_text(json.dumps(dict(frames=64,batches=1,wall_seconds=1.5)))
        r=dict(schema='can003-calibration-chunk-v1',complete=True,capture=c.BASIC,chunk=0,start_row=0,stop_row=64,input_binding_sha256='binding',previous_complete_sha256=None,files={p.name:c.sha(p) for p in d.iterdir()},frame_payload_bytes=64*105,window_payload_bytes=347,actual_bytes=0)
        self.seal(d,r);return item,d,r
    def seal(self,d,r):
        p=d/'COMPLETE.json';r['files']={v.name:c.sha(v) for v in d.iterdir() if v.name!='COMPLETE.json'};base=sum(v.stat().st_size for v in d.iterdir() if v.name!='COMPLETE.json')
        for _ in range(8):r['actual_bytes']=base+len((json.dumps(r,indent=2)+'\n').encode())
        p.write_bytes((json.dumps(r,indent=2)+'\n').encode())
    def test_completion_inventory_hash_range_pid_and_runtime(self):
        with tempfile.TemporaryDirectory() as td,patch.object(c,'CAL',Path(td)),patch.object(c,'CHUNK',64):
            item,d,r=self.chunk_fixture(Path(td));x=c.completion(item,64,'binding',None,123);self.assertEqual(x['pid'],123)
            for args in ((item,64,'other',None,123),(item,64,'binding','wrong',123),(item,64,'binding',None,124)):
                with self.assertRaises(ValueError):c.completion(*args)
            p=d/'FRAME_SCORES.npy';p.write_bytes(p.read_bytes()+b'tamper')
            with self.assertRaises(ValueError):c.completion(item,64,'binding',None,123)
            self.seal(d,r);t=c.read(d/'THROUGHPUT.json');t['batches']=2;(d/'THROUGHPUT.json').write_text(json.dumps(t));self.seal(d,r)
            with self.assertRaises(ValueError):c.completion(item,64,'binding',None,123)
    def records(self,argv):
        return {100:dict(parent=10,command='invented-command',executable=str(c.PYTHON),created='fixed-start'),10:dict(parent=1,command='launcher',executable=str(c.PYTHON),created='launcher-start')}
    def test_exact_process_ancestry_command_and_creation(self):
        argv=c.argv_for(c.WORK[0]);records=self.records(argv)
        with patch.object(c,'command_argv',return_value=argv),patch.object(c,'process_stamp',return_value=123):
            self.assertEqual(c.verify_worker(records,100,10,argv)['creation_ticks'],123)
            bad=copy.deepcopy(records);bad[100]['parent']=88
            with self.assertRaises(ValueError):c.verify_worker(bad,100,10,argv)
            with patch.object(c,'command_argv',return_value=argv[:-1]+['2']):
                with self.assertRaises(ValueError):c.verify_worker(records,100,10,argv)
    def test_serial_monitor_one_cim_then_kernel_stamp_and_terminal(self):
        with tempfile.TemporaryDirectory() as td:
            env,out=self.environment(Path(td));controller={'pid':1,'token':'controller'};job=dict(pid=100,token='worker',kind='003-calibration-chunk',out=str(c.CAL));argv=c.argv_for(c.WORK[0]);l=dict(owned_execution_controller=controller,owned_serial_queue=None,owned_numerical_job=job);Path(env['LEDGER']).write_text(json.dumps(l));Path(env['LOCK']).write_text(json.dumps(controller));Path(env['COORD']).write_text(json.dumps(job))
            class Child:
                pid=10
                def __init__(self):self.polls=0
                def poll(self):
                    self.polls+=1
                    if self.polls==3:l['owned_numerical_job']=None;Path(env['LEDGER']).write_text(json.dumps(l));Path(env['COORD']).unlink();return 0
                    return None
            child=Child();states=[]
            with patch.multiple(c,**env),patch.object(c,'boundary_guard'),patch.object(c.time,'sleep'),patch.object(c,'command_argv',return_value=argv),patch.object(c,'process_stamp',return_value=123),patch.object(c,'cim_ancestry',return_value=self.records(argv)) as cim,patch.object(c,'process_live',side_effect=lambda pid:child.polls<3):
                observed,lease=c.wait_child(child,argv,out,controller,states.append);self.assertEqual(observed['pid'],100);self.assertEqual(lease,job);self.assertEqual(cim.call_count,1);self.assertEqual(child.polls,3)
    def test_child_failure_unobserved_exit0_and_foreign_owner_stop(self):
        with tempfile.TemporaryDirectory() as td:
            env,out=self.environment(Path(td));controller={'token':'owner'};Path(env['LOCK']).write_text(json.dumps(controller));l=dict(owned_execution_controller=controller,owned_numerical_job=None,owned_serial_queue=None);Path(env['LEDGER']).write_text(json.dumps(l))
            child=SimpleNamespace(pid=10,poll=lambda:0)
            with patch.multiple(c,**env),patch.object(c,'boundary_guard'),patch.object(c,'process_live',return_value=False):
                with self.assertRaisesRegex(ValueError,'no fast-child waiver'):c.wait_child(child,[],out,controller,lambda x:None)
                child.poll=lambda:1
                with self.assertRaises(ValueError):c.wait_child(child,[],out,controller,lambda x:None)
                l['owned_numerical_job']=dict(kind='foreign',out='other',pid=20,token='bad');Path(env['LEDGER']).write_text(json.dumps(l))
                with self.assertRaises(ValueError):c.wait_child(child,[],out,controller,lambda x:None)
    def test_startup_or_postlease_failure_retains_launch_reservation(self):
        for phase,poll_result in (('before-worker-lease',None),('after-worker-lease',None),('dead-but-missing-completion',0)):
            with self.subTest(phase=phase),tempfile.TemporaryDirectory() as td:
                env,out=self.environment(Path(td));tracker=c.LaunchTracker();child=SimpleNamespace(pid=10,poll=lambda:poll_result)
                with patch.multiple(c,**env):
                    with self.assertRaisesRegex(RuntimeError,'Launched child lacks verified'):
                        with c.claim(out,tracker) as identity:
                            original=copy.deepcopy(identity);tracker.track(child)
                            # Simulates failing STATE write after Popen while the
                            # worker ledger has not been claimed OR already cleared.
                            self.assertIsNone(c.read(c.LEDGER)['owned_numerical_job']);self.assertFalse(c.COORD.exists());self.assertEqual(identity,original)
                            raise OSError('invented state/log failure')
                    self.assertEqual(c.read(c.LEDGER)['owned_execution_controller'],identity);self.assertEqual(c.read(c.LOCK),identity);self.assertTrue(tracker.unresolved());self.assertFalse(c.COORD.exists())
    def test_only_verified_terminal_complete_launch_can_release(self):
        with tempfile.TemporaryDirectory() as td:
            env,out=self.environment(Path(td));tracker=c.LaunchTracker();child=SimpleNamespace(pid=10,poll=lambda:0)
            with patch.multiple(c,**env),patch.object(c,'process_live',return_value=False):
                with c.claim(out,tracker):
                    tracker.track(child);self.assertTrue(tracker.unresolved());tracker.verify(child,dict(pid=100,sha256='a'*64));self.assertFalse(tracker.unresolved())
                self.assertIsNone(c.read(c.LEDGER)['owned_execution_controller']);self.assertFalse(c.LOCK.exists())
    def test_stdlib_only_no_arbitrary_work_or_source_edit(self):
        tree=ast.parse(Path(c.__file__).read_text())
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):self.assertFalse(any(i.name in ('numpy','torch') for i in n.names))
            if isinstance(n,ast.ImportFrom):self.assertNotIn(n.module,('numpy','torch'))
        # The next statement after the OS launch is tracking, before STATE/save.
        for node in ast.walk(tree):
            if isinstance(node,ast.With):
                for i,statement in enumerate(node.body):
                    if isinstance(statement,ast.Assign) and isinstance(statement.value,ast.Call) and ast.unparse(statement.value.func)=='subprocess.Popen':self.assertEqual(ast.unparse(node.body[i+1].value.func),'tracker.track')
        self.assertEqual(c.argv_for(c.WORK[0])[0],str(c.PYTHON));self.assertEqual(c.argv_for(c.WORK[0])[-2:],['--attempt','1'])
        with tempfile.TemporaryDirectory() as td,patch.object(c,'EXPERIMENT',Path(td)):
            rp=Path(td)/'release.json';rp.write_text('{"passed":false}');out=Path(td)/'calibration-controller-attempt-1'
            with self.assertRaises(ValueError):c.run(SimpleNamespace(out=str(out),review=str(rp)))
            self.assertFalse(out.exists())

if __name__=='__main__':unittest.main()
