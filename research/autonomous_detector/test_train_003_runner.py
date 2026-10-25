"""Fast invented trainer guards/state fixtures. No actual pilot or cache reads."""
import contextlib
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import train_003_runner as runner


class Trainer003Fixtures(unittest.TestCase):
    def args(self,root,pilot=False):
        return types.SimpleNamespace(out=str(root/('pilot-v1' if pilot else 'models')/'P1'/'seed42'),
            cache=str(root/'fake-cache.json'),seed=42,pilot=pilot,resume=False,review='unused')

    def test_fixed_fresh_paths_pilot_never_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();args=self.args(root,True)
            with patch.object(runner,'EXPERIMENT',root),patch.object(runner,'CACHE',Path(args.cache)):
                runner.validate_paths(args.out,args.cache,42,True,False)
                with self.assertRaises(ValueError):runner.validate_paths(args.out,args.cache,42,True,True)
                with self.assertRaises(ValueError):runner.validate_paths(args.out,args.cache,43,True,False)
                with self.assertRaises(ValueError):runner.validate_paths(str(root/'elsewhere'),args.cache,42,True,False)
                with self.assertRaises(ValueError):runner.validate_paths(args.out,str(root/'other-cache'),42,True,False)

    def test_config_preserves_global_row_mode_and_schedule(self):
        args=types.SimpleNamespace(seed=42,pilot=False,review='C:/invented/release.json')
        config=runner.training_config(args,{'source_hashes':{},'device':'cpu'},'release',128,12000)
        self.assertEqual(config['epochs'],20);self.assertEqual(config['batch_rows'],256)
        self.assertIn("packed['global_row']",config['mode_identity'])
        self.assertEqual(config['optimizer'],dict(name='Adam',lr=.001,weight_decay=.00001))
        args.pilot=True;pilot=runner.training_config(args,{'source_hashes':{},'device':'cpu'},'release',128,12000)
        self.assertEqual(pilot['pilot_steps'],100);self.assertTrue(pilot['pilot_weights_are_not_formal'])

    def test_all_resume_disabled_before_io_including_forged_history_and_Adam(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();args=self.args(root);args.resume=True
            out=Path(args.out);out.mkdir(parents=True);checkpoint=out/'checkpoint.pt'
            forged_cases=[dict(epoch=20,history=[dict(epoch=i,updates=1) for i in range(1,21)]),
                dict(optimizer={'lr':9,'weight_decay':9,'step':1}),dict(model={'wrong_dtype_or_shape':True})]
            for invented in forged_cases:
                payload=runner.json.dumps(invented).encode();checkpoint.write_bytes(payload)
                with patch.object(runner,'EXPERIMENT',root),patch.object(runner,'CACHE',Path(args.cache)),patch.object(runner,'read',side_effect=AssertionError('No checkpoint/config may be read')) as read,patch.object(runner,'numerical_lease') as lease:
                    with self.assertRaisesRegex(ValueError,'Resume is DISABLED'):runner.run(args)
                    read.assert_not_called();lease.assert_not_called()
                self.assertEqual(checkpoint.read_bytes(),payload)
        self.assertFalse(hasattr(runner,'validate_resume'))

    def test_loss_finiteness_and_hidden_head_hook(self):
        import torch
        from network_003 import UnboundedConditionNetwork
        from test_network_002 import bases,b_inputs
        with self.assertRaises(FloatingPointError):runner.ensure_finite_training(None,{'loss':torch.tensor(float('nan'))},torch)
        self.assertIsNone(runner.ensure_finite_training(None,{'loss':None},torch))
        model=UnboundedConditionNetwork(*bases(),2);hooks=runner.finite_hooks(model,torch)
        with torch.no_grad():model.head[2].bias.fill_(float('inf'))
        with self.assertRaises(FloatingPointError):model(**b_inputs())
        for hook in hooks:hook.remove()

    def test_final_nontarget_logit_overflow_caught_before_loss_masking(self):
        import torch
        from test_network_002 import bases,b_inputs
        model=runner.checked_model_class(torch)(*bases(),2)
        with torch.no_grad():model.head[2].bias[63]=1e38
        args=b_inputs();state=model.encode_history(**{k:args[k] for k in ('query_id','history_bits','history_masks','history_id_codes','history_age_seconds','history_present','history_dlc','metadata_only')})
        # Direct call emulates accepted loss; outer-module hooks do not run.
        with self.assertRaisesRegex(FloatingPointError,'all-bit'):
            model.forward_queries(state,torch.arange(1),**{k:args[k] for k in ('field_codes','target_mask','alias_mask','current_bits','current_mask','current_dlc','task_qualified')})

    def test_nonfinite_gradient_stops_before_optimizer_and_fixed_buffers(self):
        import torch
        from unittest.mock import Mock
        from test_network_002 import bases
        model=torch.nn.Linear(1,1);optimizer=Mock()
        model.weight.register_hook(lambda gradient:torch.full_like(gradient,float('inf')))
        loss=model(torch.ones(1,1)).sum()
        with self.assertRaisesRegex(FloatingPointError,'gradients'):runner.optimizer_update(model,optimizer,{'loss':loss},torch)
        optimizer.step.assert_not_called()
        base,counts=bases();candidate=runner.checked_model_class(torch)(base,counts,2)
        runner.verify_model_buffers(candidate,base,counts,torch)
        with torch.no_grad():candidate.base_logits[1,0]+=1
        with self.assertRaises(ValueError):runner.verify_model_buffers(candidate,base,counts,torch)

    def test_independent_audit_science_flag_is_mandatory(self):
        method_receipt=str(runner.ROOT/'METHOD_ACCEPTANCE_003.json');source_receipt=str(runner.ROOT/'TRAINING_SOURCE_ACCEPTANCE_003.json')
        audit_path=runner.EXPERIMENT/'qualification-audit-attempt-1/AUDIT.json';qualification=runner.EXPERIMENT/'qualification-attempt-1/QUALIFICATION.json'
        sources={name:'h' for name in runner.source_paths()};path=Path('C:/invented/release.json')
        audit=dict(schema='independent-learning-qualification-003-audit-v1',passed=True,complete=True,
            scientific_qualification_passed=True,method_sha256=runner.METHOD_SHA,qualification_directory=str(runner.EXPERIMENT/'qualification-attempt-1'),qualification_sha256=runner.QUALIFICATION_SHA)
        release=dict(passed=True,approved_phases=['003-pilot'],method_sha256=runner.METHOD_SHA,device='cpu',source_hashes=sources,
            review_receipts={method_receipt:'h',source_receipt:'h'},qualification_audit_receipt=str(audit_path),
            input_hashes={str(runner.CACHE.resolve()):runner.CACHE_SHA,str(audit_path):'h',str(qualification):runner.QUALIFICATION_SHA})
        def read(target):
            if target==path:return release
            if str(target)==method_receipt:return dict(passed=True,method_sha256=runner.METHOD_SHA)
            if str(target)==source_receipt:return dict(passed=True,source_hashes=sources)
            if target==audit_path:return audit
            if target==qualification:return dict(passed=True,complete=True,method_sha256=runner.METHOD_SHA)
            raise AssertionError(target)
        def sha(target):
            if target==runner.METHOD:return runner.METHOD_SHA
            if target==runner.CACHE:return runner.CACHE_SHA
            if target==qualification:return runner.QUALIFICATION_SHA
            return 'h'
        with patch.object(runner,'read',side_effect=read),patch.object(runner,'sha',side_effect=sha):
            runner.verify_release(path,'003-pilot');audit['scientific_qualification_passed']=False
            with self.assertRaisesRegex(ValueError,'science'):runner.verify_release(path,'003-pilot')

    def test_pilot_resource_review_pass_identity_and_conflict_required(self):
        sources={name:'h' for name in runner.source_paths()};folder=runner.EXPERIMENT/'pilot-v1/P1/seed42'
        decision_path=runner.EXPERIMENT/'PILOT_DECISION_003.json';profile_path=runner.EXPERIMENT/'pilot-v1/profile-seed42/PROFILE.json'
        review_path=str(runner.EXPERIMENT/'PILOT_RESOURCE_ACCEPTANCE_003.json')
        evidence={str(folder/name):'h' for name in ('config.json','status.json','checkpoint.pt')};evidence[str(profile_path)]='h'
        decision=dict(passed=True,method_sha256=runner.METHOD_SHA,cache_manifest_sha256=runner.CACHE_SHA,source_hashes=sources,
            evidence_hashes=evidence,independent_review_receipts={review_path:'h'},profile_path=str(profile_path))
        status=dict(status='complete',pilot_updates=100,formal_model=False,config_sha256='h',checkpoint_sha256='h',phase='003-pilot',seed=42,kind='P1')
        config=dict(pilot_steps=100,seed=42,cache_manifest_sha256=runner.CACHE_SHA,epochs=0,kind='P1',channel='B',batch_rows=256,device='cpu',source_hashes=sources)
        profile=dict(device='cpu',complete=True,planning_passed=True,method_sha256=runner.METHOD_SHA,cache_manifest_sha256=runner.CACHE_SHA,source_hashes=sources)
        review=dict(device='cpu',passed=True,method_sha256=runner.METHOD_SHA,cache_manifest_sha256=runner.CACHE_SHA,profile_path=str(profile_path),profile_sha256='h',source_hashes=sources)
        release=dict(source_hashes=sources,device='cpu',input_hashes={str(decision_path):'h'})
        def read(path):
            if path==decision_path:return decision
            if path==folder/'status.json':return status
            if path==folder/'config.json':return config
            if path==profile_path:return profile
            if str(path)==review_path:return review
            raise AssertionError(path)
        with patch.object(runner,'read',side_effect=read),patch.object(runner,'sha',return_value='h'),patch.object(runner,'check_bound_files'):
            runner.verify_pilot(release)
            for key,bad in (('passed',False),('method_sha256','bad'),('cache_manifest_sha256','bad'),('profile_sha256','bad'),('source_hashes',{})):
                good=review[key];review[key]=bad
                with self.assertRaisesRegex(ValueError,'independent resource review'):runner.verify_pilot(release)
                review[key]=good
            release['device']='cuda:0';config['device']='cuda:0'
            with self.assertRaisesRegex(ValueError,'Pilot profile'):runner.verify_pilot(release)
            profile['device']='cuda:0'
            with self.assertRaisesRegex(ValueError,'independent resource review'):runner.verify_pilot(release)
            review['device']='cuda:0';runner.verify_pilot(release)
            review['device']='cpu';profile['device']='cpu';config['device']='cpu';release['device']='cpu'
            decision['evidence_hashes'][review_path]='conflict'
            with self.assertRaisesRegex(ValueError,'Conflicting'):runner.verify_pilot(release)

    def test_atomic_checkpoint_writable_fsync_and_replacement(self):
        import torch
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint.pt';guard=types.SimpleNamespace(check=lambda *args,**kwargs:None)
            runner.checkpoint_write(path,{'epoch':1,'model':{'invented':torch.tensor([1.])}},torch,guard)
            self.assertEqual(torch.load(path,weights_only=False)['epoch'],1)
            runner.checkpoint_write(path,{'epoch':2},torch,guard)
            self.assertEqual(torch.load(path,weights_only=False)['epoch'],2)
            self.assertFalse(list(Path(directory).glob('*.tmp-*')))

    def test_guard_storage_coalescing_and_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            now=[0.]
            with patch.object(runner.time,'monotonic',side_effect=lambda:now[0]),patch.object(runner,'resources',return_value={}) as resources,patch.object(runner,'check_budget',return_value={}) as budget:
                guard=runner.Guard(Path(directory));guard.check();guard.check();self.assertEqual(budget.call_count,1)
                now[0]=5.1;guard.check();self.assertEqual(budget.call_count,2)
                guard.check(reserve=1);self.assertEqual(budget.call_count,3)
                self.assertEqual(resources.call_count,4);now[0]=7201
                with self.assertRaises(RuntimeError):guard.check()

    def test_owner_queue_preflight_failures_create_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();args=self.args(root,True)
            with patch.object(runner,'EXPERIMENT',root),patch.object(runner,'CACHE',Path(args.cache)),patch.object(runner,'assert_no_serial_queue',side_effect=RuntimeError('serial queue')):
                with self.assertRaisesRegex(RuntimeError,'serial queue'):runner.run(args)
            self.assertFalse(Path(args.out).exists())
            @contextlib.contextmanager
            def blocked(*args,**kwargs):
                raise RuntimeError('foreign owner')
                yield
            with patch.object(runner,'EXPERIMENT',root),patch.object(runner,'CACHE',Path(args.cache)),patch.object(runner,'assert_no_serial_queue'),patch.object(runner,'numerical_lease',blocked):
                with self.assertRaisesRegex(RuntimeError,'foreign owner'):runner.run(args)
            self.assertFalse(Path(args.out).exists())
            with patch.object(runner,'EXPERIMENT',root),patch.object(runner,'CACHE',Path(args.cache)),patch.object(runner,'assert_no_serial_queue',side_effect=[None,RuntimeError('launch gap queue')]),patch.object(runner,'numerical_lease',return_value=contextlib.nullcontext()):
                with self.assertRaisesRegex(RuntimeError,'launch gap'):runner.run(args)
            self.assertFalse(Path(args.out).exists())


if __name__=='__main__':unittest.main()
