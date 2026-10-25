"""Fast invented generator/guards/algebra fixtures; NO training qualification."""
import contextlib
import copy
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import qualify_learning_003 as q


class QualificationFixtures(unittest.TestCase):
    def test_generator_order_partition_counts_and_capture_metadata_no_C_leak(self):
        import numpy as np
        train,identity=q.generate('train');heldout,hi=q.generate('heldout')
        self.assertEqual(len(identity['route']),4096);self.assertEqual(len(hi['route']),4096)
        self.assertTrue(all(int(z).bit_count()%2==0 for z in identity['z']))
        self.assertTrue(all(int(z).bit_count()%2==1 for z in hi['z']))
        self.assertFalse(set(zip(identity['route'],identity['z'],identity['c']))&set(zip(hi['route'],hi['z'],hi['c'])))
        self.assertEqual(identity['global_row'].tolist(),list(range(4096)))
        for route in (1,2):
            for capture in (0,1):self.assertEqual(int(((identity['route']==route)&(identity['capture_code']==capture)).sum()),1024)
        counts,ones=q.training_counts(train)
        self.assertEqual(counts[:,0].tolist(),[0,2048,2048,2048]);self.assertEqual(ones[:,0].tolist(),[0,2016,32,2016])
        self.assertTrue((counts[1:3,16:]==0).all());self.assertTrue((counts[3,8:]==0).all())
        self.assertTrue((train['current_dlc']==2).all());self.assertTrue((train['target_mask'].sum(1)==1).all())
        self.assertTrue((train['current_mask'].sum(1)==16).all());self.assertFalse(train['alias_mask'].any())
        self.assertEqual(train['history_id_codes'][0].tolist(),[0,0,0])
        self.assertEqual(train['history_id_codes'][2048].tolist(),[0,0,3])
        for route in (1,2):
            for z in np.unique(identity['z']):
                use=(identity['route']==route)&(identity['z']==z)
                self.assertEqual(int((identity['c'][use]==0).sum()),1);self.assertEqual(int((identity['c'][use]==1).sum()),63)
                # All non-payload observation metadata constant acrossC.
                for key in ('query_id','field_codes','current_dlc','current_mask','history_masks','history_id_codes','history_age_seconds','history_present','history_dlc'):
                    values=train[key][use];self.assertTrue(np.all(values==values[0]),key)

    def test_parity_125_each_mode_and_deterministic_PCG_order(self):
        import numpy as np
        from training_002 import metadata_modes
        train,identity=q.generate('train');seen=np.zeros(4096,np.int64)
        for epoch in range(250):seen+=metadata_modes(identity['global_row'],train['field_codes'],epoch)
        self.assertTrue((seen==125).all())
        rng=np.random.default_rng(42*1000003)
        self.assertEqual(type(rng.bit_generator).__name__,'PCG64')
        self.assertTrue(np.array_equal(rng.permutation(4096),np.random.default_rng(42*1000003).permutation(4096)))
        self.assertEqual(q.configuration_manifest()['steps_per_model'],2000)

    def test_counted_bounds_and_predicate_failures_have_exact_reasons(self):
        import numpy as np
        train,_=q.generate('train');heldout,identity=q.generate('heldout');count,ones=q.training_counts(train)
        base=np.log((ones+.5)/(count-ones+.5)).astype(np.float32)
        self.assertGreater(float(base[1,0]),4);self.assertLess(float(base[2,0]),-4)
        marginal=base[identity['route'],0]
        # Oracle logits test only predicate arithmetic, not neural learning.
        full=np.where(identity['target'],8.,-8.).astype(np.float32);metadata=marginal.copy()
        result=q.gate_predictions(full,metadata,identity,base,'P1');self.assertTrue(result['passed'])
        corrupted=full.copy();corrupted[0]=0
        self.assertFalse(q.gate_predictions(corrupted,metadata,identity,base,'P1')['passed'])
        bounded=marginal+np.where(identity['target'],4.,-4.)
        self.assertTrue(q.gate_predictions(bounded,metadata,identity,base,'P0')['passed'])
        bounded[0]=-8
        self.assertFalse(q.gate_predictions(bounded,metadata,identity,base,'P0')['passed'])

    def test_hidden_head_infinity_rejected_even_if_bounded_tanh_masks_it(self):
        import torch
        from network_002 import ConditionNetwork
        from test_network_002 import bases,b_inputs
        model=ConditionNetwork(*bases(),2);hooks=q.finite_hooks(model,torch)
        with torch.no_grad():model.head[2].bias.fill_(float('inf'))
        with self.assertRaises(FloatingPointError):model(**b_inputs())
        for hook in hooks:hook.remove()
        self.assertTrue(torch.isfinite(model(**b_inputs())['logits']).all())

    def test_evaluation_does_not_mutate_frozen_numpy_mode_input(self):
        import numpy as np
        import torch
        from network_002 import ConditionNetwork
        from test_network_002 import bases,b_inputs
        values={k:v.numpy().copy() for k,v in b_inputs(rows=2).items()}
        model=ConditionNetwork(*bases(),2);before=q.array_hashes(values)
        result=q.evaluate(model,values,torch,types.SimpleNamespace(check=lambda:None),True)
        self.assertEqual(result.shape,(2,));self.assertEqual(q.array_hashes(values),before)

    def test_blocked_lease_and_failed_preflight_never_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();out=root/'qualification-attempt-1'
            args=types.SimpleNamespace(out=str(out),review='unused')
            @contextlib.contextmanager
            def blocked(*args,**kwargs):
                raise RuntimeError('foreign owner')
                yield
            with patch.object(q,'EXPERIMENT',root),patch.object(q,'assert_no_serial_queue'),patch.object(q,'numerical_lease',blocked):
                with self.assertRaisesRegex(RuntimeError,'foreign owner'):q.execute(args)
            self.assertFalse(out.exists())
            with patch.object(q,'EXPERIMENT',root),patch.object(q,'assert_no_serial_queue'),patch.object(q,'numerical_lease',return_value=contextlib.nullcontext()),patch.object(q.Guard,'check',side_effect=RuntimeError('resources')):
                with self.assertRaisesRegex(RuntimeError,'resources'):q.execute(args)
            self.assertFalse(out.exists())

    def test_serial_queue_rejected_before_and_after_lease_claim(self):
        with patch.object(q,'read',return_value={'owned_serial_queue':{'pid':123}}):
            with self.assertRaisesRegex(RuntimeError,'serial queue'):q.assert_no_serial_queue()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();out=root/'qualification-attempt-1';args=types.SimpleNamespace(out=str(out),review='unused')
            with patch.object(q,'EXPERIMENT',root),patch.object(q,'assert_no_serial_queue',side_effect=[None,RuntimeError('serial queue appeared in launch gap')]) as check,patch.object(q,'numerical_lease',return_value=contextlib.nullcontext()),patch.object(q,'verify_release') as verify:
                with self.assertRaisesRegex(RuntimeError,'launch gap'):q.execute(args)
                self.assertEqual(check.call_count,2);verify.assert_not_called()
            self.assertFalse(out.exists())

    def test_release_requires_exact_passing_source_receipt_and_all_tests(self):
        method_path=str(q.ROOT/'METHOD_ACCEPTANCE_003.json');source_path=str(q.ROOT/'QUALIFICATION_SOURCE_ACCEPTANCE_003.json')
        source_hashes={name:'h' for name in q.required_sources()}
        release=dict(passed=True,approved_phases=['qualify-learning-003'],method_sha256=q.METHOD_SHA,
            generator_sha256=q.digest(q.generator_manifest()),config_sha256=q.digest(q.configuration_manifest()),
            source_hashes=source_hashes,review_receipts={method_path:'h',source_path:'h'})
        method=dict(passed=True,method_sha256=q.METHOD_SHA);accepted=dict(passed=True,source_hashes=source_hashes)
        path=Path('C:/invented/root-release.json')
        def read(target):
            if str(target)==str(path):return release
            if str(target)==method_path:return method
            if str(target)==source_path:return accepted
            return {'passed':False}
        with patch.object(q,'read',side_effect=read),patch.object(q,'sha',side_effect=lambda target:q.METHOD_SHA if target==q.METHOD else 'h'):
            q.verify_release(path)
            accepted['passed']=False
            with self.assertRaisesRegex(ValueError,'source receipt'):q.verify_release(path)
            accepted['passed']=True
            release['review_receipts']={method_path:'h',str(q.ROOT/'unrelated.json'):'h'}
            with self.assertRaisesRegex(ValueError,'source acceptance'):q.verify_release(path)
            release['review_receipts']={method_path:'h',source_path:'h'}
            release['source_hashes']=dict(source_hashes);del release['source_hashes'][str(Path(q.__file__).with_name('test_qualify_learning_003.py').resolve())]
            with self.assertRaisesRegex(ValueError,'source acceptance'):q.verify_release(path)

    def test_completion_rejects_valid_release_swap_count_and_identity_mutation(self):
        import numpy as np
        train={'a':np.zeros(2,np.float32)};ti={'id':np.arange(2)};heldout={'b':np.ones(2)};hi={'ordinal':np.arange(2)}
        counts=np.ones((2,2),np.int64);ones=np.zeros_like(counts);base=np.zeros((2,2),np.float32)
        frozen=dict(train_input_hashes=q.array_hashes(train),train_identity_hashes=q.array_hashes(ti),heldout_input_hashes=q.array_hashes(heldout),heldout_identity_hashes=q.array_hashes(hi),counts=q.array_hashes(dict(observed=counts,ones=ones,base=base)))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'release.json';path.write_text('{"passed":true,"version":1}');initial=q.sha(path)
            def verify():q.verify_conservation(path,initial,frozen,train,ti,heldout,hi,counts,ones,base)
            verify();counts[0,0]=2
            with self.assertRaisesRegex(ValueError,'conservation'):verify()
            counts[0,0]=1;hi['ordinal'][0]=99
            with self.assertRaisesRegex(ValueError,'conservation'):verify()
            hi['ordinal'][0]=0;verify();path.write_text('{"passed":true,"version":2}')
            with self.assertRaisesRegex(ValueError,'root release changed'):verify()

    def test_guard_coalesces_budget_but_checks_deadline_resources_every_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);now=[1.]
            with patch.object(q.time,'monotonic',side_effect=lambda:now[0]),patch.object(q,'resources',return_value={}) as resources,patch.object(q,'check_budget',return_value={}) as budget:
                guard=q.Guard(out);guard.check();guard.check();now[0]=5.;guard.check()
                self.assertEqual(budget.call_count,1);self.assertEqual(resources.call_count,3)
                now[0]=6.1;guard.check();self.assertEqual(budget.call_count,2)
                guard.check(reserve=1);self.assertEqual(budget.call_count,3)
                now[0]=602
                with self.assertRaisesRegex(RuntimeError,'600second'):guard.check()

    def test_atomic_publication_exclusive_and_preserves_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'receipt.json';guard=types.SimpleNamespace(check=lambda *args,**kwargs:None)
            q.publish_json(path,{'one':1},guard)
            with self.assertRaises(FileExistsError):q.publish_json(path,{'two':2},guard)
            self.assertEqual(q.read(path),{'one':1})
            q.publish_json(path,{'two':2},guard,replace_owned=True)
            self.assertEqual(q.read(path),{'two':2})


if __name__=='__main__':unittest.main()
