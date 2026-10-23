"""Tiny execution-control fixtures; no real inventory, arrays or model imports."""
import ast
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import evaluate_002_chunked_guarded as wrapper


class BudgetFixtures(unittest.TestCase):
    def setUp(self):
        self.now=0.;self.events=[]
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name)
    def availability(self,parent):self.events.append(('resources',parent));return {'ram':'fake'}
    def inventory(self,root,**kwargs):self.events.append(('inventory',kwargs));return {'checked':len(self.events)}
    def budget(self):return wrapper.GuardedBudget(self.out,clock=lambda:self.now,availability=self.availability,inventory=self.inventory)
    def test_alwayscheap_five_second_scan_and_cached_return(self):
        budget=self.budget();first=budget.check()
        for now in (.01,1.,4.999):self.now=now;self.assertEqual(budget.check(),first)
        self.now=5.;budget.check();self.now=9.999;budget.check();self.now=10.;budget.check()
        self.assertEqual(sum(e[0]=='resources' for e in self.events),7)
        self.assertEqual(sum(e[0]=='inventory' for e in self.events),3)
    def test_planned_and_terminal_checks_force_fresh_inventory(self):
        budget=self.budget();budget.check();budget.check(planned_extra_bytes=16);budget.check(force=True)
        self.assertEqual(sum(e[0]=='inventory' for e in self.events),3)
        self.assertEqual(self.events[3],('inventory',{'planned_extra_bytes':16}))
    def test_cheap_resources_deadline_and_scan_failures_stop(self):
        budget=self.budget();budget.check()
        def fail(*args,**kwargs):raise RuntimeError('resource denied')
        budget.availability=fail
        with self.assertRaisesRegex(RuntimeError,'denied'):budget.check()
        self.assertEqual(sum(e[0]=='inventory' for e in self.events),1)
        budget.availability=self.availability;self.now=7200.01
        with self.assertRaisesRegex(RuntimeError,'Two-hour'):budget.check()
        budget=self.budget();budget.inventory=fail
        with self.assertRaises(RuntimeError):budget.check()
        self.assertIsNone(budget.last_inventory)
    def test_nonzero_denial_and_malformed_zero_cannot_use_cache(self):
        budget=self.budget();budget.check()
        def reject(root,**kwargs):raise ValueError('reservation rejected')
        budget.inventory=reject
        for planned in (1,-1,False,0.,'0',None):
            with self.subTest(planned=planned),self.assertRaises(ValueError):budget.check(planned_extra_bytes=planned)
    def test_scan_completion_clock_defers_next_default_scan(self):
        budget=self.budget()
        def slow(*args,**kwargs):self.now+=6;return self.inventory(*args,**kwargs)
        budget.inventory=slow;budget.check();budget.check()
        self.assertEqual(sum(e[0]=='inventory' for e in self.events),1)
        self.now=11.;budget.check()
        self.assertEqual(sum(e[0]=='inventory' for e in self.events),2)


class WrapperFixtures(unittest.TestCase):
    def test_scoped_substitution_restored_success_failure_and_terminal_denial(self):
        for mode in ('success','body-failure','terminal-failure'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as temporary:
                events=[];sentinel=object();base=SimpleNamespace(Budget=sentinel)
                def inventory(*args,**kwargs):
                    events.append('inventory')
                    if mode=='terminal-failure' and len(events)==2:raise RuntimeError('terminal denied')
                    return {}
                def delegate(args):
                    self.assertIsNot(base.Budget,sentinel)
                    budget=base.Budget(temporary);budget.check();self.assertEqual(events,['inventory'])
                    if mode=='body-failure':raise ValueError('body denied')
                    return {'complete':True}
                base.execute=delegate
                with patch.object(wrapper,'preflight') as preflight,patch.object(wrapper.importlib,'import_module',return_value=base),\
                    patch.object(wrapper,'resources',return_value={}),patch.object(wrapper,'check_budget',side_effect=inventory):
                    args=SimpleNamespace(review='invented')
                    if mode=='success':self.assertEqual(wrapper.execute(args),{'complete':True})
                    else:
                        with self.assertRaisesRegex((RuntimeError,ValueError),'denied'):wrapper.execute(args)
                    preflight.assert_called_once_with('invented')
                self.assertIs(base.Budget,sentinel);self.assertEqual(events,['inventory','inventory'])

    def preflight_fixture(self):
        receipt=dict(passed=True,source_sha256='digest',test_sha256='digest',base_cli_sha256=wrapper.BASE_SHA)
        release=dict(review_receipts={str(wrapper.WRAPPER_REVIEW):'digest'})
        def read(path):return release if str(path)=='release' else receipt
        def sha(path):return wrapper.BASE_SHA if Path(path)==wrapper.BASE else 'digest'
        return receipt,release,read,sha

    def test_exact_review_root_binding_and_required_sources(self):
        receipt,release,read,sha=self.preflight_fixture()
        with patch.object(wrapper,'read',side_effect=read),patch.object(wrapper,'sha',side_effect=sha),patch.object(wrapper,'check_review') as check:
            wrapper.preflight('release')
        required=check.call_args.args[1]
        self.assertEqual({p.name for p in required},{'evaluate_002_chunked_guarded.py','test_evaluate_002_chunked_guarded.py','evaluate_002_chunked.py'})
        self.assertEqual(check.call_args.args[2],'evaluate-chunked')
    def test_forged_stale_unbound_wrapper_reviews_rejected(self):
        for key,value in (('passed',False),('source_sha256','wrong'),('test_sha256','wrong'),('base_cli_sha256','wrong')):
            receipt,release,read,sha=self.preflight_fixture();receipt[key]=value
            with self.subTest(key=key),patch.object(wrapper,'read',side_effect=read),patch.object(wrapper,'sha',side_effect=sha),\
                patch.object(wrapper,'check_review'),self.assertRaisesRegex(ValueError,'Exact independent'):
                wrapper.preflight('release')
        receipt,release,read,sha=self.preflight_fixture();release['review_receipts']={}
        with patch.object(wrapper,'read',side_effect=read),patch.object(wrapper,'sha',side_effect=sha),\
            patch.object(wrapper,'check_review'),self.assertRaisesRegex(ValueError,'root-release bound'):
            wrapper.preflight('release')
    def test_failed_preflight_never_imports_or_delegates(self):
        with patch.object(wrapper,'preflight',side_effect=ValueError('rejected')),patch.object(wrapper.importlib,'import_module') as load:
            with self.assertRaises(ValueError):wrapper.execute(SimpleNamespace(review='invented'))
            load.assert_not_called()
    def test_stale_base_and_root_review_rejection(self):
        with patch.object(wrapper,'sha',return_value='wrong'),patch.object(wrapper,'check_review') as check:
            with self.assertRaisesRegex(ValueError,'base chunked'):wrapper.preflight('release')
            check.assert_not_called()
        _,_,read,sha=self.preflight_fixture()
        with patch.object(wrapper,'sha',side_effect=sha),patch.object(wrapper,'read',side_effect=read),\
            patch.object(wrapper,'check_review',side_effect=ValueError('root rejected')):
            with self.assertRaisesRegex(ValueError,'root rejected'):wrapper.preflight('release')
    def test_cli_argument_ast_matches_original(self):
        tree=ast.parse(wrapper.BASE.read_text())
        main=next(n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare))
        old=[ast.dump(n,include_attributes=False) for n in ast.walk(main)
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument']
        tree=ast.parse(Path(wrapper.__file__).read_text());function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parser')
        new=[]
        for n in ast.walk(function):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument':
                n.func.value=ast.Name(id='parser',ctx=ast.Load());new.append(ast.dump(n,include_attributes=False))
        self.assertEqual(old,new)


if __name__=='__main__':unittest.main()
