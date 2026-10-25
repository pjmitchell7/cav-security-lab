"""Adapter-only invented fixtures. No real bank/cache/model/raw payload access."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import audit_bank_003_v2 as v
class Tests(unittest.TestCase):
    def test_exact_selector_json_lineage_byte_only(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cache=root/'002/preparation/PREPARATION.json';cache.parent.mkdir(parents=True);old=root/'OLD_METHOD.json';selector=root/'experiments/001-decoded-causal-context/FIT_ROWS.npz';selector.parent.mkdir(parents=True);selector.write_bytes(b'Invented opaque bytes; parsing forbidden');h=v.sha(selector)
            method=dict(references=dict(selected_fit_rows=str(selector.relative_to(root)),selected_fit_rows_sha256=h));old.write_text(json.dumps(method));manifest=dict(source_hashes={str(selector):h});cache.write_text(json.dumps(manifest));release=dict(input_hashes={str(old):v.core.OLD_METHOD_SHA,str(cache):v.core.CACHE_SHA,str(selector):h})
            original_sha=v.sha
            def metadata_sha(p,*a):return v.core.OLD_METHOD_SHA if Path(p)==old else v.core.CACHE_SHA if Path(p)==cache else original_sha(p,*a)
            with patch.multiple(v,ROOT=root,CACHE=cache,OLD_METHOD=old,SELECTOR=selector,SELECTOR_SHA=h),patch.object(v,'sha',side_effect=metadata_sha):
                self.assertEqual(v.selector_binding(release),(selector,h))
                for change in ('path','method_hash','cache_lineage','root_hash'):
                    altered=json.loads(json.dumps(method));m=dict(manifest);r=json.loads(json.dumps(release))
                    if change=='path':altered['references']['selected_fit_rows']='different/FIT_ROWS.npz'
                    if change=='method_hash':altered['references']['selected_fit_rows_sha256']='0'*64
                    if change=='cache_lineage':m={'source_hashes':{str(selector):'0'*64}}
                    if change=='root_hash':r['input_hashes'][str(selector)]='0'*64
                    old.write_text(json.dumps(altered));cache.write_text(json.dumps(m))
                    with self.assertRaises(ValueError):v.selector_binding(r)
                    old.write_text(json.dumps(method));cache.write_text(json.dumps(manifest))
    def test_numerical_allowlist_is_exact_and_raw_arrays_reject(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);bank=root/'003/bank-v1';cache=root/'002/preparation/PREPARATION.json';selector=root/'001/FIT_ROWS.npz'
            with patch.object(v,'CACHE',cache):
                for path in (bank/'part/INDEX.npy',cache.parent/'shard/counts.npz',selector):v.allowed_numerical(path,bank,selector)
                for path in (root/'raw/train.npy',root/'raw/cal.npy',root/'raw/test.npy',root/'001/OTHER.npz',root/'001/FIT_ROWS-copy.npz'):
                    with self.assertRaises(ValueError):v.allowed_numerical(path,bank,selector)
    def test_both_exact_source_receipts_required(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);H='a'*64;sources=dict.fromkeys(v.required_sources(),H);old=root/'BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json';new=root/'BANK_AUDITOR_V2_SOURCE_ACCEPTANCE_003.json';release=dict(source_hashes=sources,review_receipts={str(old):H,str(new):H})
            docs={str(old):dict(schema='independent-bank-auditor-source-review-003-v2',passed=True,source_hashes=sources.copy()),str(new):dict(schema='can-bank-auditor-v2-source-acceptance-003-v1',passed=True,source_hashes=sources.copy())}
            with patch.object(v,'ROOT',root),patch.object(v,'sha',return_value=H),patch.object(v,'read',side_effect=lambda p:docs[str(p)]):
                v.verify_sources(release)
                for path,key,value in ((old,'schema','generic-source'),(new,'passed',False)):
                    prior=docs[str(path)][key];docs[str(path)][key]=value
                    with self.assertRaises(ValueError):v.verify_sources(release)
                    docs[str(path)][key]=prior
                own=str(Path(v.__file__).resolve());prior=docs[str(new)]['source_hashes'].pop(own)
                with self.assertRaises(ValueError):v.verify_sources(release)
                docs[str(new)]['source_hashes'][own]=prior
    def test_final_phase_record_requires_exact_successful_original(self):
        manifest=dict(schema='can003-bank-v1',complete=True,source_rows=174602);phase=dict(result=manifest,release_sha256='original',freeze_sha256='frozen',pid=123)
        v.final_phase_record(phase,manifest,'frozen','original',[123])
        for key,value in (('result',dict(manifest,complete=False)),('release_sha256','wrong'),('freeze_sha256','wrong'),('pid',124)):
            bad=dict(phase);bad[key]=value
            with self.assertRaises(ValueError):v.final_phase_record(bad,manifest,'frozen','original',[123])
    def test_amendment_scope_core_and_selector_are_bound(self):
        H='a'*64;release=dict(input_hashes={str(v.AMENDMENT):H})
        doc=dict(schema='can003-bank-audit-execution-amendment-v2',method_sha256=v.core.METHOD_SHA,format_sha256=v.core.FORMAT_SHA,original_core_path=str(Path(v.core.__file__).resolve()),original_core_sha256=H,original_source_acceptance_sha256=H,selector_path=str(v.SELECTOR),selector_sha256=v.SELECTOR_SHA,numerical_execution_approved=False,test_permission=False)
        with patch.object(v,'AMENDMENT_SHA',H),patch.object(v,'sha',return_value=H),patch.object(v,'read',return_value=doc):
            v.amendment_binding(release)
            for key,value in (('schema','wrong'),('selector_path','wrong'),('selector_sha256','wrong'),('original_core_sha256','wrong'),('numerical_execution_approved',True)):
                prior=doc[key];doc[key]=value
                with self.assertRaises(ValueError):v.amendment_binding(release)
                doc[key]=prior
    def test_end_conservation_own_freeze_root_and_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'audit';out.mkdir();rp=root/'RELEASE.json';rp.write_text('{}');(out/'FROZEN.json').write_text('{"original":1}');source=root/'input.json';source.write_text('{}')
            own=v.sha(out/'FROZEN.json');release=v.sha(rp);bindings={str(source):v.sha(source)};v.end_conservation(bindings,rp,release,out,own,lambda:None)
            for path in (out/'FROZEN.json',rp,source):
                original=path.read_bytes();path.write_text('{"changed":1}')
                with self.assertRaises(ValueError):v.end_conservation(bindings,rp,release,out,own,lambda:None)
                path.write_bytes(original)
    def test_canonical_phase_and_source_only_import(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'bank-audit-attempt-1';bank=root/'bank-v1';rp=root/'release.json';rp.write_text(json.dumps(dict(schema='wrong',passed=True,approved_phases=['003-bank-audit'],method_sha256=v.core.METHOD_SHA,format_sha256=v.core.FORMAT_SHA)))
            with patch.object(v,'EXPERIMENT',root):
                with self.assertRaises(ValueError):v.execute(SimpleNamespace(bank=str(bank),out=str(out),review=str(rp)))
            self.assertFalse(out.exists())
        source=Path(v.__file__).read_text(encoding='utf-8-sig');tree=ast.parse(source)
        self.assertNotIn('np.load',source);self.assertNotIn('torch',source);self.assertNotIn('core.execute(',source)
        self.assertIn('core.load_numpy()',source);self.assertIn('core.audit_bank(bank,release,guard.check)',source)
        self.assertFalse(any('numpy' in ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))))
    def test_inherited_tiny_complete_algorithm_remains_unchanged(self):
        import test_audit_bank_003 as original_tests
        case=original_tests.AuditBankFixtures('test_end_to_end_invented_seven_capture_bank_and_reference_audit');case.setUpClass();case.test_end_to_end_invented_seven_capture_bank_and_reference_audit()
if __name__=='__main__':unittest.main()
