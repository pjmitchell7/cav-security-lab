"""Execution compatibility fixtures with invented JSON/opaque bytes only."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import screen_learning_003_v2 as v
import test_screen_learning_003 as accepted_tests

class Tests(accepted_tests.LearningFixtures):
    def test_execution_amendment_is_exact_and_never_grants_permission(self):
        H='a'*64;release=dict(input_hashes={str(v.AMENDMENT):H})
        doc=dict(schema='can003-learning-screen-execution-amendment-v2',method_sha256=v.METHOD_SHA,format_sha256=v.FORMAT_SHA,original_core_path=str(Path(v.original.__file__).resolve()),original_core_sha256=H,original_source_acceptance_sha256=H,vocabulary_path=str(v.VOCABULARY),vocabulary_sha256=v.VOCABULARY_SHA,numerical_execution_approved=False,test_permission=False)
        with patch.object(v,'AMENDMENT_SHA',H),patch.object(v,'sha',return_value=H),patch.object(v,'read',return_value=doc):
            v.amendment_binding(release)
            for key,value in (('schema','generic-waiver'),('vocabulary_path','sibling.npy'),('vocabulary_sha256','0'*64),('original_core_sha256','bad'),('numerical_execution_approved',True),('test_permission',True)):
                prior=doc[key];doc[key]=value
                with self.assertRaises(ValueError):v.amendment_binding(release)
                doc[key]=prior
            with self.assertRaises(ValueError):v.amendment_binding(dict(input_hashes={}))
    def test_exact_opaque_vocabulary_metadata_byte_proof(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);metadata=root/'road/metadata.json';metadata.parent.mkdir();vocab=metadata.parent/'vocabulary.npy';vocab.write_bytes(b'invalid-NPY opaque vocabulary provenance; MUST NOT PARSE')
            cache=root/'preparation/PREPARATION.json';cache.parent.mkdir();h=v.sha(vocab);cache.write_text(json.dumps(dict(source_hashes={str(vocab):h})));cache_h=v.sha(cache)
            maps={str(cache):cache_h,str(vocab):h};bp=dict(input_hashes={str(vocab):h});rr=copy.deepcopy(bp)
            with patch.multiple(v,METADATA=metadata,VOCABULARY=vocab,VOCABULARY_SHA=h,CACHE=cache,CACHE_SHA=cache_h):
                self.assertEqual(v.vocabulary_binding(maps,bp,rr),(vocab,h));v.allowed_payload(vocab,set(),vocab)
                for who in ('root','bank','reference'):
                    m=maps.copy();b=copy.deepcopy(bp);r=copy.deepcopy(rr)
                    (m if who=='root' else b['input_hashes'] if who=='bank' else r['input_hashes']).pop(str(vocab))
                    with self.assertRaises(ValueError):v.vocabulary_binding(m,b,r)
                vocab.write_bytes(b'different current opaque bytes')
                with self.assertRaises(ValueError):v.vocabulary_binding(maps,bp,rr)
                for p in (metadata.parent/'vocabulary-copy.npy',metadata.parent/'other.npy',metadata.parent/'a.cal.npy',metadata.parent/'a.test.npy',metadata.parent/'inner/../vocabulary.npy'):
                    with self.assertRaises(ValueError):v.allowed_payload(p,set(),vocab)
                for p in (metadata.parent/'nested/not-vocabulary.npy',root/'processed/unlisted-test-array.npz',root/'sibling/unknown.npy',metadata.parent/'unlisted.train.npy'):
                    with self.assertRaises(ValueError):v.allowed_payload(p,set(),vocab)
                fit=metadata.parent/'a.train.npy';v.allowed_payload(fit,{fit},vocab)
                v.allowed_payload(v.BANK/'batches/INDEX.npy',set(),vocab);v.allowed_payload(cache.parent/'captures/history_ref.npy',set(),vocab)
    def graph(self,root):
        """Complete tiny transitive JSON graph, not an actual audit or dataset."""
        ex=root/'experiments/003-elementary-conditional-evidence';bank=ex/'bank-v1';bank.mkdir(parents=True);old=root/'experiments/002-change-and-conditional-evidence';cache=old/'preparation/PREPARATION.json';cache.parent.mkdir(parents=True)
        metadata=root/'road/metadata.json';metadata.parent.mkdir();vocab=metadata.parent/'vocabulary.npy';vocab.write_bytes(b'opaque invalid vocabulary NPY; no array parser allowed');vh=v.sha(vocab)
        def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return v.sha(path)
        selector=root/'experiments/001-decoded-causal-context/FIT_ROWS.npz';selector.parent.mkdir(parents=True);selector.write_bytes(b'opaque invented selector byte provenance, never parsed');selector_h=v.sha(selector)
        save(metadata,dict(segments=[dict(split='train',file=f'fit{i}.train.npy') for i in range(7)]));ch=save(cache,dict(source_hashes={str(vocab):vh,str(selector):selector_h}))
        source=lambda names:{str(Path(v.__file__).with_name(n).resolve()):v.sha(Path(v.__file__).with_name(n)) for n in names}
        ws=source([Path(x).name for x in v.original.accepted_phase_sources('writer')]);aud=source([Path(x).name for x in v.original.accepted_phase_sources('auditor')]);allsource={**ws,**aud}
        wrev=root/'BANK_SOURCE_ACCEPTANCE_003.json';wrev_h=save(wrev,dict(schema='can-bank-source-acceptance-003-v1',passed=True,source_hashes=ws));arev=root/'BANK_AUDITOR_SOURCE_ACCEPTANCE_003.json';arev_h=save(arev,dict(schema='independent-bank-auditor-source-review-003-v2',passed=True,source_hashes=aud))
        profile=ex/'pilot/PROFILE.json';ph=save(profile,dict(complete=True,planning_passed=True,device='cuda:0',method_sha256=v.METHOD_SHA,cache_manifest_sha256=ch,format_sha256=v.FORMAT_SHA,total_selected_rows=v.ROWS,total_qualified_active_queries=v.QUERIES,total_target_bit_observations=v.BITS))
        prev=root/'PROFILE_REVIEW.json';prh=save(prev,dict(passed=True,method_sha256=v.METHOD_SHA,cache_manifest_sha256=ch,device='cuda:0',profile_path=str(profile),profile_sha256=ph));fmt=root/'PROFILE_FORMAT_SOURCE_BINDING_003.json';fh=save(fmt,dict(passed=True,format_sha256=v.FORMAT_SHA))
        inputs={str(cache):ch,str(vocab):vh,str(selector):selector_h,str(metadata):v.sha(metadata),str(profile):ph};models=[];workers=[]
        for seed in v.SEEDS:
            for kind in ('P0','P1'):
                folder=old/'models/B'/f'seed-{seed}' if kind=='P0' else ex/'models/P1'/f'seed{seed}';folder.mkdir(parents=True);checkpoint=folder/('model.pt' if kind=='P0' else 'checkpoint.pt');checkpoint.write_bytes(b'opaque invented weight-identity bytes, never parsed');cp_h=v.sha(checkpoint)
                cfg=folder/'config.json';cf_h=save(cfg,dict(epochs=20,pilot_steps=0,seed=seed));status=folder/'status.json';pid=100+len(models);workers.append(pid);st_h=save(status,dict(status='complete',formal_model=True,epoch=20,seed=seed,checkpoint_sha256=cp_h,config_sha256=cf_h,pid=pid))
                inputs.update({str(checkpoint):cp_h,str(cfg):cf_h,str(status):st_h});models.append(dict(seed=seed,kind=kind,epoch=20,checkpoint_path=str(checkpoint),checkpoint_sha256=cp_h,config_path=str(cfg),config_sha256=cf_h,status_path=str(status),status_sha256=st_h))
        reviews={str(wrev):wrev_h,str(prev):prh,str(fmt):fh};base=dict(passed=True,method_sha256=v.METHOD_SHA,format_sha256=v.FORMAT_SHA,device='cuda:0',source_hashes=ws,input_hashes=inputs,review_receipts=reviews,profile_receipt=str(profile),profile_review_receipt=str(prev))
        bp=dict(base,schema='can003-owned-fitting-bank-release-v1',approved_phases=['003-bank']);br=root/'BANK_RELEASE.json';brh=save(br,bp)
        freeze=bank/'FROZEN.json';freeze_h=save(freeze,dict(device='cuda:0',source_hashes=ws,input_hashes=inputs,review_receipts=reviews));manifest=bank/'BANK.json';bh=save(manifest,dict(complete=True));nh=save(bank/'NORMALIZERS.json',dict(invented=True))
        rr=dict(base,schema='can003-owned-fitting-reference-release-v1',approved_phases=['003-reference'],input_hashes={**inputs,str(manifest):bh,str(freeze):freeze_h});rp=root/'REFERENCE_RELEASE.json';rph=save(rp,rr);rh=save(bank/'REFERENCE.json',dict(release_sha256=rph))
        ar=dict(schema='can003-owned-bank-audit-release-v1',passed=True,approved_phases=['003-bank-audit'],method_sha256=v.METHOD_SHA,format_sha256=v.FORMAT_SHA,device='cuda:0',source_hashes=allsource,input_hashes={**rr['input_hashes'],str(bank/'REFERENCE.json'):rh,str(bank/'NORMALIZERS.json'):nh,str(br):brh,str(rp):rph},review_receipts={**reviews,str(arev):arev_h},phase_releases={str(br):brh,str(rp):rph})
        ap=root/'AUDIT_RELEASE.json';aph=save(ap,ar);directory=ex/'bank-audit-attempt-1';directory.mkdir();af=directory/'FROZEN.json';afh=save(af,dict(root_release=str(ap),root_release_sha256=aph,bindings=v.maps(ar)))
        a=dict(schema='independent-bank-artifact-003-audit-v1',passed=True,complete=True,method_sha256=v.METHOD_SHA,format_sha256=v.FORMAT_SHA,cache_manifest_sha256=ch,bank_directory=str(bank),source_rows=v.ROWS,total_queries=v.QUERIES,total_target_bits=v.BITS,final_model_provenance=models,bank_sha256=bh,bank_freeze_sha256=freeze_h,reference_sha256=rh,normalizers_sha256=nh,root_release_sha256=aph,auditor_sha256=allsource[str(Path(v.__file__).with_name('audit_bank_003.py').resolve())],bank_release_path=str(br),bank_release_sha256=brh)
        actual=directory/'AUDIT.json';ah=save(actual,a);terminal=root/'BANK_AUDIT_TERMINAL_003.json';th=save(terminal,dict(schema='bank003-audit-terminal-v1',complete=True,verified_dead=True,audit_path=str(actual),audit_sha256=ah,worker_pid=999))
        release=dict(source_hashes=allsource,input_hashes={**ar['input_hashes'],str(ap):aph,str(af):afh,str(actual):ah,str(terminal):th},review_receipts=ar['review_receipts'],terminal_workers=workers+[999],bank_audit_receipt=str(actual),bank_audit_terminal_receipt=str(terminal))
        constants=dict(ROOT=root,EXPERIMENT=ex,OLD=old,BANK=bank,CACHE=cache,METADATA=metadata,CACHE_SHA=ch)
        return release,constants,vocab,vh,bp,rr,cache
    def test_complete_positive_provenance_graph_and_vocab_phase_negatives(self):
        with tempfile.TemporaryDirectory() as td:
            release,constants,vocab,vh,bp,rr,cache=self.graph(Path(td))
            selector=Path(td)/'experiments/001-decoded-causal-context/FIT_ROWS.npz'
            with patch.multiple(v,**constants,VOCABULARY=vocab,VOCABULARY_SHA=vh,SELECTOR=selector,SELECTOR_SHA=v.sha(selector)),patch.multiple(v.original,**constants):
                a,b=v.provenance(release,lambda:None);self.assertTrue(a['passed']);self.assertEqual(b[str(vocab)],vh)
                v.allowed_payload(selector,set(),vocab,selector);self.assertEqual(v.selector_binding(b,bp,rr)[0],selector)
                missing=copy.deepcopy(rr);missing['input_hashes'].pop(str(selector))
                with self.assertRaises(ValueError):v.selector_binding(b,bp,missing)
                with self.assertRaises(ValueError):v.allowed_payload(selector.with_name('FIT_ROWS-copy.npz'),set(),vocab,selector)
                bad=copy.deepcopy(release);bad['input_hashes'].pop(str(vocab))
                with self.assertRaises(ValueError):v.provenance(bad,lambda:None)
                rr2=copy.deepcopy(rr);rr2['input_hashes'].pop(str(vocab))
                with self.assertRaises(ValueError):v.vocabulary_binding(b,bp,rr2)
                m=v.read(cache);m['source_hashes'][str(vocab)]='0'*64;cache.write_text(json.dumps(m));newh=v.sha(cache);b[str(cache)]=newh
                with patch.object(v,'CACHE_SHA',newh),self.assertRaises(ValueError):v.vocabulary_binding(b,bp,rr)
    def test_source_receipts_and_no_runtime_core_mutation_or_array_parser(self):
        self.assertIs(v.LearningScreen,v.original.LearningScreen);self.assertIs(v.FittingCache,v.original.FittingCache);self.assertIs(v.proper_nll,v.original.proper_nll)
        source=Path(v.__file__).read_text();tree=ast.parse(source);self.assertNotIn('np.load',source);self.assertNotIn('exec(',source);self.assertNotIn('eval(',source)
        for n in ast.walk(tree):
            if isinstance(n,ast.Attribute) and isinstance(n.ctx,(ast.Store,ast.Del)) and isinstance(n.value,ast.Name):self.assertNotEqual(n.value.id,'original')
        H='a'*64;paths=v.required_sources();docs={};reviews={}
        for name,schema in (('LEARNING_SCREEN_SOURCE_ACCEPTANCE_003.json','can-learning-screen-source-acceptance-003-v1'),('LEARNING_SCREEN_V2_SOURCE_ACCEPTANCE_003.json','can-learning-screen-v2-source-acceptance-003-v1')):
            p=v.ROOT/name;reviews[str(p)]=H;docs[str(p)]=dict(schema=schema,passed=True,source_hashes=dict.fromkeys(paths,H))
        release=dict(source_hashes=dict.fromkeys(paths,H),review_receipts=reviews)
        with patch.object(v,'sha',return_value=H),patch.object(v,'read',side_effect=lambda p:docs[str(p)]):
            v.verify_sources(release);new=str(v.ROOT/'LEARNING_SCREEN_V2_SOURCE_ACCEPTANCE_003.json');docs[new]['passed']=False
            with self.assertRaises(ValueError):v.verify_sources(release)
            docs[new]['passed']=True;old=str(v.ROOT/'LEARNING_SCREEN_SOURCE_ACCEPTANCE_003.json');docs[old]['source_hashes'].pop(str(Path(v.original.__file__).resolve()))
            with self.assertRaises(ValueError):v.verify_sources(release)
