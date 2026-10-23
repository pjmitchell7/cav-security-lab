import unittest
import numpy as np
from evaluate_runner import average_precision, metrics, alert, windows, primary, burden, calibrate, summarize, validate_completed_checkpoint, manifest_intervals, event_evidence, read, DATA


class EvaluationTests(unittest.TestCase):
    def test_actual_manifest_event_preflight(self):
        from pathlib import Path
        rows=[r for r in read(DATA/'metadata.json')['segments'] if r['split'] in ('cal','test')]
        mapping=manifest_intervals(rows,read(Path('C:/Users/mitch/Documents/cav-security-lab/examples/road_manifest.json')))
        self.assertEqual(sum(bool(v) for v in mapping.values()),29)
        self.assertEqual(sum(not v for v in mapping.values()),5)

    def test_manifest_attack_requirements_fail_closed(self):
        from copy import deepcopy
        row=dict(capture='attack',role='attack',family='family',split='test')
        entry=dict(id='attack',role='attack',family='family',split='test',interval_timebase='capture_elapsed',attack_intervals=[[.1,.2]])
        for mutation in ({'attack_intervals':None},{'attack_intervals':[]},{'attack_intervals':[[.2,.1]]},
                         {'attack_intervals':[[float('nan'),.2]]},{'interval_timebase':'absolute'},
                         {'role':'benign'},{'split':'train'}):
            bad=deepcopy(entry);bad.update(mutation)
            with self.assertRaises(ValueError):manifest_intervals([row],dict(captures=[bad]))
        missing=deepcopy(entry);del missing['attack_intervals']
        with self.assertRaises(ValueError):manifest_intervals([row],dict(captures=[missing]))
        with self.assertRaises(ValueError):manifest_intervals([row],dict(captures=[]))
        with self.assertRaises(ValueError):manifest_intervals([row],dict(captures=[entry,entry]))

    def test_clean_attack_pipeline_assembly(self):
        import json
        rows=[dict(capture='clean',role='benign',family='normal',split='test'),
              dict(capture='attack',role='attack',family='family',split='test')]
        manifest=dict(captures=[dict(id='clean',role='benign',family='normal',split='test'),
            dict(id='attack',role='attack',family='family',split='test',interval_timebase='capture_elapsed',attack_intervals=[[.32,.63]])])
        intervals=manifest_intervals(rows,manifest);records=[];events=[]
        for row in rows:
            frames=np.zeros(96,dtype=[('timestamp','f8'),('label','i1')]);frames['timestamp']=np.arange(96)*.01
            if row['role']=='attack':frames['label'][32:64]=1
            residual=frames['label'].astype(np.float32)[:,None];novel=np.zeros(96,bool)
            w=windows(residual,novel,frames['timestamp'],frames['label'])
            flags=alert(w['score'][:,0],w['novelty'],.5,w['unsupported'][:,0])[:,None]
            rec=dict(row=row,**w,flag=flags,residual_alert=flags)
            if row['role']=='benign':rec['clean']=[burden(frames['timestamp'],w,flags[:,0])]
            records.append(rec)
            current=event_evidence(row,frames,w,flags[:,0],residual[:,0],novel,.5,intervals[row['capture']])
            if row['role']=='benign':self.assertEqual(current,[])
            events.extend(current)
        result=dict(results=summarize(records,0),events=events)
        self.assertEqual(result['results']['primary']['tp'],2)
        self.assertEqual(result['results']['normal_only']['fp'],0)
        self.assertEqual(len(result['events']),1)
        self.assertEqual(result['events'][0]['status'],'hit')
        json.dumps(result,allow_nan=False)

    def test_ap_ties_are_grouped(self):
        self.assertAlmostEqual(average_precision([1,0,1],[2,2,1]),7/12)
        self.assertEqual(average_precision([1,0],[3,3]),.5)

    def test_novelty_rank_is_separate(self):
        self.assertEqual(average_precision([1,0],[np.nan,100],[1,0]),1.)
        self.assertTrue(alert(np.array([np.nan]),[True],2)[0])
        with self.assertRaises(ValueError):alert(np.array([np.nan]),[False],2)
        with self.assertRaises(ValueError):average_precision([1],[np.nan])

    def test_metrics_include_negative_background(self):
        result=metrics([1,1,0,0],[1,0,1,0],[3,1,2,0],[0]*4)
        self.assertEqual((result['tp'],result['fp'],result['fn'],result['tn']),(1,1,1,1))
        self.assertEqual(result['f1'],.5)
        self.assertEqual(result['fpr'],.5)

    def test_mixed_known_unavailable_is_not_dropped(self):
        score=np.zeros((96,1),np.float32);score[20]=np.nan
        ts=np.arange(96)*.01
        w=windows(score,np.zeros(96,bool),ts,np.zeros(96,bool))
        self.assertEqual(w['unsupported'][:,0].tolist(),[True,False])
        self.assertEqual(w['novelty'].tolist(),[False,False])
        self.assertEqual(w['score'][:,0].tolist(),[0,0])
        self.assertEqual(alert(w['score'][:,0],w['novelty'],1,w['unsupported'][:,0]).tolist(),[True,False])
        self.assertEqual(average_precision([1,0],[0,100],[0,0],[1,0]),1.)
        with self.assertRaises(ValueError):calibrate([w])

    def test_calibration_geometry_valid_only_with_counts(self):
        w=dict(score=np.array([[1000],[1],[2]],np.float32),valid=np.array([0,1,1],bool),
            novelty=np.zeros(3,bool),unsupported=np.zeros((3,1),bool))
        threshold,counts=calibrate([w])
        self.assertEqual(threshold.tolist(),[2])
        self.assertEqual(counts[0]['full_windows'],3)
        self.assertEqual(counts[0]['valid_windows'],2)
        self.assertEqual(counts[0]['invalid_windows'],1)

    def test_lattice_gap_and_all_unknown(self):
        score=np.arange(128,dtype=np.float32)[:,None];score[:64]=np.nan
        novel=np.zeros(128,bool);novel[:64]=True
        ts=np.arange(128)*.01;ts[32:]+=2
        labels=np.zeros(128,bool);labels[64]=True
        w=windows(score,novel,ts,labels)
        self.assertEqual(w['start'].tolist(),[0,32,64])
        self.assertEqual(w['valid'].tolist(),[False,True,True])
        self.assertTrue(np.isnan(w['score'][0,0]))
        self.assertEqual(w['score'][1:,0].tolist(),[95,127])
        self.assertEqual(w['novelty'].tolist(),[True,True,False])
        self.assertEqual(w['label'].tolist(),[False,True,True])

    def test_primary_and_full_are_distinct(self):
        self.assertTrue(primary(dict(role='benign',capture='clean')))
        self.assertTrue(primary(dict(role='attack',capture='reverse_light_on_1')))
        self.assertFalse(primary(dict(role='attack',capture='reverse_light_on_1_masquerade')))

    def test_completion_state_is_required(self):
        cfg=dict(epochs=20,pilot_steps=0)
        checkpoint=dict(epoch=20,history=[dict(epoch=i,masked_mse=.1) for i in range(1,21)])
        validate_completed_checkpoint(cfg,checkpoint)
        with self.assertRaises(ValueError):validate_completed_checkpoint(dict(cfg,pilot_steps=1),checkpoint)
        with self.assertRaises(ValueError):validate_completed_checkpoint(cfg,dict(checkpoint,epoch=19))

    def test_simultaneous_strict_gate_on_both_cohorts(self):
        def record(name,family,truth,flag):
            n=len(truth);r=dict(row=dict(capture=name,role='attack',family=family),
                label=np.array(truth,bool),flag=np.array(flag,bool)[:,None],score=np.array(flag,np.float32)[:,None],
                residual_alert=np.array(flag,bool)[:,None],valid=np.ones(n,bool),novelty=np.zeros(n,bool),unsupported=np.zeros((n,1),bool))
            return r
        records=[record('attack'+str(i),'family'+str(i),[1]*10,[1]*10) for i in range(6)]
        result=summarize(records,0)
        self.assertTrue(result['development_metric_gate'])
        derived=record('attack_masquerade','family0',[0]*100,[1]*100)
        result=summarize(records+[derived],0)
        self.assertEqual(result['primary']['recall'],1)
        self.assertLess(result['full']['f1'],.7)
        self.assertFalse(result['development_metric_gate'])
        boundary=[record('attack'+str(i),'family'+str(i),[1]*10,[1]*7+[0]*3) for i in range(6)]
        self.assertFalse(summarize(boundary,0)['development_metric_gate'])

    def test_episodes_and_occupancy(self):
        ts=np.arange(128)*.01;w=windows(np.ones((128,1),np.float32),np.zeros(128,bool),ts,np.zeros(128,bool))
        result=burden(ts,w,np.ones(3,bool))
        self.assertEqual(result['episodes'],1)
        self.assertAlmostEqual(result['occupied_fraction'],1)


if __name__=='__main__':unittest.main()
